"""Online structural feedback: the <vg_hint> block appended after a retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .diagnosis import Diagnosis, State, StepDiagnosis
from .triples import Triple, dedupe, is_unknown
from .verifier import Verifier

OPEN_TAG = "<vg_hint>"
CLOSE_TAG = "</vg_hint>"

HEADER = (
    "Evidence notes for the original question. Keep unsupported values "
    "tentative and verify important missing links."
)

#: Status line per state. Four distinct lines: MISSING and OPEN share one (in
#: both the requirement has no supporting evidence yet), and GROUNDED and UNUSED
#: share one (in both the evidence supports it).
STATUSES: Dict[State, str] = {
    State.MISSING: "not found yet in retrieved evidence.",
    State.OPEN: "not found yet in retrieved evidence.",
    State.GROUNDED: "found in retrieved evidence.",
    State.UNUSED: "found in retrieved evidence.",
    State.UNSUPPORTED: (
        "unsupported. Current reasoning says {value}, but retrieved evidence "
        "does not support this requirement yet."
    ),
    State.CONFLICT: (
        "conflict. Docs support {evidence}; current reasoning says {value}. "
        "Verify before relying on it."
    ),
}

CLAIM_TEMPLATES: Dict[State, str] = {
    State.UNSUPPORTED: "Claim \"{claim}\" is not supported by retrieved evidence.",
    State.CONFLICT: "Claim \"{claim}\" disagrees with retrieved evidence, which says {evidence}.",
}

#: States for which a next search is suggested: the requirement has no usable
#: document support, so a targeted search is the useful next action.
SUGGEST_STATES = (State.MISSING, State.OPEN, State.UNSUPPORTED, State.CONFLICT)

#: States whose status line does not already name the evidence value, so the
#: value is reported on its own line.
EVIDENCE_STATES = (State.GROUNDED, State.UNUSED)

#: What the hint carries. "full" is the paper's template; the other two are the
#: ablation arms that keep either half of it.
FULL = "full"              # requirement + status (+ evidence value) + next search
REQUIREMENTS = "requirements"   # the same, without the next-search line
QUERY = "query"            # only the next-search lines, with no header
CONTENTS = (FULL, REQUIREMENTS, QUERY)


def render_requirement(requirement: Triple) -> str:
    """Requirement as the hint shows it, keeping the open slot visible."""
    def side(value: str) -> str:
        if not is_unknown(value):
            return value
        return '"' + value.strip().strip("()") + '"'   # (ENT1) -> "ENT1"

    parts = [side(requirement.head), requirement.relation, side(requirement.tail)]
    return " ".join(p for p in parts if p).strip()


def suggested_query(requirement: Triple) -> str:
    """A search for the open slot: the known entity, quoted, plus the relation."""
    known = ""
    if not requirement.head_unknown and requirement.head:
        known = requirement.head
    elif not requirement.tail_unknown and requirement.tail:
        known = requirement.tail
    if not known:
        return ""
    return f'"{known}" {requirement.relation}'.strip()


@dataclass
class Feedback:
    text: str
    states: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.text.strip())


def _requirement_block(index: int, diagnosis: Diagnosis, content: str = FULL) -> List[str]:
    """The lines one requirement contributes to the hint (Listing 14)."""
    status = STATUSES.get(diagnosis.state)
    if status is None:
        return []

    query = ""
    if diagnosis.state in SUGGEST_STATES:
        query = suggested_query(diagnosis.requirement)

    if content == QUERY:
        return [f"Suggested next search: {query}."] if query else []

    lines = [f"Question requirement {index}: {render_requirement(diagnosis.requirement)}."]
    lines.append(
        "Status: "
        + status.format(
            value=diagnosis.think_value or "an unverified value",
            evidence=diagnosis.doc_value or "a different value",
        )
    )
    if diagnosis.doc_value and diagnosis.state in EVIDENCE_STATES:
        lines.append(f"Evidence value: {diagnosis.doc_value}.")
    if query and content == FULL:
        lines.append(f"Suggested next search: {query}.")
    return lines


def build_feedback(
    step: StepDiagnosis,
    *,
    content: str = FULL,
    include_claims: bool = True,
    tagged: bool = True,
) -> Feedback:
    """Render the diagnosis of one step as steering text, in question order.

    ``content`` selects how much of the template is kept: ``full`` (the paper's
    hint), ``requirements`` (no next-search line) or ``query`` (nothing but the
    next-search lines).
    """
    if content not in CONTENTS:
        raise ValueError(f"unknown feedback content: {content}")
    lines: List[str] = []
    states: List[str] = []
    seen_queries = set()

    for diagnosis in step.diagnoses:
        block = _requirement_block(diagnosis.index + 1, diagnosis, content)
        if not block:
            continue
        if content == QUERY:
            if block[0] in seen_queries:
                continue          # one hint per distinct search
            seen_queries.add(block[0])
        lines.extend(block)
        states.append(f"{diagnosis.rid}:{diagnosis.state.value}")

    if include_claims and content != QUERY:
        for claim in step.claims:
            template = CLAIM_TEMPLATES.get(claim.state)
            if template:
                lines.append(
                    template.format(
                        claim=claim.text,
                        evidence=claim.evidence_value or "a different value",
                    )
                )
                states.append(f"claim:{claim.state.value}")

    if not lines:
        return Feedback(text="", states=[])

    text = "\n".join(lines if content == QUERY else [HEADER, *lines])
    if tagged:
        text = f"{OPEN_TAG}\n{text}\n{CLOSE_TAG}"
    return Feedback(text="\n" + text + "\n", states=states)


class OnlineSteering:
    """Per-question steering hook for a search agent.

    Wire it into any agent that can call back after each retrieval::

        steering = OnlineSteering(verifier, question)
        ...
        feedback = steering.step(think_text, documents)
        if feedback:
            next_prompt += feedback.text

    The agent keeps full control of its search and answer; the hook only
    appends text.
    """

    def __init__(
        self,
        verifier: Verifier,
        question: str,
        *,
        requirements: Optional[Sequence[Triple]] = None,
        content: str = FULL,
        tagged: bool = True,
    ) -> None:
        self.verifier = verifier
        self.question = question
        self.requirements: List[Triple] = (
            list(requirements) if requirements is not None else verifier.question_graph(question)
        )
        self.content = str(content)
        self.tagged = bool(tagged)
        self.bindings: Dict[str, str] = {}
        self.doc_pool: List[Triple] = []
        self.history: List[StepDiagnosis] = []

    def step(self, think: str, documents: Sequence[str] = ()) -> Feedback:
        """Diagnose this step against evidence through the current turn."""
        # Online, unlike the offline audit, the documents just retrieved are
        # already usable for the next reasoning step.
        self.doc_pool = dedupe(
            self.doc_pool + self.verifier.document_graph(list(documents))
        )
        asserted = self.verifier.think_graph(think)
        diagnosis = self.verifier.diagnose(
            self.requirements,
            self.doc_pool,
            asserted,
            turn=len(self.history),
            bindings=self.bindings,
        )
        self.bindings = diagnosis.bindings
        self.history.append(diagnosis)
        return build_feedback(diagnosis, content=self.content, tagged=self.tagged)

    @property
    def unresolved(self) -> List[str]:
        """Requirements still without document support, for reporting."""
        if not self.history:
            return [str(r) for r in self.requirements]
        last = self.history[-1]
        return [
            d.text for d in last.diagnoses if d.state in (State.MISSING, State.OPEN)
        ]
