"""The six diagnostic states (Table 4) and slot propagation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

from .alignment import DEFAULT_THRESHOLD, DEFAULT_TOP_K, Match, align, recovered_value
from .encoder import SentenceEncoder
from .triples import Triple, is_unknown, summarize


class State(str, Enum):
    CONFLICT = "conflict"
    UNSUPPORTED = "unsupported"
    GROUNDED = "grounded"
    UNUSED = "unused"
    OPEN = "open"
    MISSING = "missing"


#: States that mark a reasoning error rather than mere progress information.
ERROR_STATES = (State.UNSUPPORTED, State.CONFLICT)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")


def canonical(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    return _SPACE.sub(" ", _PUNCT.sub(" ", text)).strip()


def values_match(a: object, b: object) -> bool:
    """Two recovered values agree: normalized equality, or whole-word containment.

    Containment lets "United States" agree with "United States of America" and
    "Tim Burton" with "Burton". It is matched on word boundaries, so "1946"
    does not agree with "11946", nor "Paris" with "Parisian".
    """
    ca, cb = canonical(a), canonical(b)
    if not ca or not cb:
        return False
    return ca == cb or f" {ca} " in f" {cb} " or f" {cb} " in f" {ca} "


def anchor_keys(triple: Triple) -> List[str]:
    """Keys identifying "the same fact" regardless of which side is open.

    A requirement and the claim that answers it share a relation and a known
    entity, so one key matches the other even though their texts differ.
    """
    relation = canonical(triple.relation)
    keys = []
    for value, unknown in ((triple.head, triple.head_unknown), (triple.tail, triple.tail_unknown)):
        if not unknown and canonical(value):
            keys.append(f"{canonical(value)}||{relation}")
    return keys


@dataclass
class Diagnosis:
    """One requirement at one step."""

    index: int
    requirement: Triple
    state: State
    doc_match: Match
    think_match: Match
    doc_value: str = ""
    think_value: str = ""

    @property
    def rid(self) -> str:
        return f"R{self.index + 1}"

    @property
    def text(self) -> str:
        return summarize(self.requirement)

    @property
    def is_error(self) -> bool:
        return self.state in ERROR_STATES


def diagnose_requirement(
    index: int,
    requirement: Triple,
    doc_pool: Sequence[Triple],
    think_pool: Sequence[Triple],
    encoder: SentenceEncoder,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> Diagnosis:
    """Align one requirement against both graphs and apply Table 4."""
    doc_match = align(requirement, doc_pool, encoder, threshold=threshold, top_k=top_k)
    think_match = align(requirement, think_pool, encoder, threshold=threshold, top_k=top_k)

    doc_value = recovered_value(requirement, doc_match)
    think_value = recovered_value(requirement, think_match)

    # "For a requirement with an unknown slot, usable document support must
    # provide a concrete value for that slot": an aligned document triple that
    # recovers nothing for the open slot does not support the requirement.
    needs_value = requirement.head_unknown != requirement.tail_unknown
    q_d = doc_match.accepted and (not needs_value or bool(doc_value))
    q_t = think_match.accepted

    # D-T applies only when both sides fill the same open slot with a value.
    both_valued = bool(doc_value and think_value)
    disagree = both_valued and not values_match(doc_value, think_value)

    if q_d and q_t and disagree:
        state = State.CONFLICT
    elif not q_d and q_t and think_value:
        state = State.UNSUPPORTED
    elif q_d and q_t:
        state = State.GROUNDED
    elif q_d and not q_t:
        state = State.UNUSED
    elif not q_d and q_t:
        state = State.OPEN
    else:
        state = State.MISSING

    return Diagnosis(
        index=index,
        requirement=requirement,
        state=state,
        doc_match=doc_match,
        think_match=think_match,
        doc_value=doc_value,
        think_value=think_value,
    )


@dataclass
class StepDiagnosis:
    """All requirement diagnoses for a single reasoning step."""

    turn: int
    diagnoses: List[Diagnosis] = field(default_factory=list)
    claims: List["ClaimDiagnosis"] = field(default_factory=list)  # noqa: F821
    bindings: Dict[str, str] = field(default_factory=dict)

    @property
    def has_error(self) -> bool:
        return any(d.is_error for d in self.diagnoses) or any(
            c.state in ERROR_STATES for c in self.claims
        )

    def by_state(self, state: State) -> List[Diagnosis]:
        return [d for d in self.diagnoses if d.state is state]


def update_bindings(
    requirements: Sequence[Triple],
    diagnoses: Sequence[Diagnosis],
    bindings: Dict[str, str],
) -> Dict[str, str]:
    """Propagate values recovered by accepted alignments to shared slots.

    Only a requirement with exactly one still-unbound slot can contribute,
    otherwise it is ambiguous which slot the recovered value belongs to. The
    binding never changes the score of the alignment that produced it: that
    score was computed from the fields known beforehand.
    """
    for diagnosis in diagnoses:
        value = diagnosis.doc_value
        if not value or is_unknown(value):
            continue
        original = requirements[diagnosis.index]
        unbound = [
            slot
            for slot, unknown in ((original.head, original.head_unknown), (original.tail, original.tail_unknown))
            if unknown and slot not in bindings
        ]
        if len(unbound) == 1:
            bindings[unbound[0]] = value
    return bindings


def diagnose_step(
    requirements: Sequence[Triple],
    doc_pool: Sequence[Triple],
    think_pool: Sequence[Triple],
    encoder: SentenceEncoder,
    *,
    turn: int = 0,
    bindings: Optional[Dict[str, str]] = None,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    propagate_slots: bool = True,
) -> StepDiagnosis:
    """Diagnose every comparable requirement against the graphs of one step."""
    bindings = dict(bindings or {})
    diagnoses: List[Diagnosis] = []
    for index, original in enumerate(requirements):
        requirement = original.substitute(bindings) if propagate_slots else original
        # Both entities still unresolved: no anchor to align on, so the
        # requirement is not scored at this step. A later step may bind one of
        # the slots and bring it into scope.
        if not requirement.has_known_entity:
            continue
        diagnoses.append(
            diagnose_requirement(
                index,
                requirement,
                doc_pool,
                think_pool,
                encoder,
                threshold=threshold,
                top_k=top_k,
            )
        )
    if propagate_slots:
        update_bindings(requirements, diagnoses, bindings)
    return StepDiagnosis(turn=turn, diagnoses=diagnoses, bindings=bindings)
