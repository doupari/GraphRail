"""Offline trajectory audit: every step judged against the evidence that was
retrieved before it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .diagnosis import State, StepDiagnosis, diagnose_step
from .triples import Triple, dedupe
from .verifier import Verifier


@dataclass
class Turn:
    """One reasoning step and the documents its search brought back.

    The graph fields are optional. Supplying them skips extraction, which lets
    a saved run be re-audited -- with a different threshold, say -- without a
    model, and makes the rules testable on their own.
    """

    think: str
    documents: List[str] = field(default_factory=list)
    query: str = ""
    asserted: Optional[List[Triple]] = None
    doc_triples: Optional[List[Triple]] = None

    @property
    def pre_extracted(self) -> bool:
        return self.asserted is not None or self.doc_triples is not None


@dataclass
class Trajectory:
    uid: str
    question: str
    turns: List[Turn] = field(default_factory=list)
    answer: str = ""
    predicted_answer: str = ""
    requirements: Optional[List[Triple]] = None

    @classmethod
    def from_dict(cls, record: dict) -> "Trajectory":
        from .triples import parse_triples

        def graph(turn: dict, key: str) -> Optional[List[Triple]]:
            return parse_triples(turn[key]) if key in turn else None

        turns = [
            Turn(
                think=str(t.get("think") or ""),
                documents=[str(d) for d in (t.get("documents") or [])],
                query=str(t.get("query") or ""),
                asserted=graph(t, "asserted_triples"),
                doc_triples=graph(t, "document_triples"),
            )
            for t in record.get("turns") or []
        ]
        requirements = (
            parse_triples(record["requirements"]) if "requirements" in record else None
        )
        return cls(
            uid=str(record.get("uid") or record.get("id") or ""),
            question=str(record.get("question") or ""),
            turns=turns,
            answer=str(record.get("answer") or ""),
            predicted_answer=str(record.get("predicted_answer") or ""),
            requirements=requirements,
        )


@dataclass
class Audit:
    uid: str
    question: str
    requirements: List[Triple]
    steps: List[StepDiagnosis]
    final_missing: List[int]
    error: bool
    bindings: Dict[str, str] = field(default_factory=dict)

    def reasons(self) -> List[str]:
        """Human-readable justification for the trajectory-level label."""
        out: List[str] = []
        for step in self.steps:
            for d in step.diagnoses:
                if d.is_error:
                    out.append(f"turn {step.turn}: {d.rid} {d.state.value} -- {d.text}")
            for c in step.claims:
                out.append(f"turn {step.turn}: claim {c.state.value} -- {c.text}")
        for index in self.final_missing:
            out.append(f"final: R{index + 1} missing")
        return out

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "question": self.question,
            "requirements": [str(t) for t in self.requirements],
            "error": self.error,
            "final_missing": self.final_missing,
            "bindings": self.bindings,
            "steps": [
                {
                    "turn": step.turn,
                    "diagnoses": [
                        {
                            "rid": d.rid,
                            "requirement": d.text,
                            "state": d.state.value,
                            "doc_value": d.doc_value,
                            "think_value": d.think_value,
                            "doc_score": d.doc_match.score,
                            "think_score": d.think_match.score,
                        }
                        for d in step.diagnoses
                    ],
                    "claims": [
                        {"claim": c.text, "state": c.state.value, "evidence_value": c.evidence_value}
                        for c in step.claims
                    ],
                }
                for step in self.steps
            ],
            "reasons": self.reasons(),
        }


def audit(
    trajectory: Trajectory,
    verifier: Verifier,
    requirements: Optional[Sequence[Triple]] = None,
) -> Audit:
    """Replay one trajectory and label it."""
    if requirements is not None:
        reqs = list(requirements)
    elif trajectory.requirements is not None:
        reqs = list(trajectory.requirements)
    else:
        reqs = verifier.question_graph(trajectory.question)

    steps: List[StepDiagnosis] = []
    bindings: Dict[str, str] = {}
    prior_docs: List[Triple] = []     # evidence available BEFORE the current step

    for index, turn in enumerate(trajectory.turns):
        if turn.asserted is not None:
            asserted = list(turn.asserted)
        else:
            asserted = verifier.think_graph(turn.think)
        step = verifier.diagnose(
            reqs,
            prior_docs,
            asserted,
            turn=index,
            bindings=bindings,
        )
        bindings = step.bindings
        steps.append(step)

        # Only now does this turn's retrieval become visible to later steps.
        turn_docs = (
            list(turn.doc_triples)
            if turn.doc_triples is not None
            else verifier.document_graph(turn.documents)
        )
        prior_docs = dedupe(prior_docs + turn_docs)

    # End-of-trajectory completeness: a requirement never supported by any
    # retrieved evidence is a gap the trajectory never closed.
    final_missing: List[int] = []
    if reqs:
        final = diagnose_step(
            reqs,
            prior_docs,
            [],
            verifier.encoder,
            turn=len(trajectory.turns),
            bindings=bindings,
            threshold=verifier.config.threshold,
            top_k=verifier.config.top_k,
            propagate_slots=verifier.config.propagate_slots,
        )
        final_missing = [d.index for d in final.diagnoses if d.state is State.MISSING]

    error = any(step.has_error for step in steps) or bool(final_missing)
    return Audit(
        uid=trajectory.uid,
        question=trajectory.question,
        requirements=reqs,
        steps=steps,
        final_missing=final_missing,
        error=error,
        bindings=bindings,
    )


def score(audits: Sequence[Audit], labels: Dict[str, bool]) -> dict:
    """Precision / recall / F-beta of error detection against human labels.

    ``labels`` maps uid -> True when a human marked the trajectory erroneous.
    The paper also reports F6, which weights recall heavily: a missed error
    propagates into later retrieval and reasoning, while a false alarm only
    costs an unnecessary check.
    """
    tp = fp = tn = fn = 0
    for a in audits:
        if a.uid not in labels:
            continue
        gold, pred = labels[a.uid], a.error
        if gold and pred:
            tp += 1
        elif gold and not pred:
            fn += 1
        elif not gold and pred:
            fp += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    def f_beta(beta: float) -> float:
        b2 = beta * beta
        denominator = b2 * precision + recall
        return (1 + b2) * precision * recall / denominator if denominator else 0.0

    return {
        "n": tp + fp + tn + fn,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "f1": f_beta(1.0),
        "f6": f_beta(6.0),
    }
