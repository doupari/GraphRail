"""Auxiliary claim grounding: asserted reasoning triples checked straight
against the evidence, with no question requirement in between."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .alignment import DEFAULT_THRESHOLD, DEFAULT_TOP_K, Match, align
from .diagnosis import State, anchor_keys
from .encoder import SentenceEncoder
from .triples import Triple, is_unknown, summarize


@dataclass
class ClaimDiagnosis:
    claim: Triple
    state: State                       # UNSUPPORTED or CONFLICT
    match: Match
    evidence_value: str = ""           # the differing value, for CONFLICT

    @property
    def text(self) -> str:
        return summarize(self.claim)


def _conflicting_value(match: Match, threshold: float) -> Optional[str]:
    """Find a candidate that anchors subject and relation but differs in value.

    Both entity fields of a concrete claim are scored, so a candidate whose
    head and relation clear the threshold while the tail does not is evidence
    about the same fact with a different value -- a contradiction, which is a
    stronger signal than simply finding no support.
    """
    best: Optional[tuple[float, str]] = None
    for ranked in match.ranked:
        if ranked.candidate is None:
            continue
        head = ranked.field_score("head")
        relation = ranked.field_score("relation")
        tail = ranked.field_score("tail")
        if not (head and relation and tail):
            continue
        if head.score is None or relation.score is None or tail.score is None:
            continue
        if head.score < threshold or relation.score < threshold:
            continue
        if tail.score >= threshold:
            continue  # the value agrees; not a conflict
        value = (tail.matched_value or "").strip()
        if not value or is_unknown(value):
            continue
        anchor = min(head.score, relation.score)
        if best is None or anchor > best[0]:
            best = (anchor, value)
    return best[1] if best else None


def ground_claims(
    asserted: Sequence[Triple],
    doc_pool: Sequence[Triple],
    encoder: SentenceEncoder,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
    skip: Sequence[str] = (),
) -> List[ClaimDiagnosis]:
    """Check asserted reasoning triples against the evidence pool.

    ``skip`` holds the anchor keys of requirements already reported by
    requirement-level diagnosis, so one problem is not raised twice per step.
    """
    seen = {str(s) for s in skip}
    out: List[ClaimDiagnosis] = []
    for claim in asserted:
        if not claim.is_concrete:
            continue  # a claim with an open slot is not yet a fact to ground
        keys = anchor_keys(claim)
        if any(k in seen for k in keys):
            continue
        seen.update(keys)

        match = align(claim, doc_pool, encoder, threshold=threshold, top_k=top_k)
        if match.accepted:
            continue  # supported

        value = _conflicting_value(match, threshold)
        out.append(
            ClaimDiagnosis(
                claim=claim,
                state=State.CONFLICT if value else State.UNSUPPORTED,
                match=match,
                evidence_value=value or "",
            )
        )
    return out
