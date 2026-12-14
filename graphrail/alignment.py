"""Cross-graph alignment: top-K shortlist, per-field scores, minimum over the
known fields, accept at theta (Eq. 1-2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .encoder import SentenceEncoder
from .triples import Triple, is_unknown

DEFAULT_THRESHOLD = 0.60
DEFAULT_TOP_K = 3


@dataclass
class FieldScore:
    """One field of the requirement, scored against a candidate."""

    name: str                      # "head" | "relation" | "tail"
    query_value: str
    used: bool                     # False when the field is an unresolved slot
    score: Optional[float] = None
    matched_value: str = ""        # the candidate side that won
    matched_side: str = ""         # "head" | "relation" | "tail" of the candidate
    crossed: bool = False          # entity matched the opposite side (passive voice)


@dataclass
class Match:
    """Best candidate for one requirement, with the evidence for the decision."""

    candidate: Optional[Triple] = None
    score: Optional[float] = None          # A(q, c*) -- min over used fields
    whole_cosine: Optional[float] = None
    accepted: bool = False
    fields: List[FieldScore] = field(default_factory=list)
    ranked: List["Match"] = field(default_factory=list)  # all top-K, best first

    def field_score(self, name: str) -> Optional[FieldScore]:
        for f in self.fields:
            if f.name == name:
                return f
        return None

    @property
    def found(self) -> bool:
        return self.candidate is not None


def _score_fields(
    requirement: Triple, candidate: Triple, encoder: SentenceEncoder
) -> tuple[List[FieldScore], Optional[float]]:
    """Equation 1, then the min-aggregate of Equation 2 for one candidate."""
    fields: List[FieldScore] = []
    used_scores: List[float] = []

    def entity_field(name: str, value: str, same_side: str, other_side: str) -> None:
        if is_unknown(value) or not value.strip():
            fields.append(FieldScore(name=name, query_value=value, used=False))
            return
        same = getattr(candidate, same_side) or ""
        other = getattr(candidate, other_side) or ""
        s_same = encoder.cosine(value, same) if same else float("nan")
        s_other = encoder.cosine(value, other) if other else float("nan")
        # NaN-safe max: an empty candidate side simply loses.
        best_same = -1.0 if s_same != s_same else s_same
        best_other = -1.0 if s_other != s_other else s_other
        crossed = best_other > best_same
        best = max(best_same, best_other)
        score = None if best < 0 else float(best)
        fields.append(
            FieldScore(
                name=name,
                query_value=value,
                used=True,
                score=score,
                matched_value=(other if crossed else same),
                matched_side=(other_side if crossed else same_side),
                crossed=crossed,
            )
        )
        if score is not None:
            used_scores.append(score)

    # Entities are compared against both candidate positions, so a reversed
    # head/tail order still matches; the relation is compared directly, which
    # keeps the predicate meaning from drifting.
    entity_field("head", requirement.head, "head", "tail")

    q_rel, c_rel = requirement.relation or "", candidate.relation or ""
    if q_rel.strip() and c_rel.strip():
        s_rel = encoder.cosine(q_rel, c_rel)
        score = None if s_rel != s_rel else float(s_rel)
        fields.append(
            FieldScore(
                name="relation",
                query_value=q_rel,
                used=True,
                score=score,
                matched_value=c_rel,
                matched_side="relation",
            )
        )
        if score is not None:
            used_scores.append(score)
    else:
        fields.append(FieldScore(name="relation", query_value=q_rel, used=False))

    entity_field("tail", requirement.tail, "tail", "head")

    aggregate = min(used_scores) if used_scores else None
    return fields, aggregate


def align(
    requirement: Triple,
    pool: Sequence[Triple],
    encoder: SentenceEncoder,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = DEFAULT_TOP_K,
) -> Match:
    """Align one requirement against a candidate graph. Equations 1-2."""
    pool = list(pool)
    if not pool:
        return Match()

    query_text = requirement.embedding_text()
    sims = encoder.cosine_to_many(query_text, [t.embedding_text() for t in pool])
    order = sims.argsort()[::-1][: max(1, int(top_k))]

    ranked: List[Match] = []
    for idx in order:
        candidate = pool[int(idx)]
        fields, aggregate = _score_fields(requirement, candidate, encoder)
        ranked.append(
            Match(
                candidate=candidate,
                score=aggregate,
                whole_cosine=float(sims[int(idx)]),
                accepted=bool(aggregate is not None and aggregate >= threshold),
                fields=fields,
            )
        )

    # Best by field-minimum, then by whole-triple cosine, then by retrieval rank.
    ranked.sort(
        key=lambda m: (
            m.score if m.score is not None else float("-inf"),
            m.whole_cosine if m.whole_cosine is not None else float("-inf"),
        ),
        reverse=True,
    )
    best = ranked[0]
    best.ranked = ranked
    return best


def recovered_value(requirement: Triple, match: Match) -> str:
    """The concrete value an accepted candidate supplies for the open slot.

    Only meaningful when exactly one of head/tail is unresolved: the candidate
    side that did *not* match the known entity is the recovered one.
    """
    if not match.found or not match.accepted:
        return ""
    candidate = match.candidate
    if requirement.head_unknown and not requirement.tail_unknown:
        known = match.field_score("tail")
        if known is None or not known.used:
            return ""
        other = candidate.head if known.matched_side == "tail" else candidate.tail
    elif requirement.tail_unknown and not requirement.head_unknown:
        known = match.field_score("head")
        if known is None or not known.used:
            return ""
        other = candidate.tail if known.matched_side == "head" else candidate.head
    else:
        return ""
    other = (other or "").strip()
    return "" if is_unknown(other) else other
