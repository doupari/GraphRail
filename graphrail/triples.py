"""Triple type, ENTk slots, and parsing of the extractor's output."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Optional

SEP = "[SEP]"
PREP = "[PREP]"

# ``ENT1``/``(ENT1)`` and ``?x`` style slots. Anchored, so a real entity whose
# name merely contains "ENT" is not mistaken for a placeholder.
UNKNOWN_RE = re.compile(r"^\(?ENT\d+\)?$|^\?[A-Za-z0-9_]+$", re.IGNORECASE)

# Looser form, for rejecting a *generated* claim that still carries a slot
# anywhere inside a field (e.g. "spouse of (ENT1)").
PLACEHOLDER_RE = re.compile(r"\[UNK\]|\bENT\d*\b|\(\s*ENT\d*\s*\)|\bunknown\b", re.IGNORECASE)


def is_unknown(value: Optional[str]) -> bool:
    """True when a field is an unresolved slot (or empty)."""
    if not value:
        return True
    return bool(UNKNOWN_RE.match(value.strip()))


def normalize(text: object) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str
    context: Optional[str] = None

    @property
    def head_unknown(self) -> bool:
        return is_unknown(self.head)

    @property
    def tail_unknown(self) -> bool:
        return is_unknown(self.tail)

    @property
    def has_known_entity(self) -> bool:
        """A triple is comparable only if at least one entity is concrete.

        With both slots unresolved there is no entity anchor left to score, so
        the alignment would be driven by the relation alone.
        """
        return (not self.head_unknown and bool(self.head.strip())) or (
            not self.tail_unknown and bool(self.tail.strip())
        )

    @property
    def is_concrete(self) -> bool:
        """True when every field is filled and slot-free: a groundable claim."""
        fields = (self.head, self.relation, self.tail)
        return bool(
            all(f and f.strip() for f in fields)
            and not self.head_unknown
            and not self.tail_unknown
            and not any(PLACEHOLDER_RE.search(f) for f in fields)
        )

    def embedding_text(self) -> str:
        """Text used for whole-triple retrieval. Unresolved slots are dropped."""
        head = "" if self.head_unknown else self.head
        tail = "" if self.tail_unknown else self.tail
        parts = [p for p in (head, self.relation, tail) if p]
        text = " ".join(parts).strip()
        if self.context:
            text = f"{text} {self.context}".strip()
        return text or (self.relation or "")

    def substitute(self, bindings: dict) -> "Triple":
        """Replace slots with values recovered by earlier accepted alignments."""
        return Triple(
            head=bindings.get(self.head, self.head),
            relation=self.relation,
            tail=bindings.get(self.tail, self.tail),
            context=self.context,
        )

    def __str__(self) -> str:
        base = f"{self.head} {SEP} {self.relation} {SEP} {self.tail}"
        return f"{base} {PREP} {self.context}" if self.context else base


def parse_triple(line: str) -> Optional[Triple]:
    """Parse one ``h [SEP] r [SEP] t`` line; ``None`` if it is not a triple."""
    if not line or SEP not in line:
        return None
    parts = line.split(SEP)
    if len(parts) < 3:
        return None
    head = parts[0].strip()
    relation = parts[1].strip()
    rest = SEP.join(parts[2:]).strip()
    context = None
    if PREP in rest:
        rest, context = rest.split(PREP, 1)
        context = context.strip() or None
    tail = rest.strip()
    if not (head and relation and tail):
        return None
    return Triple(head=head, relation=relation, tail=tail, context=context)


def _norm(value: str) -> str:
    return " ".join(str(value or "").lower().split())


def dedupe(triples: Iterable[Triple]) -> List[Triple]:
    """Drop repeats by normalized (head, relation, tail), keeping the first.

    Duplicate candidates would otherwise occupy the top-K shortlist and crowd
    out the next distinct triple.
    """
    out: List[Triple] = []
    seen = set()
    for triple in triples or []:
        key = (_norm(triple.head), _norm(triple.relation), _norm(triple.tail))
        if key in seen:
            continue
        seen.add(key)
        out.append(triple)
    return out


def parse_triples(lines: Iterable[object]) -> List[Triple]:
    out: List[Triple] = []
    for line in lines or []:
        if isinstance(line, Triple):
            out.append(line)
            continue
        triple = parse_triple(str(line))
        if triple is not None:
            out.append(triple)
    return dedupe(out)


def summarize(triple: Triple) -> str:
    """Readable rendering of a requirement or claim, used in feedback text."""
    head = "" if triple.head_unknown else triple.head
    tail = "" if triple.tail_unknown else triple.tail
    if head and tail:
        return f"{head} {triple.relation} {tail}"
    if head:
        return f"{head} {triple.relation} ?"
    if tail:
        return f"? {triple.relation} {tail}"
    return triple.relation
