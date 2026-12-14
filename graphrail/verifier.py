"""Extraction, alignment and diagnosis wired together: one call per step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

from .alignment import DEFAULT_THRESHOLD, DEFAULT_TOP_K
from .claims import ground_claims
from .diagnosis import State, StepDiagnosis, anchor_keys, diagnose_step
from .encoder import DEFAULT_ENCODER, SentenceEncoder
from .extractor import BaseExtractor
from .triples import Triple


@dataclass
class VerifierConfig:
    threshold: float = DEFAULT_THRESHOLD
    top_k: int = DEFAULT_TOP_K
    propagate_slots: bool = True
    ground_claims: bool = True


class Verifier:
    def __init__(
        self,
        extractor: BaseExtractor,
        encoder: Optional[SentenceEncoder] = None,
        config: Optional[VerifierConfig] = None,
        encoder_name: str = DEFAULT_ENCODER,
    ) -> None:
        self.extractor = extractor
        self.encoder = encoder or SentenceEncoder(encoder_name)
        self.config = config or VerifierConfig()

    # -- graph construction ----------------------------------------------
    def question_graph(self, question: str) -> List[Triple]:
        """Built once per question; slots stay unresolved (answer-agnostic)."""
        return self.extractor.question_graph(question)

    def document_graph(self, documents: Sequence[str]) -> List[Triple]:
        """Documents are processed independently, then pooled."""
        triples: List[Triple] = []
        for document in documents:
            triples.extend(self.extractor.document_graph(document))
        return triples

    def think_graph(self, step: str) -> List[Triple]:
        return self.extractor.think_graph(step)

    # -- one step ---------------------------------------------------------
    def diagnose(
        self,
        requirements: Sequence[Triple],
        doc_pool: Sequence[Triple],
        asserted: Sequence[Triple],
        *,
        turn: int = 0,
        bindings: Optional[Dict[str, str]] = None,
    ) -> StepDiagnosis:
        """Diagnose one reasoning step against the evidence it may use."""
        step = diagnose_step(
            requirements,
            doc_pool,
            list(asserted),
            self.encoder,
            turn=turn,
            bindings=bindings,
            threshold=self.config.threshold,
            top_k=self.config.top_k,
            propagate_slots=self.config.propagate_slots,
        )
        if self.config.ground_claims:
            reported = [
                key
                for d in step.diagnoses
                if d.state in (State.UNSUPPORTED, State.CONFLICT)
                for key in anchor_keys(d.requirement)
            ]
            step.claims = ground_claims(
                asserted,
                doc_pool,
                self.encoder,
                threshold=self.config.threshold,
                top_k=self.config.top_k,
                skip=reported,
            )
        return step

    # -- convenience ------------------------------------------------------
    def warm(self, texts: Iterable[str]) -> None:
        """Pre-encode strings so per-step alignment hits the cache."""
        self.encoder.warm(list(texts))
