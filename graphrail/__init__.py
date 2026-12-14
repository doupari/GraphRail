"""GraphRail: graph-grounded step-level verification for search agents."""

from .alignment import DEFAULT_THRESHOLD, DEFAULT_TOP_K, Match, align
from .claims import ClaimDiagnosis, ground_claims
from .diagnosis import Diagnosis, State, StepDiagnosis, diagnose_step
from .encoder import DEFAULT_ENCODER, SentenceEncoder
from .extractor import BaseExtractor, ExtractorConfig, LocalExtractor, OpenAIExtractor, build_extractor
from .offline import Audit, Trajectory, Turn, audit, score
from .online import CONTENTS, Feedback, OnlineSteering, build_feedback
from .triples import Triple, is_unknown, parse_triple, parse_triples
from .verifier import Verifier, VerifierConfig

__version__ = "1.0.0"

__all__ = [
    "CONTENTS",
    "DEFAULT_ENCODER",
    "DEFAULT_THRESHOLD",
    "DEFAULT_TOP_K",
    "Audit",
    "BaseExtractor",
    "ClaimDiagnosis",
    "Diagnosis",
    "ExtractorConfig",
    "Feedback",
    "LocalExtractor",
    "Match",
    "OnlineSteering",
    "OpenAIExtractor",
    "SentenceEncoder",
    "State",
    "StepDiagnosis",
    "Trajectory",
    "Triple",
    "Turn",
    "Verifier",
    "VerifierConfig",
    "align",
    "audit",
    "build_extractor",
    "build_feedback",
    "diagnose_step",
    "ground_claims",
    "is_unknown",
    "parse_triple",
    "parse_triples",
    "score",
    "__version__",
]
