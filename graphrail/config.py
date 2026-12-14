"""Load a YAML config and build the pieces it describes."""

from __future__ import annotations

import copy
import pathlib
from typing import Any, Dict, Optional

from .encoder import SentenceEncoder
from .extractor import build_extractor
from .verifier import Verifier, VerifierConfig

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    import yaml

    source = pathlib.Path(path) if path else DEFAULT_CONFIG_PATH
    with open(source, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def merge_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides, e.g. ``verifier.threshold=0.5``."""
    merged = copy.deepcopy(config)
    for dotted, value in overrides.items():
        if value is None:
            continue
        node: Dict[str, Any] = merged
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return merged


def build_verifier(config: Dict[str, Any]) -> Verifier:
    encoder_cfg = config.get("encoder") or {}
    verifier_cfg = config.get("verifier") or {}
    encoder = SentenceEncoder(
        model_name=encoder_cfg.get("name", "BAAI/bge-large-en-v1.5"),
        device=encoder_cfg.get("device"),
        batch_size=int(encoder_cfg.get("batch_size", 64)),
    )
    return Verifier(
        extractor=build_extractor(config["extractor"]),
        encoder=encoder,
        config=VerifierConfig(
            threshold=float(verifier_cfg.get("threshold", 0.60)),
            top_k=int(verifier_cfg.get("top_k", 3)),
            propagate_slots=bool(verifier_cfg.get("propagate_slots", True)),
            ground_claims=bool(verifier_cfg.get("ground_claims", True)),
        ),
    )
