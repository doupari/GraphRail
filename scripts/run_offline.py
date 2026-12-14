#!/usr/bin/env python3
"""Audit completed trajectories and, with labels, score the detector.

    python scripts/run_offline.py \
        --trajectories examples/demo_trajectories.jsonl \
        --output out/audits.jsonl

Input is JSONL, one trajectory per line::

    {"uid": "...", "question": "...",
     "turns": [{"think": "...", "query": "...", "documents": ["...", "..."]}],
     "answer": "...", "predicted_answer": "..."}

With ``--labels`` (JSONL of ``{"uid": ..., "error": true}``) it also reports
precision, recall, F1 and F6 against those human labels.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from graphrail.config import build_verifier, load_config, merge_overrides  # noqa: E402
from graphrail.offline import Trajectory, audit, score  # noqa: E402


def read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectories", required=True, help="JSONL of trajectories")
    parser.add_argument("--output", help="JSONL of per-trajectory audits")
    parser.add_argument("--labels", help="JSONL of {uid, error} human labels")
    parser.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--limit", type=int, default=0, help="audit only the first N")
    parser.add_argument("--threshold", type=float, help="override verifier.threshold")
    parser.add_argument("--top-k", type=int, help="override verifier.top_k")
    parser.add_argument("--base-url", help="override extractor.base_url")
    parser.add_argument("--no-slot-propagation", action="store_true")
    args = parser.parse_args()

    config = merge_overrides(
        load_config(args.config),
        {
            "verifier.threshold": args.threshold,
            "verifier.top_k": args.top_k,
            "extractor.base_url": args.base_url,
            "verifier.propagate_slots": False if args.no_slot_propagation else None,
        },
    )
    verifier = build_verifier(config)

    records = read_jsonl(args.trajectories)
    if args.limit > 0:
        records = records[: args.limit]

    audits = []
    writer = None
    if args.output:
        pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = open(args.output, "w", encoding="utf-8")

    try:
        for position, record in enumerate(records, start=1):
            result = audit(Trajectory.from_dict(record), verifier)
            audits.append(result)
            if writer:
                writer.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
                writer.flush()
            flag = "ERROR" if result.error else "ok   "
            print(f"[{position}/{len(records)}] {flag} {result.uid}", flush=True)
    finally:
        if writer:
            writer.close()

    errors = sum(1 for a in audits if a.error)
    print(f"\n{len(audits)} trajectories, {errors} flagged ({errors / max(len(audits), 1):.1%})")

    if args.labels:
        labels = {str(r["uid"]): bool(r.get("error")) for r in read_jsonl(args.labels)}
        metrics = score(audits, labels)
        print(
            "scored on {n}: P={precision:.3f} R={recall:.3f} "
            "F1={f1:.3f} F6={f6:.3f} (tp={tp} fp={fp} tn={tn} fn={fn})".format(**metrics)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
