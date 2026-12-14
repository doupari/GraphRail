#!/usr/bin/env python3
"""Replay trajectories through the online hook and show the steering text.

    python scripts/run_online.py --trajectories examples/demo_trajectories.jsonl

This is a *dry run*: it reports the feedback GraphRail would append at each
step, without an agent to act on it. Use it to inspect diagnoses before
wiring the hook into a live agent.

To steer a real agent, import the hook instead -- it is 4 lines::

    from graphrail import OnlineSteering
    steering = OnlineSteering(verifier, question)
    ...
    feedback = steering.step(think_text, documents_just_retrieved)
    if feedback:
        next_prompt += feedback.text
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from graphrail.config import build_verifier, load_config, merge_overrides  # noqa: E402
from graphrail.offline import Trajectory  # noqa: E402
from graphrail.online import CONTENTS, OnlineSteering  # noqa: E402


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
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--output", help="JSONL of per-step feedback")
    parser.add_argument("--config")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--content", choices=list(CONTENTS), help="override online.content")
    parser.add_argument("--base-url", help="override extractor.base_url")
    args = parser.parse_args()

    config = merge_overrides(
        load_config(args.config),
        {"online.content": args.content, "extractor.base_url": args.base_url},
    )
    verifier = build_verifier(config)
    online_cfg = config.get("online") or {}

    records = read_jsonl(args.trajectories)
    if args.limit > 0:
        records = records[: args.limit]

    writer = None
    if args.output:
        pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = open(args.output, "w", encoding="utf-8")

    try:
        for record in records:
            trajectory = Trajectory.from_dict(record)
            steering = OnlineSteering(
                verifier,
                trajectory.question,
                content=str(online_cfg.get("content", "full")),
                tagged=bool(online_cfg.get("tagged", True)),
            )
            print(f"\n=== {trajectory.uid}: {trajectory.question}")
            for requirement in steering.requirements:
                print(f"    requirement: {requirement}")

            for index, turn in enumerate(trajectory.turns):
                feedback = steering.step(turn.think, turn.documents)
                print(f"  -- turn {index} query={turn.query!r}")
                if feedback:
                    print("     " + feedback.text.strip().replace("\n", "\n     "))
                else:
                    print("     (no feedback: nothing to correct)")
                if writer:
                    writer.write(
                        json.dumps(
                            {
                                "uid": trajectory.uid,
                                "turn": index,
                                "states": feedback.states,
                                "feedback": feedback.text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    finally:
        if writer:
            writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
