# GraphRail

**Where Search Agents Go Off the Rails: Graph-Grounded Step Level Verification** (AAAI 2027)

[project page](https://doupari.github.io/GraphRail-page/) ·
[arXiv](https://arxiv.org/abs/2611.06662)

A search agent can reach the right answer through reasoning the retrieved
documents never supported, and final-answer metrics cannot see it. GraphRail
checks every step instead — and without an LLM judge. The LLM only extracts
triples; every verdict after that follows explicit rules over the aligned
graphs, so each one is traceable to the comparison that produced it.

<p align="center"><img src="assets/motivation.png" width="540" alt="A trajectory whose final answer is right while an intermediate claim is unsupported"></p>

## Three axes, six states

<p align="center"><img src="assets/overview.png" width="860" alt="GraphRail overview: a graph extractor builds the question, document and reasoning graphs, and the Q-T, Q-D and D-T alignments give a per-requirement diagnosis"></p>

The question `Q`, the retrieved documents `D` and the current reasoning `T`
become triple graphs and are compared:

- **Q–D** — have the documents covered what the question requires?
- **Q–T** — does this step address the question's requirements?
- **D–T** — do the claimed values agree with the evidence?

Unknown answer entities stay as `ENTk` placeholders, so verification never
needs the gold answer. Each requirement lands in one state, tested top to
bottom:

| State | Q–D | Q–T | D–T | |
|---|---|---|---|---|
| `CONFLICT` | yes | yes | disagree | evidence and reasoning give different values |
| `UNSUPPORTED` | no | yes | – | a concrete value asserted with no evidence |
| `GROUNDED` | yes | yes | agree / – | supported and used |
| `UNUSED` | yes | no | – | retrieved but not used |
| `OPEN` | no | yes | – | addressed, value still unresolved |
| `MISSING` | no | no | – | neither retrieved nor addressed |

An alignment takes the top-K candidates by whole-triple cosine, scores each
field, and accepts the **minimum** over the requirement's known fields at
`θ = 0.60`. For a requirement with an open slot, document support counts only
when the accepted candidate supplies a value for it; that value then carries to
other requirements sharing the slot, which is what makes later hops verifiable.

## Install

```bash
pip install -r requirements.txt        # numpy, sentence-transformers, PyYAML
python -m unittest discover -s tests   # rule tests, no downloads
```

Add `pip install -e ".[local]"` only to run the extractor in-process rather
than on a server.

## Serve the extractor

Three task-specific LoRA adapters from one vLLM process:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --enable-lora --max-loras 3 --max-lora-rank 64 \
  --lora-modules \
    question=<question-adapter> \
    document=<document-adapter> \
    think=<think-adapter>
```

Keep the names `question`, `document` and `think`: they are what
`extractor.*_model` asks the server for. This serves on port 8000, where
`extractor.base_url` already points. Any OpenAI-compatible endpoint works; set
`extractor.backend: local` for no server.

## Offline: audit finished trajectories

```bash
python scripts/run_offline.py \
  --trajectories examples/demo_trajectories.jsonl \
  --output out/audits.jsonl \
  --labels labels.jsonl          # optional: reports P / R / F1 / F6
```

Each step is judged against the documents retrieved **before** it, so later
evidence cannot justify an earlier claim. A trajectory is flagged when any
step is `UNSUPPORTED` or `CONFLICT`, or any requirement is still `MISSING`
after the final turn.

Input is JSONL, one trajectory per line:

```json
{"uid": "q1", "question": "Who is the spouse of the actress who plays the Queen of Hearts?",
 "turns": [{"think": "I need to find ...", "query": "Queen of Hearts actress",
            "documents": ["Queen of Hearts is played by Helena Bonham Carter ..."]}],
 "answer": "Tim Burton", "predicted_answer": "Tim Burton"}
```

Add top-level `requirements` and per-turn `asserted_triples` /
`document_triples` to re-audit a saved run with no extractor at all.

## Online: steer a running agent

```python
from graphrail import OnlineSteering
from graphrail.config import build_verifier, load_config

steering = OnlineSteering(build_verifier(load_config()), question)

for turn in agent.run():
    feedback = steering.step(turn.think_text, turn.documents)
    if feedback:
        turn.next_prompt += feedback.text   # appended, never substituted
```

Online a step sees everything retrieved **through** the current turn. Each
state maps to a status line in one `<vg_hint>` block: `GROUNDED` and `UNUSED`
confirm the evidence found, the other four report what is wrong and suggest a
targeted next search.

```
<vg_hint>
Evidence notes for the original question. Keep unsupported values tentative and verify important missing links.
Question requirement 1: Ho Ching has spouse "ENT1".
Status: not found yet in retrieved evidence.
Suggested next search: "Ho Ching" has spouse.
</vg_hint>
```

The agent still writes its own queries and answer.

`python scripts/run_online.py --trajectories <file>` replays a trajectory and
prints the feedback, with no agent attached.

## Configuration

`configs/default.yaml` holds the paper's settings (`θ = 0.60`, `top_k = 3`,
BGE-large-en-v1.5); `--threshold` and `--top-k` override per run. `θ` is
calibrated for BGE-large, so re-tune it if you change `encoder.name`.

`online.content` selects how much of the hint is kept, for the feedback
ablation: `full` is the template above, `requirements` drops the
`Suggested next search` line, and `query` keeps nothing else.

## Layout

```
graphrail/
  triples.py     triple type, ENTk slots, parsing
  encoder.py     cached sentence embeddings
  alignment.py   top-K retrieval + per-field scoring
  diagnosis.py   the six states and slot propagation
  claims.py      grounding for claims outside the question's structure
  extractor.py   Q/D/T prompts, server and local backends
  verifier.py    one call per reasoning step
  offline.py     trajectory audit and scoring
  online.py      feedback templates and the steering hook
  config.py      load configs/default.yaml and build a verifier
```

## Citation

```bibtex
@inproceedings{jeon2027graphrail,
  title     = {Where Search Agents Go Off the Rails: Graph-Grounded Step Level Verification},
  author    = {Jeon, Hyeseo and Yoo, Seonho and Lee, Jay-Yoon},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
