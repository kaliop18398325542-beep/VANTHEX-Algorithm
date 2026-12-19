# VANTHEX v0.6 — tool use policy

This extends the original VANTHEX 294,819,840-parameter run-004 FP16 base and
the v0.5 embodied bundle. It trains a rank-8 adaptation of the native output
projection for 12 reserved-in-context action-code byte tokens, a lexical
routing branch and an execution-feedback classifier. The native base weights
are frozen (no replacement model). The LoRA parameters are learned and
applied at the action decoding position; this is not a general freely
generated tool-call language model. Tool arguments are bound by validated
deterministic extraction, not generated from scratch.

## Actual connected local capabilities

- Repository calculator, BM25 local retrieval, Dijkstra shortest path, and
  two-step path then calculation using the actual previous tool result.
- v0.5 image, video, PCM audio and calibrated depth adapters, supplied as
  in-memory host media references. A selected handle must be unambiguous and
  its modality must match. No model-generated filesystem paths are opened.
- Camera, microphone and speaker only with explicit host grant and fixed
  explicit commands. OS permissions and hardware still apply. No physical
  device was available in training; permission denial is real.
- Abstention for unsupported requests, and a trained follow-up selector for
  executed, missing input, invalid argument, permission denied, unavailable
  or abstained outcomes. The actual runtime status always wins if predicted
  feedback differs.

No ChatGPT account connectors, credentials, arbitrary shell, unrestricted
browser, web search or private account access are passed to the model.

## Usage

Use the exact run-004 base required by the index hash in config.json.
Install the package, torch and weights extras; optional media/device
dependencies are documented in embodied-v05.md.

```sh
python -m pip install -e ".[torch,weights]"
python -m vanthex_algorithm.runtime.tool_policy --base /path/to/checkpoint --embodied-bundle weights/embodied-v05 --policy-bundle weights/tool-policy-v06 --ask "A 到 E 的距离乘以 4"
python -m vanthex_algorithm.runtime.tool_policy --base /path/to/checkpoint --embodied-bundle weights/embodied-v05 --policy-bundle weights/tool-policy-v06 --image photo /local/photo.png --ask "分析图片 @photo"
python -m vanthex_algorithm.runtime.tool_policy --base /path/to/checkpoint --embodied-bundle weights/embodied-v05 --policy-bundle weights/tool-policy-v06 --grant camera --ask "打开摄像头"
```

For Python use, construct ToolAssistant and call reply(question, assets), where
assets is a dictionary mapping explicitly named references to kind/value
objects. Depth also requires calibration. See the CLI for input formats.
Tools are not executed merely because they appear in the model's text.

## Reproduce training

```sh
python tools/train_tool_policy.py --base /path/to/checkpoint --embodied weights/embodied-v05 --out weights/tool-policy-v06
python tools/evaluate_tool_policy.py --base /path/to/checkpoint --embodied weights/embodied-v05 --bundle weights/tool-policy-v06
python -m pytest -q
```

Original bilingual prompt templates, procedural media and real local tool
execution traces are included. Training uses supervised cross-entropy for
action choice, native output projection and execution-state follow-up; the
recorded reward is a label, not reinforcement learning. The small test set
uses separate prompt templates and the same restricted tools. Read the
full reports, including initial variant and smoke ablations, for accuracy
and limitations. Do not interpret this as universal tool understanding.

## Measured selection of deployment variant

The primary policy reached 47/49 held-out action + execution-status/output
matches (6/49 initially; loss 5.6455 -> 0.1857), plus 14/15 on the additional
smoke suite. Feedback labels matched 49/49; actual device access was not
granted. 45,266 trainable parameters changed, including 10,336 native
rank-8 parameters. A second experiment with an explicit auxiliary native
action-token loss (`--native-aux`) improved native-only+LoRA smoke action
accuracy from 1/15 to 5/15 but lowered the complete policy regression
to 40/49. Both weight variants and their reports are preserved; the more
accurate main policy is the default. The native branch alone is not
sufficient for reliable tool use. The explicit argument parser and
authored lexical branch remain important. Total repository tests:
508 passed, one skipped (optional dependency); no physical device access.
