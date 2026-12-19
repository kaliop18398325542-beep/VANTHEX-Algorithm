# VANTHEX Bootstrap Weight Candidate

## Primary candidate

- Repository: `Qwen/Qwen3-1.7B`
- Publisher: Qwen
- License shown on model card: Apache-2.0
- Parameters: 1.7B
- Context: 32,768 tokens
- Format: SafeTensors, BF16 listing
- Intended role: initial Chinese-capable instruction/reasoning checkpoint for VANTHEX runtime
- Official page: https://huggingface.co/Qwen/Qwen3-1.7B

The official model card describes multilingual instruction following, reasoning, coding and tool-use capabilities. It documents Qwen3 support in Transformers and warns that Transformers versions older than 4.51.0 do not recognize the qwen3 architecture. Use a current compatible Transformers release and verify the exact model revision, license and file hashes before deployment.

## Why this candidate

It is a published, post-trained instruction model rather than a random initialization. Its BF16 weight payload is approximately 3.4 GB decimal by parameter-count arithmetic (1.7B x 2 bytes); actual repository download size can differ because parameter count is rounded and files include metadata. The A10 device previously identified in this project has about 23 GB VRAM, so this size class is a reasonable inference candidate, subject to runtime memory profiling and KV-cache/context settings.

## Download (when remote device access is available)

~~~bash
python -m pip install -U "transformers>=4.51.0" accelerate safetensors huggingface_hub
hf download Qwen/Qwen3-1.7B --local-dir /mnt/workspace/models/Qwen3-1.7B
~~~

Then configure:

~~~bash
export VANTHEX_MODEL_ID=/mnt/workspace/models/Qwen3-1.7B
python -m vanthex_algorithm.runtime.assistant
~~~

## Separation from VANTHEX-native weights

Do not rename this checkpoint as VANTHEX-Base and do not overwrite the 96M experimental architecture. This is an upstream pretrained foundation checkpoint used by the VANTHEX orchestration/runtime. VANTHEX-specific adapters or fine-tuned weights must be stored separately, with provenance, dataset licensing, training configuration and evaluation results.

## Download status

This commit only records the candidate and reproducible download instructions. It does not mean model files have been downloaded, verified or deployed. Before production use, record the exact repository commit, SHA-256 hashes, license copy and evaluation results.
