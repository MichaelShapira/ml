# Gemma 4 on AWS

## `gemma-4-e2b-on-ml-g5-xlarge.ipynb`

Deploys the SageMaker JumpStart model `huggingface-vlm-gemma-4-e2b-instruct` to a real-time endpoint on one `ml.g5.xlarge` instance (1 × NVIDIA A10G, 24 GB), then sends text and image requests to it.

The stock JumpStart notebook fails on `ml.g5.xlarge` with `CannotStartContainerError`. The JumpStart container image (`vllm:server-sagemaker-cuda-v2.0`) needs CUDA 13.0, and without an explicit `InferenceAmiVersion` the g5 host runs an older NVIDIA driver. This notebook sets `InferenceAmiVersion=al2023-ami-sagemaker-inference-gpu-4-1` (driver 580, CUDA 13.0) and adds vLLM settings sized for the A10G. Section 1 of the notebook explains the failure in detail, including a control experiment.

The comparison with the JumpStart notebook was made on **2026-12-07** (JumpStart spec v1.4.0). The notebook checks the current JumpStart spec at run time and warns if it has changed since then.

Tested end to end in `us-east-1` on 2026-12-07: deployment took about 24 minutes. The endpoint costs about USD 1.41 per hour until you run the clean-up cell.
