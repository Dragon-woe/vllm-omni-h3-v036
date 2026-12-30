# H3 v0.36 compatibility candidate

This repository is an independent, audited source snapshot, not the full upstream Git history. It preserves the upstream license and records exact source provenance.

- Public upstream source commit: `77cbf457daca3d83a7b999906da684f8626996a6` (original upstream tree `3e7b44112e18dfd74ddabde03fa0232dfbfd5f3c`).
- Reviewed candidate source tree: `61457058e85a0fb6af562af26a3442d3872bec63`.
- Source archive SHA-256: `e8f0343eedf2d66257b26b182e11f6c1a5adfae53dfe9508b8adef80ded33059`.
- Applied compatibility/experimental patch SHA-256: `75284a603881bd7104baf9a777f0b453eae15410c8047619d8dd3082dfc8db66`.
- Public A5 base: `quay.io/atlas-ci/vllm-ascend:v0.36.0rc0-a5`; upstream vLLM Core 0.36.0 pin `770a0d5eab903ce8c34f7fd24334cb190dabae94`.

Five H3 files add three reconstructed experiments from public source behavior. They are independent candidates, not original proprietary patches. All three opt-in switches remain off by default. Actual NPU correctness, precision and performance for these experiments remain unverified. Four public tracked data files were excluded from source-only distribution; Covo audio assets are unavailable in this snapshot:
- `docs/user_guide/diffusion/parallelism/mindiesd-evidence/ref2va-formal-requests.csv` (excluded data).
- `vllm_omni/model_executor/models/covo_audio/speaker_prompt/prompt_latent.npy` (excluded data).
- `vllm_omni/model_executor/models/covo_audio/speaker_prompt/prompt_token.npy` (excluded data).
- `vllm_omni/model_executor/models/covo_audio/speaker_prompt/speaker_embed.npy` (excluded data).

H3-only runtime acceptance, on compatible x86_64 A5: four- and eight-card HCCL numeric checks, model load and loopback health checks passed in the combined candidate environment. This does not establish generation accuracy, customer requests, throughput, latency, all optimization flags, other architectures, optional non-H3 dependencies, or reproducibility from these source snapshots alone. No model weights, customer inputs, internal logs, credentials or full upstream history are included.
