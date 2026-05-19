RAEv2 Diffusers integration
===========================

This repository mirrors the layout used for upstream Hugging Face Diffusers integration.
The native implementation lives under `src/diffusers` and is imported at runtime as
`raev2_diffusers` so it does not shadow the installed `diffusers` package.

Components
----------

- `models/autoencoders/autoencoder_rae.py` exposes `RAEModel` (`ModelMixin` / `ConfigMixin`).
- `models/transformers/transformer_ddt.py` exposes `DiTwDDTHead` and `DiTwDDTHeadIG`.
- `schedulers/scheduling_flow_match_rae.py` exposes training transport, ODE sampler, and
  `RAEV2FlowMatchScheduler`.
- `pipelines/raev2/pipeline_raev2.py` exposes `RAEV2Pipeline` for latent sampling.

Convert a stage-2 checkpoint
----------------------------

```bash
python scripts/convert_raev2_to_diffusers.py \
  --checkpoint path/to/stage2.pt \
  --output raev2-stage2-diffusers \
  --config configs/stage2/training/imagenet-dinov3l-k7.yaml \
  --check-load
```

The output directory contains:

```text
model_index.json
scheduler/scheduler_config.json
transformer/config.json
transformer/diffusion_pytorch_model.safetensors
```

Training still uses the YAML configs under `configs/`, which now reference
`raev2_diffusers.models...` targets instead of the legacy `stage1` / `stage2.models` modules.

Upstreaming
-----------

To contribute these classes to `huggingface/diffusers`, copy the files under
`src/diffusers` into the matching Diffusers package paths and register them in the
library lazy-import tables.
