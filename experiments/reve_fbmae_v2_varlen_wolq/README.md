# REVE-FBMAE variable-length training (model registry edition)

This directory is a self-contained copy of the paired variable-length training
pipeline. It does **not** write to `/mnt/cfs/chenx`; the copied REVE source and HF
template live under `upstream/`.

## Model registry

`scripts/model_registry.py` is the single source of truth for model variants.

| registry name | learnable query | auxiliary query loss | export |
|---|---:|---:|---|
| `reve_varlen_wo_learnable_query` (default) | no | no | 139-tensor encoder artifact |
| `reve_varlen_learnable_query` | yes | yes | legacy strict 140-tensor HF artifact |

The default model is the user-supplied
`dual_head_mae_varlen_WOLearnableQuery.py`, stored as
`scripts/dual_head_mae_varlen_wo_learnable_query.py`. The primary waveform and
bandpower losses are unchanged. Trainer-side auxiliary metrics are emitted as
zero for the no-query model so distributed metric packet layouts stay stable.

## Required runtime inputs

- Python packages checked by `launch_cloud.sh`: PyTorch, PyLance >= 7, PyArrow,
  einops, transformers, safetensors, packaging.
- A prebuilt train index and, unless `--no-validation` is used, validation index.
- COS credentials via `REVE_COS_CREDENTIAL_FILE`. Credentials are never bundled.
- Two 8-GPU nodes by default (`WORLD_SIZE=16`, `LOCAL_WORLD_SIZE=8`).

## TiONE launch

Place this directory under the user's own CFS project, then launch the same
command on both TiONE nodes (the platform supplies rank/master variables):

```bash
export REVE_VARLEN_EXP_ROOT=/mnt/cfs/jianyu/5B_model_pretrain/experiments/reve_fbmae_v2_varlen_wolq
export REVE_VARLEN_ALLOWED_CFS_ROOT=/mnt/cfs/jianyu/5B_model_pretrain
export REVE_COS_CREDENTIAL_FILE=/mnt/cfs/jianyu/keys/tencent_cos.txt

bash "$REVE_VARLEN_EXP_ROOT/launch_cloud.sh" \
  "$REVE_VARLEN_EXP_ROOT/runs/wolq_run_001" \
  --model-name reve_varlen_wo_learnable_query \
  --index /path/to/data_index_train \
  --validation-index /path/to/data_index_val
```

The launcher refuses an output outside this experiment directory. To select the
legacy model, pass `--model-name reve_varlen_learnable_query
--token-avg-lambda 0.1` explicitly.

## Verification

Static and model checks:

```bash
python3 -B scripts/verify_pipeline.py \
  --model-name reve_varlen_wo_learnable_query \
  --skip-index
```

For a full acceptance test, omit `--skip-index` and pass the real train/val
index directories. No TiONE submit helper or credential file from the source
experiment was copied.

## Checkpoint/export difference

Both variants save full `last.pt`, periodic checkpoints, and `encoder.pth`.
The legacy variant additionally produces strict HF exports containing
`cls_query_token`. The no-query model cannot truthfully satisfy that contract;
it produces `encoder_exports/.../encoder.safetensors` plus provenance instead.

