"""Export intermediate 50M embeddings and pairwise cosine for Awakening.

The script imports only the model definition from the repository. It does not
modify or invoke the production pretraining/fine-tuning pipelines.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import lance
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import EEGPretrainModel  # noqa: E402


DEFAULT_DATA = "/mnt/tos/dataset/Awakening/part_00000000_00010000.lance"
DEFAULT_CHECKPOINT = (
    "/mnt/cfs/jianyu/5B_model_pretrain/runs/50m_bias_false_v3/"
    "20261206_091017/checkpoints/pretrain_checkpoint_3.pt"
)

REQUIRED_COLUMNS = [
    "num_tokens",
    "patch_len",
    "token_inputs",
    "token_channel_indices",
    "token_time_indices",
    "token_valid_mask",
]
OPTIONAL_COLUMNS = ["label", "subject_id", "dataset_key"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA, help="Processed Awakening Lance path")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/awakening_50m_bias_false_ckpt3_layer9_first1000"),
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument(
        "--layer",
        type=int,
        default=9,
        help="Transformer block using human/1-based numbering (default: 9)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--amp-dtype",
        choices=["none", "bf16", "fp16"],
        default="none",
        help="Optional CUDA autocast; embeddings are always saved as float32",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing files inside the selected local output directory",
    )
    return parser.parse_args()


def nested_value(value: Any, *names: str) -> Any:
    current = value
    for name in names:
        if isinstance(current, dict):
            current = current[name]
        else:
            current = getattr(current, name)
    return current


def checkpoint_model_config(checkpoint: dict[str, Any]) -> dict[str, Any]:
    if "config" not in checkpoint:
        raise KeyError("Checkpoint has no 'config'; exact model reconstruction is unsafe")
    if "shape_params" not in checkpoint:
        raise KeyError("Checkpoint has no 'shape_params'; exact model reconstruction is unsafe")

    config = checkpoint["config"]
    shape = checkpoint["shape_params"]
    result = {
        "profile": str(nested_value(config, "model", "profile")),
        "d_model": int(nested_value(config, "model", "d_model")),
        "n_heads": int(nested_value(config, "model", "n_heads")),
        "depth": int(nested_value(config, "model", "depth")),
        "mlp_ratio": float(nested_value(config, "model", "mlp_ratio")),
        "ffn_bias": bool(nested_value(config, "model", "ffn_bias")),
        "dropout": float(nested_value(config, "model", "dropout")),
        "n_channels": int(nested_value(config, "data", "n_channels")),
        "patch_len": int(shape["patch_len"]),
        "num_tokens": int(shape["num_tokens"]),
        "num_time_patches": int(shape["num_time_patches"]),
        "n_bands": int(shape["n_bands"]),
        "frames_per_patch": int(shape["frames_per_patch"]),
    }
    if result["profile"] != "50m_ffn_bias_false":
        raise ValueError(
            "Expected checkpoint profile='50m_ffn_bias_false', "
            f"got {result['profile']!r}"
        )
    if result["ffn_bias"]:
        raise ValueError("Checkpoint declares ffn_bias=True; refusing biasless analysis")
    return result


def build_model(
    checkpoint: dict[str, Any], model_config: dict[str, Any], device: torch.device
) -> EEGPretrainModel:
    model = EEGPretrainModel(
        input_dim=model_config["patch_len"],
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        depth=model_config["depth"],
        mlp_ratio=model_config["mlp_ratio"],
        dropout=model_config["dropout"],
        n_channels=model_config["n_channels"],
        n_time_patches=model_config["num_time_patches"],
        n_bands=model_config["n_bands"],
        frames_per_patch=model_config["frames_per_patch"],
        ffn_bias=False,
    )
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a dict 'model_state_dict'")
    model.load_state_dict(state, strict=True)

    for block_index, block in enumerate(model.encoder.encoder.layers):
        if block.linear1.bias is not None or block.linear2.bias is not None:
            raise RuntimeError(f"Transformer block {block_index} unexpectedly has FFN bias")

    return model.to(device).eval()


def available_columns(dataset: lance.LanceDataset) -> list[str]:
    names = set(dataset.schema.names)
    missing = [name for name in REQUIRED_COLUMNS if name not in names]
    if missing:
        raise KeyError(f"Awakening Lance is missing required columns: {missing}")
    return REQUIRED_COLUMNS + [name for name in OPTIONAL_COLUMNS if name in names]


def rows_to_batch(
    rows: list[dict[str, Any]], model_config: dict[str, Any]
) -> tuple[dict[str, torch.Tensor], dict[str, list[Any]]]:
    expected_tokens = model_config["num_tokens"]
    expected_patch_len = model_config["patch_len"]

    for row_index, row in enumerate(rows):
        geometry = (int(row["num_tokens"]), int(row["patch_len"]))
        expected = (expected_tokens, expected_patch_len)
        if geometry != expected:
            raise ValueError(
                f"Lance/checkpoint geometry mismatch at batch row {row_index}: "
                f"data={geometry}, checkpoint={expected}"
            )

    token_inputs = np.stack(
        [
            np.asarray(row["token_inputs"], dtype=np.float32).reshape(
                expected_tokens, expected_patch_len
            )
            for row in rows
        ]
    )
    channel_indices = np.stack(
        [np.asarray(row["token_channel_indices"], dtype=np.int64) for row in rows]
    )
    time_indices = np.stack(
        [np.asarray(row["token_time_indices"], dtype=np.int64) for row in rows]
    )
    valid_mask = np.stack(
        [np.asarray(row["token_valid_mask"], dtype=np.bool_) for row in rows]
    )

    if channel_indices.shape != (len(rows), expected_tokens):
        raise ValueError(f"Unexpected channel-index shape: {channel_indices.shape}")
    if time_indices.shape != (len(rows), expected_tokens):
        raise ValueError(f"Unexpected time-index shape: {time_indices.shape}")
    if valid_mask.shape != (len(rows), expected_tokens):
        raise ValueError(f"Unexpected token-valid-mask shape: {valid_mask.shape}")
    if channel_indices.min() < 0 or channel_indices.max() >= model_config["n_channels"]:
        raise ValueError("token_channel_indices exceed checkpoint channel embeddings")
    if time_indices.min() < 0 or time_indices.max() >= model_config["num_time_patches"]:
        raise ValueError("token_time_indices exceed checkpoint time embeddings")
    if np.any(valid_mask.sum(axis=1) == 0):
        raise ValueError("At least one sample has no valid tokens")

    tensors = {
        "token_inputs": torch.from_numpy(token_inputs),
        "token_channel_indices": torch.from_numpy(channel_indices),
        "token_time_indices": torch.from_numpy(time_indices),
        "token_valid_mask": torch.from_numpy(valid_mask),
    }
    metadata = {
        name: [row.get(name) for row in rows]
        for name in OPTIONAL_COLUMNS
        if name in rows[0]
    }
    return tensors, metadata


def forward_to_layer(
    model: EEGPretrainModel,
    token_inputs: torch.Tensor,
    token_channel_indices: torch.Tensor,
    token_time_indices: torch.Tensor,
    layer_index: int,
) -> torch.Tensor:
    x = model.tokenizer(token_inputs)
    x = x + model.channel_embed(token_channel_indices)
    x = x + model.time_embed(token_time_indices)
    for index, block in enumerate(model.encoder.encoder.layers):
        x = block(x)
        if index == layer_index:
            return x
    raise IndexError(f"Layer index {layer_index} was not reached")


def masked_mean(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    weights = valid_mask.unsqueeze(-1).to(dtype=tokens.dtype)
    denominator = weights.sum(dim=1).clamp_min(1)
    return (tokens * weights).sum(dim=1) / denominator


def autocast_context(device: torch.device, amp_dtype: str):
    if amp_dtype == "none":
        return contextlib.nullcontext()
    if device.type != "cuda":
        raise ValueError("--amp-dtype bf16/fp16 requires a CUDA device")
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_files = [
        "embeddings.pt",
        "embeddings.npy",
        "cosine_similarity.pt",
        "cosine_similarity.npy",
        "summary.json",
    ]
    existing = [output_dir / name for name in expected_files if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Output files already exist: {existing}. Pass --overwrite to replace them."
        )


def main() -> None:
    args = parse_args()
    if args.num_samples <= 1:
        raise ValueError("--num-samples must be greater than 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    ensure_output_dir(args.output_dir, args.overwrite)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")
    model_config = checkpoint_model_config(checkpoint)
    checkpoint_epoch = checkpoint.get("epoch")
    checkpoint_global_step = checkpoint.get("global_step")

    layer_index = args.layer - 1
    if layer_index < 0 or layer_index >= model_config["depth"]:
        raise ValueError(
            f"--layer must be within [1, {model_config['depth']}], got {args.layer}"
        )
    model = build_model(checkpoint, model_config, device)
    del checkpoint

    dataset = lance.dataset(args.data)
    columns = available_columns(dataset)
    num_samples = min(args.num_samples, dataset.count_rows())
    if num_samples <= 1:
        raise RuntimeError(f"Awakening dataset contains only {num_samples} rows")

    all_embeddings: list[torch.Tensor] = []
    all_metadata: dict[str, list[Any]] = {}
    for start in range(0, num_samples, args.batch_size):
        stop = min(start + args.batch_size, num_samples)
        rows = dataset.take(indices=list(range(start, stop)), columns=columns).to_pylist()
        batch, metadata = rows_to_batch(rows, model_config)
        batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}

        with torch.inference_mode(), autocast_context(device, args.amp_dtype):
            token_embeddings = forward_to_layer(
                model=model,
                token_inputs=batch["token_inputs"],
                token_channel_indices=batch["token_channel_indices"],
                token_time_indices=batch["token_time_indices"],
                layer_index=layer_index,
            )
            embeddings = masked_mean(token_embeddings, batch["token_valid_mask"])

        all_embeddings.append(embeddings.float().cpu())
        for name, values in metadata.items():
            all_metadata.setdefault(name, []).extend(values)
        print(f"embedded {stop}/{num_samples}", flush=True)

    embeddings = torch.cat(all_embeddings, dim=0).contiguous()
    normalized = F.normalize(embeddings, p=2, dim=1, eps=1e-12)
    cosine = (normalized @ normalized.T).contiguous()

    symmetry_error = float((cosine - cosine.T).abs().max().item())
    diagonal_error = float((cosine.diagonal() - 1.0).abs().max().item())
    off_diagonal_mask = ~torch.eye(num_samples, dtype=torch.bool)
    off_diagonal = cosine[off_diagonal_mask]

    provenance = {
        "data": str(args.data),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_global_step": checkpoint_global_step,
        "requested_layer_1_based": int(args.layer),
        "layer_index_0_based": int(layer_index),
        "pooling": "token_valid_mask_weighted_mean",
        "row_selection": f"first_{num_samples}_in_lance_order",
        "amp_dtype": args.amp_dtype,
        "model": model_config,
    }
    torch.save(
        {
            "embeddings": embeddings,
            "sample_indices": torch.arange(num_samples, dtype=torch.long),
            "metadata": all_metadata,
            "provenance": provenance,
        },
        args.output_dir / "embeddings.pt",
    )
    np.save(args.output_dir / "embeddings.npy", embeddings.numpy())
    torch.save(
        {
            "cosine_similarity": cosine,
            "sample_indices": torch.arange(num_samples, dtype=torch.long),
            "provenance": provenance,
        },
        args.output_dir / "cosine_similarity.pt",
    )
    np.save(args.output_dir / "cosine_similarity.npy", cosine.numpy())

    summary = {
        "num_samples": int(num_samples),
        "embedding_shape": list(embeddings.shape),
        "cosine_shape": list(cosine.shape),
        "embedding_dtype": str(embeddings.dtype),
        "cosine_dtype": str(cosine.dtype),
        "off_diagonal_cosine": {
            "mean": float(off_diagonal.mean().item()),
            "std": float(off_diagonal.std().item()),
            "min": float(off_diagonal.min().item()),
            "max": float(off_diagonal.max().item()),
        },
        "max_symmetry_error": symmetry_error,
        "max_diagonal_error_from_one": diagonal_error,
        "provenance": provenance,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"saved embeddings: {tuple(embeddings.shape)}", flush=True)
    print(f"saved cosine: {tuple(cosine.shape)}", flush=True)
    print(f"output directory: {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
