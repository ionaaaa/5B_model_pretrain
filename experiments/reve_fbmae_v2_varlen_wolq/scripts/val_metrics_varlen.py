"""Exact float64 additive R2 and PCC computation for periodic epoch validation across datasets AND 10 length buckets."""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np
import torch

from bandpower_targets_varlen import BAND_NAMES
from window_rules import H_BUCKETS, H_DURATIONS_SEC, H_SAMPLE_LENS


def waveform_per_example_moments(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return `[B, 8]` float64 additive moments: `[n, sy, sp, syy, spp, syp, abs_err, sq_err]`."""
    # prediction/target: [B, N, P]; optional valid_mask: [B, N] bool
    if valid_mask is None:
        y = target.detach().double().flatten(1)
        p = prediction.detach().double().flatten(1)
        err = p - y
        return torch.stack(
            [
                torch.full((len(y),), float(y.shape[1]), dtype=torch.float64, device=y.device),
                y.sum(1),
                p.sum(1),
                y.square().sum(1),
                p.square().sum(1),
                (y * p).sum(1),
                err.abs().sum(1),
                err.square().sum(1),
            ],
            dim=1,
        )
    v = valid_mask.detach().double().unsqueeze(-1)  # [B, N, 1]
    y = target.detach().double() * v
    p = prediction.detach().double() * v
    err = (p - y) * v
    n = v.squeeze(-1).sum(dim=1) * float(target.shape[-1])
    return torch.stack(
        [
            n,
            y.sum(dim=(1, 2)),
            p.sum(dim=(1, 2)),
            y.square().sum(dim=(1, 2)),
            p.square().sum(dim=(1, 2)),
            (y * p).sum(dim=(1, 2)),
            err.abs().sum(dim=(1, 2)),
            err.square().sum(dim=(1, 2)),
        ],
        dim=1,
    )


def bandpower_per_example_moments(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return `[B, F, 8]` float64 additive moments strictly over `valid_mask == True`."""
    v = valid_mask.detach().double().unsqueeze(-1)  # [B, N, F, 1]
    y = target.detach().double() * v
    p = prediction.detach().double() * v
    err = (p - y) * v
    frames_per_patch = float(prediction.shape[-1])
    n = v.squeeze(-1).sum(dim=1) * frames_per_patch  # [B, F]
    sy = y.sum(dim=(1, 3))
    sp = p.sum(dim=(1, 3))
    syy = y.square().sum(dim=(1, 3))
    spp = p.square().sum(dim=(1, 3))
    syp = (y * p).sum(dim=(1, 3))
    abs_err = err.abs().sum(dim=(1, 3))
    sq_err = err.square().sum(dim=(1, 3))
    return torch.stack([n, sy, sp, syy, spp, syp, abs_err, sq_err], dim=-1)


def moments_to_metrics(values8: np.ndarray | list[float]) -> dict[str, float | int | str | None]:
    """Convert `[n, sy, sp, syy, spp, syp, abs_err, sq_err]` into exact MAE, MSE, RMSE, R2 (retains negative), PCC."""
    n, sy, sp, syy, spp, syp, absolute, squared = [float(x) for x in values8]
    if n <= 0.0:
        return {
            "masked_points": 0,
            "status": "no_samples",
            "mae": None,
            "mse": None,
            "rmse": None,
            "r2": None,
            "pcc": None,
        }
    target_ss = max(0.0, syy - sy * sy / n)
    pred_ss = max(0.0, spp - sp * sp / n)
    cov = syp - sy * sp / n
    corr = cov / math.sqrt(target_ss * pred_ss) if (target_ss > 1e-12 and pred_ss > 1e-12) else None
    r2_val = (1.0 - squared / target_ss) if target_ss > 1e-12 else None
    if r2_val is not None and not math.isfinite(r2_val):
        r2_val = None
    return {
        "masked_points": int(round(n)),
        "status": "ok" if corr is not None else "undefined_correlation",
        "mae": absolute / n,
        "mse": squared / n,
        "rmse": math.sqrt(squared / n),
        "r2": r2_val,
        "pcc": max(-1.0, min(1.0, corr)) if (corr is not None and math.isfinite(corr)) else None,
    }


def _row_from_totals(label_fields: dict, w_row: np.ndarray, b_mat: np.ndarray) -> dict:
    wm = moments_to_metrics(w_row[2:])
    bm_all = moments_to_metrics(b_mat.sum(axis=0))
    per_band_r2 = {}
    per_band_pcc = {}
    valid_b_r2 = []
    valid_b_pcc = []
    for bi, bname in enumerate(BAND_NAMES):
        bm = moments_to_metrics(b_mat[bi])
        per_band_r2[bname] = bm["r2"]
        per_band_pcc[bname] = bm["pcc"]
        if bm["r2"] is not None:
            valid_b_r2.append(bm["r2"])
        if bm["pcc"] is not None:
            valid_b_pcc.append(bm["pcc"])
    return {
        **label_fields,
        "windows": int(round(float(w_row[0]))),
        "hours": round(float(w_row[1]) / 200.0 / 3600.0, 4),
        "wave_mae": wm["mae"],
        "wave_rmse": wm["rmse"],
        "wave_r2": wm["r2"],
        "wave_pcc": wm["pcc"],
        "band_pooled_r2": bm_all["r2"],
        "band_pooled_pcc": bm_all["pcc"],
        "band_balanced_r2": statistics.mean(valid_b_r2) if valid_b_r2 else None,
        "band_balanced_pcc": statistics.mean(valid_b_pcc) if valid_b_pcc else None,
        **{f"band_r2_{b}": per_band_r2[b] for b in BAND_NAMES},
        **{f"band_pcc_{b}": per_band_pcc[b] for b in BAND_NAMES},
    }


def summarize_and_write_val_metrics(
    output_dir: Path,
    epoch: int,
    step: int,
    dataset_names: list[str],
    wave_totals: np.ndarray,
    band_totals: np.ndarray,
    val_loss_summary: dict,
    h_wave_totals: np.ndarray | None = None,
    h_band_totals: np.ndarray | None = None,
) -> dict:
    """Summarize pooled + macro + per-dataset + per-length-bucket R2/PCC and write atomic JSON + CSVs."""
    per_ds_rows = [
        _row_from_totals({"dataset": name}, wave_totals[idx], band_totals[idx])
        for idx, name in enumerate(dataset_names)
    ]

    per_h_rows = []
    if h_wave_totals is not None and h_band_totals is not None:
        for hi, (h_val, t_len, dur_s) in enumerate(zip(H_BUCKETS, H_SAMPLE_LENS, H_DURATIONS_SEC)):
            per_h_rows.append(
                _row_from_totals(
                    {"h_patches": int(h_val), "samples": int(t_len), "duration_sec": round(float(dur_s), 2)},
                    h_wave_totals[hi],
                    h_band_totals[hi],
                )
            )

    pooled_wave = moments_to_metrics(wave_totals.sum(axis=0)[2:])
    pooled_band_all = moments_to_metrics(band_totals.sum(axis=(0, 1)))
    pooled_by_band = {bname: moments_to_metrics(band_totals[:, bi].sum(axis=0)) for bi, bname in enumerate(BAND_NAMES)}

    def macro_of(rows: list[dict], key: str) -> dict[str, float | int | None]:
        vals = [r[key] for r in rows if r[key] is not None]
        return {"mean": statistics.mean(vals) if vals else None, "count": len(vals)}

    summary = {
        "epoch": int(epoch),
        "step": int(step),
        "datasets": len(dataset_names),
        "windows": int(round(float(wave_totals[:, 0].sum()))),
        "hours": round(float(wave_totals[:, 1].sum()) / 200.0 / 3600.0, 4),
        "val_loss": val_loss_summary,
        "waveform": {
            "pooled": pooled_wave,
            "macro": {
                "r2": macro_of(per_ds_rows, "wave_r2"),
                "pcc": macro_of(per_ds_rows, "wave_pcc"),
                "mae": macro_of(per_ds_rows, "wave_mae"),
                "rmse": macro_of(per_ds_rows, "wave_rmse"),
            },
            "negative_r2_datasets": sum(1 for r in per_ds_rows if r["wave_r2"] is not None and r["wave_r2"] < 0.0),
        },
        "bandpower": {
            "pooled_all_bands": pooled_band_all,
            "pooled_by_band": pooled_by_band,
            "balanced_mean_r2": statistics.mean(
                [pooled_by_band[b]["r2"] for b in BAND_NAMES if pooled_by_band[b]["r2"] is not None]
            )
            if any(pooled_by_band[b]["r2"] is not None for b in BAND_NAMES)
            else None,
            "balanced_mean_pcc": statistics.mean(
                [pooled_by_band[b]["pcc"] for b in BAND_NAMES if pooled_by_band[b]["pcc"] is not None]
            )
            if any(pooled_by_band[b]["pcc"] is not None for b in BAND_NAMES)
            else None,
            "macro": {
                "band_balanced_r2": macro_of(per_ds_rows, "band_balanced_r2"),
                "band_balanced_pcc": macro_of(per_ds_rows, "band_balanced_pcc"),
            },
        },
        "by_length_bucket": per_h_rows,
    }

    metrics_dir = output_dir / "val_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = metrics_dir / f"epoch{epoch:03d}_summary.json"
    pending_json = metrics_dir / f"epoch{epoch:03d}_summary.pending.json"
    pending_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending_json, json_path)

    csv_path = metrics_dir / f"epoch{epoch:03d}_per_dataset.csv"
    if per_ds_rows:
        pending_csv = metrics_dir / f"epoch{epoch:03d}_per_dataset.pending.csv"
        fieldnames = list(per_ds_rows[0].keys())
        with pending_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted(per_ds_rows, key=lambda r: (r["wave_r2"] is None, r["wave_r2"] or 0.0, r["dataset"])))
        os.replace(pending_csv, csv_path)

    h_csv_path = metrics_dir / f"epoch{epoch:03d}_per_length_bucket.csv"
    if per_h_rows:
        pending_h = metrics_dir / f"epoch{epoch:03d}_per_length_bucket.pending.csv"
        h_fields = list(per_h_rows[0].keys())
        with pending_h.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=h_fields)
            writer.writeheader()
            writer.writerows(per_h_rows)
        os.replace(pending_h, h_csv_path)

    summary["summary_json"] = str(json_path)
    summary["per_dataset_csv"] = str(csv_path)
    summary["per_length_bucket_csv"] = str(h_csv_path) if per_h_rows else None
    return summary
