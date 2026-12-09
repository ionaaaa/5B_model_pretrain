"""16-GPU Variable-Length RAM Corpus, Affine-FP16 Cross-Page Stitcher, and Plan-B 3-Tier Sampler for pretrain_V2.

Key design guarantees:
  1. Recording/segment-intact contiguous fragment partitioning across world=16 ranks (~1.001x S3 read amp,
     0.0% cross-rank page loss, < 120 GiB/rank << 155 GiB hard limit).
  2. Anchor-centered float64 affine FP16 page storage + per-page (mean_w, std_w) float32 (0.2% RAM) with
     per-page relative dead-channel threshold `std < max(1e-15, 1e-4 * median_live_std)`:
       - Zero FP16 overflow on giant-amplitude datasets (ds005262, maxabs ~ 9.1e5).
       - Zero false dead-channel rejection on double-scaled datasets (ds004577, std ~ 2.2e-11).
       - Accurate dynamic filtering of mid-recording flat/saturated HBN pages (pool_bad=True).
  3. Exact cross-page float32 stitching for long windows (15s/20s/30s) and cross-boundary event windows,
     plus zero-leakage 10s parent context `ctx_eeg` slicing for short windows H in {1, 2, 3}.
  4. Plan-B 3-tier weighted sampling (Clinical 28% / Sleep 12% / Public 60% with HBN_R1_R9 merged,
     alpha=0.65, water-filling max_rep=6.0x, emd<=1.0x) and 70% event / 30% continuous mix inside each
     event-bearing dataset, with deterministic 16-rank bucket alignment after post-QC synchronization.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as futures_wait
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import _runtime_env
import window_rules as wr

import lance  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

CREDENTIAL_FILE = Path(
    os.environ.get("REVE_COS_CREDENTIAL_FILE", _runtime_env.EXP_ROOT / "credentials" / "tencent_cos.txt")
)
PROCESSED_ENDPOINT = "https://omni-eeg-processed-1442740494.cos.ap-beijing.myqcloud.com"
MAX_RANK_RAM_BYTES = 155 * (2**30)
PAGE_SAMPLES = 2000

HBN_DATASET_IDS = frozenset({
    "ds005505", "ds005506", "ds005507", "ds005508", "ds005509",
    "ds005510", "ds005511", "ds005512", "ds005514",
})

# Default Plan-B fixed intra-tier share weights (normalized across whichever members are present).
TIER_A_CLINICAL_WEIGHTS: Dict[str, float] = {
    "tueg": 24.0,
    "tusz": 2.5,
    "nmt": 1.5,
}
TIER_B_SLEEP_WEIGHTS: Dict[str, float] = {
    "physionet-2018-sleep-arousal-(nm000225)": 7.0,
    "ds005555": 2.5,
    "ds007181": 1.5,
    "ds003555": 1.0,
}
EMD_DATASET_IDS = frozenset({"emd-eeg-moments", "emd_eeg_moments"})


def event(name: str, **fields) -> None:
    print(json.dumps(dict(event=name, time=time.time(), **fields), ensure_ascii=False), flush=True)


def storage_options(cred_path: Path = CREDENTIAL_FILE) -> dict[str, str]:
    if not Path(cred_path).is_file():
        raise FileNotFoundError(
            f"COS credential file not found: {cred_path}. Set REVE_COS_CREDENTIAL_FILE."
        )
    lines = [v.strip() for v in Path(cred_path).read_text(encoding="utf-8").splitlines() if v.strip()]
    sid = lines[lines.index("SecretId") + 1]
    skey = lines[lines.index("SecretKey") + 1]
    return {
        "aws_access_key_id": sid,
        "aws_secret_access_key": skey,
        "endpoint": PROCESSED_ENDPOINT,
        "region": "ap-beijing",
        "virtual_hosted_style_request": "true",
    }


def rescale_page_to_fp16(
    x_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Anchor-centered float64 affine FP16 encoding with per-page relative dead-channel detection.

    Accepts `[C, T]` or `[N, C, T]` float32 array over valid samples.
    Returns:
      x16:       float16 `[..., C, T]` (|y| <= sqrt(T - 1) <= 44.71, zero overflow/subnormal)
      mean_f32:  float32 `[..., C]`    (physical page mean; 0.0 on dead channels or bad pages)
      std_f32:   float32 `[..., C]`    (physical page std; 1.0 on dead channels or bad pages)
      is_bad:    bool    `[...]`       (True if >= 50% channels are relatively dead)
      dead_mask: bool    `[..., C]`    (True on dead channels)
      mean64:    float64 `[..., C]`    (exact float64 mean for global moment accumulation)
      var64:     float64 `[..., C]`    (exact float64 variance for global moment accumulation)
    """
    x64 = np.asarray(x_f32, dtype=np.float64)
    anchor = x64[..., :1]
    delta = x64 - anchor
    mean_delta = delta.mean(axis=-1, keepdims=True)
    centered = delta - mean_delta
    mean64_kd = anchor + mean_delta
    var64_kd = np.square(centered).mean(axis=-1, keepdims=True)
    std64_kd = np.sqrt(var64_kd)

    mean64 = mean64_kd[..., 0]
    var64 = var64_kd[..., 0]
    std_flat = std64_kd[..., 0]

    # Per-page relative dead-channel threshold:
    # Protects double-scaled ds004577 (~2.2e-11) while catching flat saturated channels on HBN.
    pos_std = np.where(std_flat > 1e-15, std_flat, np.nan)
    with np.errstate(all="ignore"):
        med_live = np.nanmedian(pos_std, axis=-1, keepdims=True)
    med_live = np.where(np.isfinite(med_live), med_live, 0.0)
    rel_thresh = np.maximum(1e-15, 1e-4 * med_live)
    dead = std_flat < rel_thresh
    is_bad = (dead.mean(axis=-1) >= 0.5) | (med_live[..., 0] <= 1e-15)

    dead_or_bad = dead | is_bad[..., None]
    safe_std = np.where(dead_or_bad[..., None], 1.0, std64_kd)
    normed = np.where(dead_or_bad[..., None], 0.0, centered / safe_std)
    x16 = normed.astype(np.float16)
    if not np.isfinite(x16).all():
        raise ValueError("Nonfinite FP16 detected after anchor-centered rescaling")

    mean_f32 = np.where(dead_or_bad, 0.0, mean64).astype(np.float32)
    # Use exact 0.0 sentinel for dead channels / bad pages so downstream always masks them cleanly to 0.0.
    std_f32 = np.where(dead_or_bad, 0.0, std_flat).astype(np.float32)
    return x16, mean_f32, std_f32, is_bad, dead, mean64, var64


def compute_plan_b_multipliers(
    ds_intrinsic_tokens: dict[str, float],
    ds_ev_view_tokens: dict[str, float],
    ds_cont_view_tokens: dict[str, float],
    epoch_tokens: float = 3.60e9,
    r_clinical: float = 0.28,
    r_sleep: float = 0.12,
    alpha: float = 0.65,
    max_rep: float = 6.0,
    emd_cap: float = 1.0,
    event_ratio: float = 0.70,
    max_ev_rep: float = 12.0,
) -> tuple[dict[str, tuple[float, float]], dict]:
    """Compute Plan-B 3-tier + HBN-merged + water-filling multipliers with 70/30 event/continuous split.

    Returns:
      multipliers: `{dataset_name: (mult_cont, mult_ev)}` where `is_event=0` uses `mult_cont` and `is_event=1` uses `mult_ev`.
      meta: summary dict for run.json & logging.
    """
    active_ds = sorted(
        d for d, itok in ds_intrinsic_tokens.items()
        if itok > 0.0 and (ds_ev_view_tokens.get(d, 0.0) + ds_cont_view_tokens.get(d, 0.0)) > 0.0
    )
    if not active_ds:
        raise ValueError("Plan-B weighted sampling found zero active datasets with positive tokens")

    tier_a_present = [d for d in active_ds if d in TIER_A_CLINICAL_WEIGHTS]
    tier_b_present = [d for d in active_ds if d in TIER_B_SLEEP_WEIGHTS]
    tier_c_present = [d for d in active_ds if d not in TIER_A_CLINICAL_WEIGHTS and d not in TIER_B_SLEEP_WEIGHTS]

    # Allocate tier targets cleanly (if a tier is absent in a partial smoke test, redistribute proportionally).
    raw_tier_shares = {
        "clinical": float(r_clinical) if tier_a_present else 0.0,
        "sleep": float(r_sleep) if tier_b_present else 0.0,
        "public": max(0.0, 1.0 - float(r_clinical) - float(r_sleep)) if tier_c_present else 0.0,
    }
    share_sum = sum(raw_tier_shares.values())
    if share_sum <= 0.0:
        raise ValueError("Plan-B tier shares summed to zero")
    eff_r_clin = raw_tier_shares["clinical"] / share_sum
    eff_r_sleep = raw_tier_shares["sleep"] / share_sum
    eff_r_pub = raw_tier_shares["public"] / share_sum

    target_tokens: dict[str, float] = {}

    if tier_a_present:
        clin_budget = float(epoch_tokens) * eff_r_clin
        w_sum = sum(TIER_A_CLINICAL_WEIGHTS[d] for d in tier_a_present)
        for d in tier_a_present:
            target_tokens[d] = clin_budget * (TIER_A_CLINICAL_WEIGHTS[d] / w_sum)

    if tier_b_present:
        sleep_budget = float(epoch_tokens) * eff_r_sleep
        w_sum = sum(TIER_B_SLEEP_WEIGHTS[d] for d in tier_b_present)
        for d in tier_b_present:
            target_tokens[d] = sleep_budget * (TIER_B_SLEEP_WEIGHTS[d] / w_sum)

    hbn_keys = sorted(d for d in tier_c_present if d in HBN_DATASET_IDS)
    capped_families = 0
    if tier_c_present:
        pub_budget = float(epoch_tokens) * eff_r_pub
        families: dict[str, dict] = {}
        if hbn_keys:
            families["HBN_R1_R9"] = {
                "members": hbn_keys,
                "tok": sum(float(ds_intrinsic_tokens[k]) for k in hbn_keys),
                "cap": float(max_rep),
            }
        for d in tier_c_present:
            if d in HBN_DATASET_IDS:
                continue
            families[d] = {
                "members": [d],
                "tok": float(ds_intrinsic_tokens[d]),
                "cap": float(emd_cap) if d in EMD_DATASET_IDS else float(max_rep),
            }

        fnames = list(families.keys())
        ftoks = np.asarray([families[f]["tok"] for f in fnames], dtype=np.float64)
        fcaps = np.asarray([families[f]["cap"] for f in fnames], dtype=np.float64)
        weights = np.power(ftoks, float(alpha))

        alloc = np.zeros_like(ftoks)
        rem = pub_budget
        active = np.ones(len(ftoks), dtype=bool)
        for _ in range(128):
            if not active.any() or rem <= 1e-6:
                break
            share = weights[active] / weights[active].sum() * rem
            cap_rem = fcaps[active] * ftoks[active] - alloc[active]
            over = share > cap_rem
            if not over.any():
                alloc[active] += share
                rem = 0.0
                break
            act_idx = np.flatnonzero(active)
            alloc[act_idx[over]] += cap_rem[over]
            rem -= float(cap_rem[over].sum())
            active[act_idx[over]] = False
        if rem > max(1.0, 1e-4 * pub_budget):
            raise RuntimeError(
                f"Plan-B Tier C water-filling infeasible: {rem:.3e} unallocated tokens exceed caps "
                f"(pub_budget={pub_budget:.3e}, max_cap_sum={float((fcaps * ftoks).sum()):.3e})"
            )

        for f, a in zip(fnames, alloc.tolist()):
            fam_mult = a / families[f]["tok"]
            if fam_mult >= families[f]["cap"] - 1e-4:
                capped_families += 1
            for m in families[f]["members"]:
                target_tokens[m] = float(ds_intrinsic_tokens[m]) * fam_mult

    # Convert per-dataset target token budgets into (mult_cont, mult_ev) respecting 70/30 event/continuous mix
    # with sparse-event repetition cap (prevents extreme oversampling on datasets with very few sparse events).
    multipliers: dict[str, tuple[float, float]] = {}
    sparse_ev_capped = 0
    ev_tok_total = 0.0
    cont_tok_total = 0.0
    for d in active_ds:
        t_d = target_tokens[d]
        ev_tok = float(ds_ev_view_tokens.get(d, 0.0))
        cont_tok = float(ds_cont_view_tokens.get(d, 0.0))
        if ev_tok > 0.0 and cont_tok > 0.0:
            desired_ev = float(event_ratio) * t_d
            max_ev_allowed = float(max_ev_rep) * ev_tok
            if desired_ev > max_ev_allowed:
                ev_alloc = max_ev_allowed
                sparse_ev_capped += 1
            else:
                ev_alloc = desired_ev
            cont_alloc = max(0.0, t_d - ev_alloc)
            m_ev = ev_alloc / ev_tok
            m_cont = cont_alloc / cont_tok
            ev_tok_total += ev_alloc
            cont_tok_total += cont_alloc
        elif ev_tok > 0.0:
            m_ev = t_d / ev_tok
            m_cont = 0.0
            ev_tok_total += t_d
        else:
            m_ev = 0.0
            m_cont = t_d / cont_tok
            cont_tok_total += t_d
        multipliers[d] = (float(m_cont), float(m_ev))

    # Zero multipliers for any inactive/dropped dataset
    for d in ds_intrinsic_tokens:
        if d not in multipliers:
            multipliers[d] = (0.0, 0.0)

    clin_share = sum(target_tokens.get(d, 0.0) for d in tier_a_present) / float(epoch_tokens)
    sleep_share = sum(target_tokens.get(d, 0.0) for d in tier_b_present) / float(epoch_tokens)
    pub_share = sum(target_tokens.get(d, 0.0) for d in tier_c_present) / float(epoch_tokens)
    hbn_share = sum(target_tokens.get(d, 0.0) for d in hbn_keys) / float(epoch_tokens)
    pub_intrinsic_mults = [target_tokens[d] / ds_intrinsic_tokens[d] for d in tier_c_present]

    meta = {
        "policy": "plan_b_3tier_family_capped_powerlaw_70_30_varlen",
        "epoch_tokens": float(epoch_tokens),
        "r_clinical_target": float(r_clinical),
        "r_sleep_target": float(r_sleep),
        "alpha": float(alpha),
        "max_rep": float(max_rep),
        "emd_cap": float(emd_cap),
        "event_ratio": float(event_ratio),
        "max_ev_rep": float(max_ev_rep),
        "active_datasets": len(active_ds),
        "clinical_token_share": round(clin_share, 6),
        "sleep_token_share": round(sleep_share, 6),
        "public_token_share": round(pub_share, 6),
        "hbn_total_token_share": round(hbn_share, 6),
        "global_event_token_share": round(ev_tok_total / max(1.0, ev_tok_total + cont_tok_total), 6),
        "global_cont_token_share": round(cont_tok_total / max(1.0, ev_tok_total + cont_tok_total), 6),
        "public_min_rep": round(min(pub_intrinsic_mults), 6) if pub_intrinsic_mults else None,
        "public_median_rep": round(float(np.median(pub_intrinsic_mults)), 6) if pub_intrinsic_mults else None,
        "public_max_rep": round(max(pub_intrinsic_mults), 6) if pub_intrinsic_mults else None,
        "capped_public_families": int(capped_families),
        "sparse_event_capped_datasets": int(sparse_ev_capped),
    }
    return multipliers, meta


def reconstruct_span_f32(
    pool_x: np.ndarray,
    pool_mean: np.ndarray,
    pool_std: np.ndarray,
    pool_start: int,
    s0: int,
    length: int,
    out: np.ndarray,
    r_mean: np.ndarray | None = None,
    r_std: np.ndarray | None = None,
) -> None:
    """Reconstruct float32 waveform `[C, length]` across 1+ contiguous affine-FP16 pages.

    When `(r_mean, r_std)` are provided, performs cancellation-free recording normalization
    `(x16 * p_std + (p_mean - r_mean)) / r_std` directly and zeroes dead channels (`p_std == 0.0`).
    """
    k0 = s0 // PAGE_SAMPLES
    k1 = (s0 + length - 1) // PAGE_SAMPLES
    dst = 0
    if r_mean is not None and r_std is not None:
        inv_rs = 1.0 / r_std
        for k in range(k0, k1 + 1):
            p = pool_start + k
            p_s = (s0 - k * PAGE_SAMPLES) if k == k0 else 0
            p_e = min(PAGE_SAMPLES, s0 + length - k * PAGE_SAMPLES)
            n_copy = p_e - p_s
            blk = out[:, dst : dst + n_copy]
            ps = pool_std[p]
            live = ps > 0.0
            scale = np.where(live, ps * inv_rs, 0.0).astype(np.float32)
            shift = np.where(live, (pool_mean[p] - r_mean) * inv_rs, 0.0).astype(np.float32)
            np.multiply(pool_x[p, :, p_s:p_e].astype(np.float32), scale[:, None], out=blk)
            blk += shift[:, None]
            dst += n_copy
    else:
        for k in range(k0, k1 + 1):
            p = pool_start + k
            p_s = (s0 - k * PAGE_SAMPLES) if k == k0 else 0
            p_e = min(PAGE_SAMPLES, s0 + length - k * PAGE_SAMPLES)
            n_copy = p_e - p_s
            blk = out[:, dst : dst + n_copy]
            ps = pool_std[p]
            live = ps > 0.0
            np.multiply(pool_x[p, :, p_s:p_e].astype(np.float32), ps[:, None], out=blk)
            blk += np.where(live, pool_mean[p], 0.0).astype(np.float32)[:, None]
            dst += n_copy


class MultiNodeVarlenRamCorpus:
    """16-GPU segment-intact variable-length RAM corpus with Plan-B sampling, cross-page stitching & ctx_eeg."""

    def __init__(
        self,
        index: Path | str,
        rank: int,
        world: int,
        device: torch.device | str,
        io_workers: int = 6,
        max_batch: int = 4096,
        prefetch_workers: int = 4,
        prefetch_depth: int = 6,
        mid_tok_budget_scale: float = 0.85,
        high_tok_budget_scale: float = 0.60,
        max_short_bc: int = 32768,
        weighted: bool = False,
        epoch_tokens: float = 3.60e9,
        r_clinical: float = 0.28,
        r_sleep: float = 0.12,
        alpha: float = 0.65,
        max_rep: float = 6.0,
        emd_cap: float = 1.0,
        event_ratio: float = 0.70,
        max_ev_rep: float = 12.0,
        jitter_samples: int = 20,
        allocate_buffers: bool = True,
        credential_file: Path = CREDENTIAL_FILE,
    ) -> None:
        self.index = Path(index)
        self.rank = int(rank)
        self.world = int(world)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.io_workers = int(io_workers)
        self.max_batch = int(max_batch)
        self.prefetch_workers = int(prefetch_workers)
        self.prefetch_depth = int(prefetch_depth)
        self.mid_tok_budget_scale = float(mid_tok_budget_scale)
        self.high_tok_budget_scale = float(high_tok_budget_scale)
        self.max_short_bc = int(max_short_bc)
        self.weighted = bool(weighted)
        self.epoch_tokens = float(epoch_tokens)
        self.r_clinical = float(r_clinical)
        self.r_sleep = float(r_sleep)
        self.alpha = float(alpha)
        self.max_rep = float(max_rep)
        self.emd_cap = float(emd_cap)
        self.event_ratio = float(event_ratio)
        self.max_ev_rep = float(max_ev_rep)
        self.jitter_samples = int(jitter_samples)
        self.allocate_buffers = bool(allocate_buffers)
        self.credential_file = Path(credential_file)

        self.catalog = json.loads((self.index / "catalog.json").read_text(encoding="utf-8"))
        if self.catalog.get("schema") != "pretrain_v2_varlen_v1":
            raise ValueError(f"Unsupported index schema: {self.catalog.get('schema')!r}")

        self.sources: list[dict] = []
        self.layouts: list[np.ndarray] = []
        self.layout_channels: list[np.ndarray] = []
        self.layout_raw_c: list[int] = []
        self.layout_is_identity: list[bool] = []
        self.layout_near: list[np.ndarray] = []
        self.layout_dropout_near: list[np.ndarray] = []

        # Canonical sorted dataset vocabulary identical across all ranks.
        all_ds_names = sorted({str(d) for s in self.catalog["sources"] for d in s["datasets"]})
        self.dataset_names: list[str] = all_ds_names
        self.dataset_to_id: dict[str, int] = {d: i for i, d in enumerate(all_ds_names)}
        self.num_datasets: int = len(all_ds_names)

        # Load per-source metadata & assign segments deterministically across `world` ranks.
        record_lookup: dict[tuple[str, str], int] = {}
        rec_slots_list: list[int] = []
        source_payloads: list[dict] = []

        for si, spec in enumerate(self.catalog["sources"]):
            source = json.loads((self.index / f"{spec['id']}.json").read_text(encoding="utf-8"))
            self.sources.append(source)
            ds_name = str(source["dataset"])
            ds_id = self.dataset_to_id[ds_name]

            layout_offset = len(self.layouts)
            local_ch_counts = []
            local_raw_counts = []
            for lay in source["layouts"]:
                pos = np.asarray(lay["positions"], dtype=np.float32)
                ch_arr = np.asarray(lay["channels"], dtype=np.int64)
                raw_c = int(lay["raw_channel_count"])
                is_id = (len(ch_arr) == raw_c) and np.array_equal(ch_arr, np.arange(raw_c, dtype=np.int64))
                self.layouts.append(pos)
                self.layout_channels.append(ch_arr)
                self.layout_raw_c.append(raw_c)
                self.layout_is_identity.append(bool(is_id))
                d2 = np.square(pos[:, None, :] - pos[None, :, :]).sum(-1)
                self.layout_near.append(d2 <= 0.03**2)
                self.layout_dropout_near.append(d2 <= 0.04**2)
                local_ch_counts.append(len(ch_arr))
                local_raw_counts.append(raw_c)

            rec_ids_local = []
            for r in source["records"]:
                rkey = (str(r["dataset"]), str(r["path"]))
                if rkey not in record_lookup:
                    record_lookup[rkey] = len(record_lookup)
                    rec_slots_list.append(0)
                rec_ids_local.append(record_lookup[rkey])
            rec_ids_arr = np.asarray(rec_ids_local, dtype=np.int64)

            pages = np.load(self.index / source["pages_file"])
            segs = np.load(self.index / source["segs_file"])
            views = np.load(self.index / source["views_file"])
            if len(segs) == 0 or len(views) == 0:
                continue

            # Track max raw channel count per global record_id for compact recording-moment table.
            seg_raw_c = np.asarray(local_raw_counts, dtype=np.int64)[segs[:, 4]]
            seg_g_rec = rec_ids_arr[segs[:, 3]]
            for gr, rc in zip(seg_g_rec.tolist(), seg_raw_c.tolist()):
                if rc > rec_slots_list[gr]:
                    rec_slots_list[gr] = rc

            source_payloads.append({
                "si": si,
                "ds_id": ds_id,
                "ds_name": ds_name,
                "n_frags": len(source["fragment_ids"]),
                "layout_offset": layout_offset,
                "local_ch_counts": np.asarray(local_ch_counts, dtype=np.int64),
                "rec_ids_arr": rec_ids_arr,
                "pages": pages,
                "segs": segs,
                "views": views,
                "fp16_bytes": int(spec["fp16_signal_bytes"]),
            })

        self.nrecords = len(record_lookup)
        self.rec_slots = np.asarray(rec_slots_list, dtype=np.int64)
        self.rec_ch_offset = np.concatenate([[0], np.cumsum(self.rec_slots, dtype=np.int64)])
        self.total_rec_slots = int(self.rec_ch_offset[-1])
        self.rec_means: np.ndarray | None = None
        self.rec_stds: np.ndarray | None = None

        # Partition segments deterministically across `world` ranks (largest sources first for tight RAM balance).
        source_payloads.sort(key=lambda sp: (-sp["fp16_bytes"], sp["si"]))

        global_rank_bytes = np.zeros(self.world, dtype=np.float64)
        global_rank_bkt_counts: dict[tuple[int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(self.world, dtype=np.float64)
        )

        # Global pre-QC counts across all ranks & bucket example tracking for zero-owned fallback.
        pre_qc_bkt_dsev: dict[tuple[int, int], dict[tuple[int, int], np.ndarray]] = defaultdict(dict)
        pre_qc_ds_intrinsic: dict[int, float] = defaultdict(float)
        # First example segment per bucket `(c, h)` -> (si, local_seg_id, view_start, h_idx, is_ev, payload_idx)
        bkt_example_info: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}
        payload_by_si: dict[int, dict] = {sp["si"]: sp for sp in source_payloads}

        # Segments owned by `self.rank`: list of (si, local_seg_id, owned_bool, views_subset_or_None)
        rank_owned_segs: list[tuple[int, int]] = []
        owned_seg_set: set[tuple[int, int]] = set()

        for sp in source_payloads:
            si = sp["si"]
            ds_id = sp["ds_id"]
            segs = sp["segs"]
            pages = sp["pages"]
            views = sp["views"]
            ch_by_lid = sp["local_ch_counts"]
            n_segs = len(segs)

            seg_c = ch_by_lid[segs[:, 4]]
            seg_bytes = (segs[:, 1] * seg_c * (PAGE_SAMPLES * 2 + 8)).astype(np.float64)
            seg_first_frag = segs[:, 5]

            # Build per-segment view slices (views are ordered by seg_id in materialize_split_source, verify via sort).
            v_seg = views[:, 0]
            if len(v_seg) > 1 and not bool(np.all(v_seg[:-1] <= v_seg[1:])):
                v_ord = np.argsort(v_seg, kind="stable")
                views = views[v_ord]
                sp["views"] = views
                v_seg = views[:, 0]
            seg_v_starts = np.searchsorted(v_seg, np.arange(n_segs), side="left")
            seg_v_ends = np.searchsorted(v_seg, np.arange(n_segs), side="right")

            # Accumulate global pre-QC intrinsic tokens for this dataset.
            page_c = ch_by_lid[pages[:, 4]]
            page_h = np.maximum(1, (pages[:, 5] - wr.PATCH_SIZE) // wr.PATCH_STEP + 1)
            pre_qc_ds_intrinsic[ds_id] += float((page_c.astype(np.float64) * page_h.astype(np.float64)).sum())

            # Form contiguous segment chunks for every source with > 4*world segments (preserving fragment
            # locality on large tables while avoiding 36k-unit Python loops on pre-epoched datasets like m3cv).
            units: list[tuple[int, int]] = []
            if n_segs > self.world * 4:
                n_chunks = min(n_segs, max(self.world * 4, min(sp["n_frags"], 128)))
                cum_b = np.cumsum(seg_bytes)
                tot_b = float(cum_b[-1])
                cuts = [0]
                for ci in range(1, n_chunks):
                    target_b = tot_b * (ci / n_chunks)
                    idx = int(np.searchsorted(cum_b, target_b))
                    idx = max(cuts[-1] + 1, min(n_segs - 1, idx))
                    if sp["n_frags"] >= 32:
                        for probe in range(idx, min(n_segs, idx + 8)):
                            if seg_first_frag[probe] != seg_first_frag[probe - 1]:
                                idx = probe
                                break
                    if idx > cuts[-1] and idx < n_segs:
                        cuts.append(idx)
                cuts.append(n_segs)
                for a, b in zip(cuts[:-1], cuts[1:]):
                    if b > a:
                        units.append((a, b))
            else:
                units = [(s_i, s_i + 1) for s_i in range(n_segs)]

            # Compute per-unit byte size and (c, h) view histograms for balanced vector-LPT assignment.
            unit_meta = []
            for u_idx, (a, b) in enumerate(units):
                u_bytes = float(seg_bytes[a:b].sum())
                va, vb = int(seg_v_starts[a]), int(seg_v_ends[b - 1])
                sub_v = views[va:vb]
                bkt_hist: dict[tuple[int, int], int] = {}
                if len(sub_v) > 0:
                    vc = seg_c[sub_v[:, 0]]
                    vh_idx = sub_v[:, 2]
                    ch_keys = vc * 16 + vh_idx
                    u_k, u_cnt = np.unique(ch_keys, return_counts=True)
                    for kv, cntv in zip(u_k.tolist(), u_cnt.tolist()):
                        c_v = kv // 16
                        h_v = wr.H_BUCKETS[kv % 16]
                        bkt_hist[(c_v, h_v)] = int(cntv)
                unit_meta.append((u_bytes, u_idx, a, b, bkt_hist))

            unit_meta.sort(key=lambda item: (-item[0], item[1]))
            seg_owner = np.empty(n_segs, dtype=np.int64)

            for u_bytes, _ui, a, b, bkt_hist in unit_meta:
                if self.world == 1:
                    best_r = 0
                else:
                    cur_max_b = float(global_rank_bytes.max())
                    pad_cost = np.zeros(self.world, dtype=np.float64)
                    for bkey, cntv in bkt_hist.items():
                        arr = global_rank_bkt_counts[bkey]
                        cur_m = float(arr.max())
                        new_m = np.maximum(cur_m, arr + float(cntv))
                        pad_cost += (new_m - cur_m) * float(bkey[0] * bkey[1])
                    # Primary: avoid growing max rank RAM unnecessarily (quantized to 64 MiB buckets so tiny units
                    # optimize bucket padding); secondary: minimize bucket padding; tertiary: lowest rank RAM.
                    ram_growth = np.maximum(0.0, (global_rank_bytes + u_bytes) - cur_max_b)
                    ram_bucket = np.floor(ram_growth / (64.0 * (2**20)))
                    best_r = min(
                        range(self.world),
                        key=lambda r: (float(ram_bucket[r]), float(pad_cost[r]), float(global_rank_bytes[r]), r),
                    )
                seg_owner[a:b] = best_r
                global_rank_bytes[best_r] += u_bytes
                for bkey, cntv in bkt_hist.items():
                    global_rank_bkt_counts[bkey][best_r] += float(cntv)

            # Record global pre-QC counts by (c, h) -> (ds_id, is_ev) -> rank_counts & bucket fallback examples.
            v_owners = seg_owner[views[:, 0]]
            v_c = seg_c[views[:, 0]]
            v_hi = views[:, 2]
            v_ev = views[:, 3]
            # Vectorized unique grouping over (c, h_idx, is_ev, owner)
            # Encode: (((c * 16 + h_idx) * 2 + is_ev) * world + owner)
            comb = (((v_c * 16 + v_hi) * 2 + v_ev) * self.world + v_owners)
            u_comb, u_first, u_cnt = np.unique(comb, return_index=True, return_counts=True)
            for code, first_pos, cnt in zip(u_comb.tolist(), u_first.tolist(), u_cnt.tolist()):
                r_val = code % self.world
                tmp = code // self.world
                ev_val = tmp % 2
                tmp //= 2
                hi_val = tmp % 16
                c_val = tmp // 16
                bkey = (int(c_val), int(wr.H_BUCKETS[hi_val]))
                dmap = pre_qc_bkt_dsev[bkey]
                vec = dmap.get((ds_id, ev_val))
                if vec is None:
                    vec = np.zeros(self.world, dtype=np.int64)
                    dmap[(ds_id, ev_val)] = vec
                vec[r_val] += int(cnt)
                if bkey not in bkt_example_info:
                    v_row = views[first_pos]
                    bkt_example_info[bkey] = (si, int(v_row[0]), int(v_row[1]), int(v_row[2]), int(v_row[3]))

            # Collect segments assigned to `self.rank`
            my_segs = np.flatnonzero(seg_owner == self.rank)
            for l_seg_id in my_segs.tolist():
                rank_owned_segs.append((si, l_seg_id))
                owned_seg_set.add((si, l_seg_id))

        # Record fallback global layout_id per bucket (zero borrowed segments, zero wasted RAM/S3!).
        self._fallback_lid_by_bucket: dict[tuple[int, int], int] = {}
        for bkey, (ex_si, ex_seg_id, _vs, _hi, _ev) in bkt_example_info.items():
            sp_ex = payload_by_si[ex_si]
            l_lid = int(sp_ex["segs"][ex_seg_id, 4])
            self._fallback_lid_by_bucket[bkey] = sp_ex["layout_offset"] + l_lid

        # Materialize local owned segment table, contiguous per-C page pools, and per-bucket local views on `self.rank`.
        n_loc_segs = len(rank_owned_segs)
        self.seg_pool_start = np.empty(n_loc_segs, dtype=np.int64)
        self.seg_num_pages = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_total_samples = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_rec_id = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_layout_id = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_ds_id = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_c = np.empty(n_loc_segs, dtype=np.int32)
        self.seg_owned = np.ones(n_loc_segs, dtype=bool)

        # Track per-page load descriptors for preload() (populated only when allocate_buffers=True):
        # list of (si, frag_ord, in_frag_row, global_row_id, c_usable, pool_idx, g_lid, g_rec_id, valid_samples, is_owned, ds_id)
        self._page_load_specs: list[tuple[int, int, int, int, int, int, int, int, int, bool, int]] = []
        c_page_cursors: dict[int, int] = defaultdict(int)
        owned_loc_by_si: dict[int, list[tuple[int, int]]] = defaultdict(list)

        # Per-bucket local owned views: `[loc_seg_id, start_in_seg, is_event, ds_id]` (int64)
        local_bkt_views_lists: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)

        for loc_seg_id, (si, l_seg_id) in enumerate(rank_owned_segs):
            sp = payload_by_si[si]
            seg_row = sp["segs"][l_seg_id]
            p_start = int(seg_row[0])
            n_p = int(seg_row[1])
            tot_s = int(seg_row[2])
            l_rid = int(seg_row[3])
            l_lid = int(seg_row[4])

            g_rid = int(sp["rec_ids_arr"][l_rid])
            g_lid = sp["layout_offset"] + l_lid
            c_val = int(sp["local_ch_counts"][l_lid])
            ds_id = int(sp["ds_id"])

            pool_start = c_page_cursors[c_val]
            c_page_cursors[c_val] = pool_start + n_p

            self.seg_pool_start[loc_seg_id] = pool_start
            self.seg_num_pages[loc_seg_id] = n_p
            self.seg_total_samples[loc_seg_id] = tot_s
            self.seg_rec_id[loc_seg_id] = g_rid
            self.seg_layout_id[loc_seg_id] = g_lid
            self.seg_ds_id[loc_seg_id] = ds_id
            self.seg_c[loc_seg_id] = c_val

            if self.allocate_buffers:
                sub_pages = sp["pages"][p_start : p_start + n_p]
                f_ords = sub_pages[:, 1].tolist()
                in_fs = sub_pages[:, 2].tolist()
                g_rows = sub_pages[:, 0].tolist()
                vs_l = sub_pages[:, 5].tolist()
                self._page_load_specs.extend(
                    (si, f_ords[k], in_fs[k], g_rows[k], c_val, pool_start + k, g_lid, g_rid, vs_l[k], True, ds_id)
                    for k in range(n_p)
                )

            owned_loc_by_si[si].append((l_seg_id, loc_seg_id))

        # Vectorized per-source view extraction (O(S) instead of O(N_segs) searchsorted calls!).
        for si, pairs in owned_loc_by_si.items():
            sp = payload_by_si[si]
            segs = sp["segs"]
            views = sp["views"]
            ds_id = int(sp["ds_id"])
            lseg_to_loc = np.full(len(segs), -1, dtype=np.int64)
            l_ids, loc_ids = zip(*pairs)
            lseg_to_loc[np.asarray(l_ids, dtype=np.int64)] = np.asarray(loc_ids, dtype=np.int64)

            v_loc = lseg_to_loc[views[:, 0]]
            keep = v_loc >= 0
            if not keep.any():
                continue
            mv = views[keep]
            mloc = v_loc[keep]
            mc = self.seg_c[mloc]
            mhi = mv[:, 2]
            ch_code = mc.astype(np.int64) * 16 + mhi.astype(np.int64)
            order = np.argsort(ch_code, kind="stable")
            s_code = ch_code[order]
            u_codes, starts, cnts = np.unique(s_code, return_index=True, return_counts=True)

            packed_all = np.empty((len(mv), 4), dtype=np.int64)
            packed_all[:, 0] = mloc[order]
            packed_all[:, 1] = mv[order, 1]
            packed_all[:, 2] = mv[order, 3]
            packed_all[:, 3] = ds_id
            for code_v, st, ln in zip(u_codes.tolist(), starts.tolist(), cnts.tolist()):
                bkey = (code_v // 16, int(wr.H_BUCKETS[code_v % 16]))
                local_bkt_views_lists[bkey].append(packed_all[st : st + ln])

        # Allocate contiguous per-C pageable RAM pools!
        self.c_pools: dict[int, dict] = {}
        self.total_bytes = 0
        for c_val, n_pages_c in sorted(c_page_cursors.items()):
            # Always allocate exact page budget; x is fp16, mean/std are fp32 (0.2% overhead), bad is bool.
            pool_bytes = n_pages_c * (c_val * PAGE_SAMPLES * 2 + c_val * 8 + 3)
            self.total_bytes += pool_bytes
            if self.allocate_buffers:
                x_buf = np.zeros((n_pages_c, c_val, PAGE_SAMPLES), dtype=np.float16)
                m_buf = np.zeros((n_pages_c, c_val), dtype=np.float32)
                s_buf = np.zeros((n_pages_c, c_val), dtype=np.float32)
                bad_buf = np.zeros(n_pages_c, dtype=bool)
                vl_buf = np.full(n_pages_c, PAGE_SAMPLES, dtype=np.int16)
            else:
                x_buf = m_buf = s_buf = bad_buf = vl_buf = None
            self.c_pools[c_val] = {
                "n_pages": n_pages_c,
                "x": x_buf,
                "mean": m_buf,
                "std": s_buf,
                "bad": bad_buf,
                "valid_len": vl_buf,
            }

        # Build raw pre-QC local owned views per bucket (empty buckets synthesize finite dummies locally).
        self._raw_local_owned_views: dict[tuple[int, int], np.ndarray] = {}
        for bkey in sorted(pre_qc_bkt_dsev.keys()):
            parts = local_bkt_views_lists.get(bkey)
            if parts:
                self._raw_local_owned_views[bkey] = np.concatenate(parts, axis=0)
            else:
                self._raw_local_owned_views[bkey] = np.empty((0, 4), dtype=np.int64)

        # Free temporary raw index arrays from RAM right away.
        del source_payloads, payload_by_si, local_bkt_views_lists
        gc.collect()

        # Initialize pre-QC bucket tables & Plan-B multipliers immediately (updated after preload() post-QC!).
        self.buckets: dict[tuple[int, int], dict] = {}
        self.bucket_keys: list[tuple[int, int]] = []
        self.global_bucket_dsev_rank_counts: dict[tuple[int, int], dict[tuple[int, int], np.ndarray]] = {}
        self.multipliers: dict[str, tuple[float, float]] | None = None
        self.mult_cont_arr: np.ndarray | None = None
        self.mult_ev_arr: np.ndarray | None = None
        self.sampling_meta: dict | None = None
        self.post_qc_dropped_pages = 0
        self.post_qc_dropped_views = 0

        pre_qc_intrinsic_by_name = {d: 0.0 for d in self.dataset_names}
        for d_i, tok in pre_qc_ds_intrinsic.items():
            pre_qc_intrinsic_by_name[self.dataset_names[d_i]] = tok
        self._apply_global_counts(
            pre_qc_bkt_dsev,
            pre_qc_intrinsic_by_name,
            self._raw_local_owned_views,
        )

        event(
            "ram_varlen_plan",
            rank=self.rank,
            world=self.world,
            role=self.catalog.get("split_role", "unknown"),
            local_pages=len(self._page_load_specs),
            local_owned_segs=len(rank_owned_segs),
            local_borrowed_segs=0,
            owned_views=sum(len(v) for v in self._raw_local_owned_views.values()),
            gib=round(self.total_bytes / (2**30), 3),
            buckets=len(self.bucket_keys),
            datasets=self.num_datasets,
            recordings=self.nrecords,
            weighted=self.weighted,
        )
        if self.total_bytes > MAX_RANK_RAM_BYTES:
            raise MemoryError(
                f"Rank {self.rank} RAM shard ({self.total_bytes / 2**30:.2f} GiB) exceeds 155 GiB hard cap"
            )

    def _apply_global_counts(
        self,
        global_bkt_dsev: dict[tuple[int, int], dict[tuple[int, int], np.ndarray]],
        ds_intrinsic_by_name: dict[str, float],
        local_owned_views: dict[tuple[int, int], np.ndarray],
    ) -> None:
        """Populate active buckets, per-(ds_id, is_ev) local indices, and Plan-B multipliers deterministically."""
        self.buckets = {}
        self.global_bucket_dsev_rank_counts = {}
        self.bucket_keys = []

        ds_ev_tok: dict[str, float] = defaultdict(float)
        ds_cont_tok: dict[str, float] = defaultdict(float)

        for bkey in sorted(global_bkt_dsev.keys()):
            dmap = global_bkt_dsev[bkey]
            c, h = bkey
            rank_totals = np.zeros(self.world, dtype=np.int64)
            clean_dmap: dict[tuple[int, int], np.ndarray] = {}
            for (d_i, ev_val), vec in sorted(dmap.items()):
                tot = int(vec.sum())
                if tot <= 0:
                    continue
                clean_dmap[(d_i, ev_val)] = vec
                rank_totals += vec
                dname = self.dataset_names[d_i]
                tok = float(tot) * float(c * h)
                if ev_val == 1:
                    ds_ev_tok[dname] += tok
                else:
                    ds_cont_tok[dname] += tok

            max_n = int(rank_totals.max())
            if max_n <= 0:
                continue

            self.bucket_keys.append(bkey)
            self.global_bucket_dsev_rank_counts[bkey] = clean_dmap

            owned_arr = local_owned_views.get(bkey)
            if owned_arr is None or len(owned_arr) == 0:
                views_arr = np.zeros((1, 4), dtype=np.int64)
                owns = False
                local_by_dsev: dict[tuple[int, int], np.ndarray] = {}
            else:
                views_arr = owned_arr
                owns = True
                # Vectorized index by (ds_id * 2 + is_event)
                keys_1d = owned_arr[:, 3] * 2 + owned_arr[:, 2]
                order = np.argsort(keys_1d, kind="stable")
                s_keys = keys_1d[order]
                u_k, starts, cnts = np.unique(s_keys, return_index=True, return_counts=True)
                local_by_dsev = {}
                for kv, st, ln in zip(u_k.tolist(), starts.tolist(), cnts.tolist()):
                    local_by_dsev[(kv // 2, kv % 2)] = order[st : st + ln]

            self.buckets[bkey] = {
                "views": views_arr,
                "fallback_lid": self._fallback_lid_by_bucket[bkey],
                "size": max_n,
                "owns": owns,
                "local_by_dsev": local_by_dsev,
            }

        if self.weighted:
            self.multipliers, self.sampling_meta = compute_plan_b_multipliers(
                ds_intrinsic_tokens=ds_intrinsic_by_name,
                ds_ev_view_tokens=dict(ds_ev_tok),
                ds_cont_view_tokens=dict(ds_cont_tok),
                epoch_tokens=self.epoch_tokens,
                r_clinical=self.r_clinical,
                r_sleep=self.r_sleep,
                alpha=self.alpha,
                max_rep=self.max_rep,
                emd_cap=self.emd_cap,
                event_ratio=self.event_ratio,
                max_ev_rep=self.max_ev_rep,
            )
            self.mult_cont_arr = np.asarray(
                [self.multipliers.get(d, (0.0, 0.0))[0] for d in self.dataset_names], dtype=np.float64
            )
            self.mult_ev_arr = np.asarray(
                [self.multipliers.get(d, (0.0, 0.0))[1] for d in self.dataset_names], dtype=np.float64
            )
        else:
            self.multipliers = None
            self.mult_cont_arr = None
            self.mult_ev_arr = None
            self.sampling_meta = None

    def batch_size_for_bucket(self, c: int, h: int, token_budget: int) -> int:
        n_tok = int(c) * int(h)
        if n_tok <= 1000:
            scale = 1.0
        elif n_tok <= 2000:
            scale = self.mid_tok_budget_scale
        else:
            scale = self.high_tok_budget_scale
        eff_budget = int(token_budget * scale)
        if h <= 3:
            # Cap B * C for short windows so 10s parent ctx_eeg [B, C, 2000] fp16 stays <= 256 MiB/batch.
            eff_budget = min(eff_budget, self.max_short_bc * int(h))
        return max(1, min(self.max_batch, eff_budget // max(1, n_tok)))

    def _retry_s3(self, fn, desc: str, max_attempts: int = 5):
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt == max_attempts:
                    raise RuntimeError(f"COS S3 read failed after {max_attempts} attempts ({desc}): {exc}") from exc
                backoff = min(20.0, (1.5**attempt) + random.uniform(0.1, 0.8))
                time.sleep(backoff)

    def preload(self) -> None:
        """Stream all rank-assigned pretrain_V2 pages into pageable FP16 RAM, compute exact stats & post-QC sync."""
        if not self.allocate_buffers:
            raise RuntimeError("Cannot call preload() when allocate_buffers=False")
        started = time.monotonic()
        options = storage_options(self.credential_file)
        # Per-recording Chan centered moments in float64: [n_samples, mean, M2] (zero DC cancellation!).
        moments = np.zeros((self.total_rec_slots, 3), dtype=np.float64)
        # Temporary float64 per-page (mean, std) kept during preload and pre-baked into float32 (shift, scale).
        pool_mean64 = {c: np.zeros((p["n_pages"], c), dtype=np.float64) for c, p in self.c_pools.items()}
        pool_std64 = {c: np.zeros((p["n_pages"], c), dtype=np.float64) for c, p in self.c_pools.items()}

        # Group all page load specs by (si -> frag_ord -> in_frag_row -> list[Action]).
        # Action: (c_usable, pool_idx, g_lid, g_rec_id, valid_samples, is_owned)
        by_src_frag: dict[int, dict[int, dict[int, list[tuple[int, int, int, int, int, bool]]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(list))
        )
        # Also track sparse single-row takes on giant fragments (e.g., 1 borrowed fallback row in a 5000-row frag).
        take_by_src: dict[int, list[tuple[int, tuple[int, int, int, int, int, bool]]]] = defaultdict(list)

        for si, f_ord, in_f, g_row, c_val, pool_idx, g_lid, g_rid, vs, is_owned, _ds_id in self._page_load_specs:
            by_src_frag[si][f_ord][in_f].append((c_val, pool_idx, g_lid, g_rid, vs, is_owned))

        # Separate rare ultra-sparse fragments (frag_rows >= 500 and <= 4 hits) into take jobs; rest stream sequentially.
        frag_jobs: list[tuple[str, int, list[int]]] = []
        stream_targets: dict[int, dict[int, dict[int, list[tuple[int, int, int, int, int, bool]]]]] = defaultdict(dict)

        for si, f_map in sorted(by_src_frag.items()):
            frag_counts = self.sources[si]["fragment_row_counts"]
            # Map (f_ord, in_f) -> global_row_id lazily if needed
            frag_starts = None
            stream_fords = []
            for f_ord in sorted(f_map.keys()):
                row_dict = f_map[f_ord]
                f_rows = int(frag_counts[f_ord])
                if f_rows >= 500 and len(row_dict) <= 4:
                    if frag_starts is None:
                        frag_starts = np.concatenate([[0], np.cumsum(frag_counts[:-1], dtype=np.int64)])
                    base_g = int(frag_starts[f_ord])
                    for in_f, acts in row_dict.items():
                        for act in acts:
                            take_by_src[si].append((base_g + in_f, act))
                else:
                    stream_targets[si][f_ord] = row_dict
                    stream_fords.append(f_ord)

            # Pack stream fragments into chunks of <= 64 fragments (or ~4096 rows) for high parallel throughput.
            cur_fords: list[int] = []
            cur_rows = 0
            for fo in stream_fords:
                cur_fords.append(fo)
                cur_rows += int(frag_counts[fo])
                if len(cur_fords) >= 64 or cur_rows >= 4096:
                    frag_jobs.append(("frag", si, cur_fords))
                    cur_fords = []
                    cur_rows = 0
            if cur_fords:
                frag_jobs.append(("frag", si, cur_fords))

        take_jobs: list[tuple[str, int, list[tuple[int, tuple[int, int, int, int, int, bool]]]]] = []
        for si, items in sorted(take_by_src.items()):
            items.sort(key=lambda x: x[0])
            for s in range(0, len(items), 512):
                take_jobs.append(("take", si, items[s : s + 512]))

        all_jobs = frag_jobs + take_jobs

        # Stagger initial S3 burst gently across local ranks to avoid 16-rank HEAD storm.
        local_rank = int(os.environ.get("LOCAL_RANK", self.rank % 8))
        time.sleep(0.06 * local_rank)

        tls = threading.local()
        all_caches: list[dict] = []
        cache_lock = threading.Lock()

        def get_ds_and_fmap(si: int, need_fmap: bool):
            cache = getattr(tls, "ds_cache", None)
            if cache is None:
                cache = {}
                tls.ds_cache = cache
                with cache_lock:
                    all_caches.append(cache)
            entry = cache.get(si)
            if entry is None:
                src = self.sources[si]
                uri = str(src["uri"])
                ver = int(src["version"])
                ds = self._retry_s3(
                    lambda: lance.dataset(uri, version=ver, storage_options=options),
                    desc=f"open {src['dataset']}@{ver}",
                )
                fmap = {int(f.fragment_id): f for f in ds.get_fragments()} if need_fmap else None
                entry = (ds, fmap)
                cache[si] = entry
            elif need_fmap and entry[1] is None:
                ds = entry[0]
                fmap = {int(f.fragment_id): f for f in ds.get_fragments()}
                entry = (ds, fmap)
                cache[si] = entry
            return entry

        def encode_and_store_row(
            src_uri: str,
            row_2d: np.ndarray,
            t_raw: int,
            acts: list[tuple[int, int, int, int, int, bool]],
            mom_deltas: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        ) -> tuple[int, int]:
            if not np.isfinite(row_2d).all():
                raise ValueError(f"Nonfinite EEG detected in {src_uri}")
            nbytes = 0
            bad_cnt = 0
            for c_val, pool_idx, g_lid, g_rid, expected_vs, is_owned in acts:
                if t_raw != expected_vs:
                    raise ValueError(f"{src_uri}: valid_samples mismatch {t_raw} vs {expected_vs}")
                ch_idx = self.layout_channels[g_lid]
                sub = row_2d if self.layout_is_identity[g_lid] else row_2d[ch_idx]
                x16, m32, s32, is_bad, dead_mask, m64, v64 = rescale_page_to_fp16(sub)
                pool = self.c_pools[c_val]
                pool["x"][pool_idx, :, :t_raw] = x16
                if t_raw < PAGE_SAMPLES:
                    pool["x"][pool_idx, :, t_raw:] = 0
                dead_or_bad = dead_mask | bool(is_bad)
                pool_mean64[c_val][pool_idx] = np.where(dead_or_bad, 0.0, m64)
                pool_std64[c_val][pool_idx] = np.where(dead_or_bad, 0.0, np.sqrt(v64))
                pool["mean"][pool_idx] = m32
                pool["std"][pool_idx] = s32
                pool["bad"][pool_idx] = bool(is_bad)
                pool["valid_len"][pool_idx] = t_raw
                nbytes += c_val * PAGE_SAMPLES * 2 + c_val * 8 + 3
                if bool(is_bad):
                    bad_cnt += 1
                elif is_owned:
                    live = ~dead_mask
                    if live.any():
                        flat_ix = self.rec_ch_offset[g_rid] + ch_idx[live]
                        n_s = float(t_raw)
                        mom_deltas.append((flat_ix, n_s, m64[live].copy(), v64[live].copy()))
            return nbytes, bad_cnt

        def decode_arrow_batch(rb, src_uri: str, row_actions: list[Optional[list]], mom_deltas: list) -> tuple[int, int]:
            eeg_col = rb.column("eeg")
            vs_arr = rb.column("valid_samples").to_numpy(zero_copy_only=False)
            cc_arr = rb.column("channel_count").to_numpy(zero_copy_only=False)
            if hasattr(eeg_col, "combine_chunks"):
                eeg_col = eeg_col.combine_chunks()
            outer_off = eeg_col.offsets.to_numpy(zero_copy_only=False)
            inner = eeg_col.values
            inner_off = inner.offsets.to_numpy(zero_copy_only=False)
            flat = inner.values.to_numpy(zero_copy_only=False)

            b_len = len(rb)
            nbytes = 0
            bad_cnt = 0

            # Fast vectorized path when entire batch has 1 action/row, uniform (C, T), and identity layout.
            if (
                b_len >= 4
                and all(a is not None and len(a) == 1 for a in row_actions)
                and (vs_arr == vs_arr[0]).all()
                and (cc_arr == cc_arr[0]).all()
            ):
                first_act = row_actions[0][0]
                first_c = first_act[0]
                first_lid = first_act[2]
                if self.layout_is_identity[first_lid] and all(a[0][2] == first_lid for a in row_actions):
                    c_raw = int(cc_arr[0])
                    t_raw = int(vs_arr[0])
                    v0 = int(inner_off[outer_off[0]])
                    v1 = int(inner_off[outer_off[b_len]])
                    expected_total = b_len * c_raw * t_raw
                    if (v1 - v0) == expected_total and all(a[0][4] == t_raw for a in row_actions):
                        block = flat[v0:v1].reshape(b_len, c_raw, t_raw)
                        if not np.isfinite(block).all():
                            raise ValueError(f"Nonfinite EEG detected in {src_uri}")
                        x16, m32, s32, is_bad, dead_mask, m64, v64 = rescale_page_to_fp16(block)
                        pool = self.c_pools[first_c]
                        p_ids = np.asarray([a[0][1] for a in row_actions], dtype=np.int64)
                        pool["x"][p_ids, :, :t_raw] = x16
                        if t_raw < PAGE_SAMPLES:
                            pool["x"][p_ids, :, t_raw:] = 0
                        dead_or_bad = dead_mask | is_bad[:, None]
                        pool_mean64[first_c][p_ids] = np.where(dead_or_bad, 0.0, m64)
                        pool_std64[first_c][p_ids] = np.where(dead_or_bad, 0.0, np.sqrt(v64))
                        pool["mean"][p_ids] = m32
                        pool["std"][p_ids] = s32
                        pool["bad"][p_ids] = is_bad
                        pool["valid_len"][p_ids] = t_raw
                        nbytes = b_len * (first_c * PAGE_SAMPLES * 2 + first_c * 8 + 3)
                        bad_cnt = int(is_bad.sum())

                        # Accumulate owned non-bad Chan centered moments
                        ch_idx = self.layout_channels[first_lid]
                        n_s = float(t_raw)
                        for bi_i in range(b_len):
                            if is_bad[bi_i] or not row_actions[bi_i][0][5]:
                                continue
                            live = ~dead_mask[bi_i]
                            if live.any():
                                g_rid = row_actions[bi_i][0][3]
                                flat_ix = self.rec_ch_offset[g_rid] + ch_idx[live]
                                mom_deltas.append((flat_ix, n_s, m64[bi_i, live].copy(), v64[bi_i, live].copy()))
                        return nbytes, bad_cnt

            # General zero-copy per-row path (supports mixed lengths, channel filtering, hyperscanning 2-brains/row).
            for i, acts in enumerate(row_actions):
                if acts is None:
                    continue
                c_raw = int(cc_arr[i])
                t_raw = int(vs_arr[i])
                c0, c1 = int(outer_off[i]), int(outer_off[i + 1])
                if (c1 - c0) != c_raw:
                    raise ValueError(f"{src_uri}: channel_count {c_raw} != outer list len {c1 - c0}")
                v0, v1 = int(inner_off[c0]), int(inner_off[c1])
                n_floats = v1 - v0
                if c_raw <= 0 or (n_floats % c_raw) != 0:
                    raise ValueError(f"{src_uri}: ragged inner channel length (floats={n_floats}, c={c_raw})")
                t_stored = n_floats // c_raw
                if t_stored < t_raw:
                    raise ValueError(f"{src_uri}: stored len {t_stored} < valid_samples {t_raw}")
                row_2d = flat[v0:v1].reshape(c_raw, t_stored)[:, :t_raw]
                nb, bc = encode_and_store_row(src_uri, row_2d, t_raw, acts, mom_deltas)
                nbytes += nb
                bad_cnt += bc
            return nbytes, bad_cnt

        def run_job(job):
            mode, si, payload = job
            src = self.sources[si]
            src_uri = str(src["uri"])
            mom_deltas: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            if mode == "take":
                ds, _ = get_ds_and_fmap(si, need_fmap=False)
                # Coalesce duplicate row_ids (e.g., hyperscanning) before ds.take
                by_row: dict[int, list] = defaultdict(list)
                for g_row, act in payload:
                    by_row[g_row].append(act)
                uniq_rows = sorted(by_row.keys())
                tbl = self._retry_s3(
                    lambda: ds.take(uniq_rows, columns=["eeg", "valid_samples", "channel_count"]),
                    desc=f"take {src['dataset']} n={len(uniq_rows)}",
                )
                row_actions = [by_row[r] for r in uniq_rows]
                nb, bc = decode_arrow_batch(tbl, src_uri, row_actions, mom_deltas)
                return nb, bc, mom_deltas

            # mode == "frag": sequential streaming of contiguous fragments
            frag_ords = payload
            ds, fmap = get_ds_and_fmap(si, need_fmap=True)
            frag_ids = src["fragment_ids"]
            frag_counts = src["fragment_row_counts"]
            frag_objs = [fmap[int(frag_ids[fo])] for fo in frag_ords]

            actions: list[Optional[list]] = []
            tmap = stream_targets[si]
            for fo in frag_ords:
                n_r = int(frag_counts[fo])
                slot_list: list[Optional[list]] = [None] * n_r
                for in_f, acts in tmap[fo].items():
                    slot_list[in_f] = acts
                actions.extend(slot_list)

            def scan_chunk():
                local_deltas = []
                nbytes_tot = 0
                bad_tot = 0
                cursor = 0
                scanner = ds.scanner(
                    columns=["eeg", "valid_samples", "channel_count"],
                    fragments=frag_objs,
                    batch_size=256,
                    batch_readahead=6,
                    scan_in_order=True,
                )
                for rb in scanner.to_batches():
                    b_len = len(rb)
                    if b_len == 0:
                        continue
                    sub_acts = actions[cursor : cursor + b_len]
                    cursor += b_len
                    if any(a is not None for a in sub_acts):
                        nb, bc = decode_arrow_batch(rb, src_uri, sub_acts, local_deltas)
                        nbytes_tot += nb
                        bad_tot += bc
                if cursor != len(actions):
                    raise RuntimeError(f"{src_uri}: scanned {cursor} rows != expected {len(actions)}")
                return nbytes_tot, bad_tot, local_deltas

            return self._retry_s3(scan_chunk, desc=f"scan {src['dataset']} frags={len(frag_ords)}")

        loaded = 0
        bad_pages_local = 0
        last_log = time.monotonic()
        jobs_iter = iter(all_jobs)
        with ThreadPoolExecutor(max_workers=self.io_workers) as pool:
            pending = {pool.submit(run_job, j) for _, j in zip(range(self.io_workers), jobs_iter)}
            while pending:
                done, pending = futures_wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    nb, bc, mom_deltas = fut.result()
                    loaded += nb
                    bad_pages_local += bc
                    for flat_ix, n_b, m_b, v_b in mom_deltas:
                        # Chan's exact parallel centered-moment merge (zero catastrophic cancellation at high DC).
                        n_a = moments[flat_ix, 0]
                        m_a = moments[flat_ix, 1]
                        m2_a = moments[flat_ix, 2]
                        n_new = n_a + n_b
                        delta = m_b - m_a
                        moments[flat_ix, 0] = n_new
                        moments[flat_ix, 1] = m_a + delta * (n_b / n_new)
                        moments[flat_ix, 2] = m2_a + n_b * v_b + (delta * delta) * (n_a * n_b / n_new)
                    nxt = next(jobs_iter, None)
                    if nxt is not None:
                        pending.add(pool.submit(run_job, nxt))
                now = time.monotonic()
                if now - last_log >= 20.0:
                    elapsed = max(1e-3, now - started)
                    mib_s = (loaded / (2**20)) / elapsed
                    rem_gib = max(0.0, (self.total_bytes - loaded) / (2**30))
                    eta_s = (rem_gib * 1024.0 / mib_s) if mib_s > 0 else 0.0
                    event(
                        "ram_preload",
                        rank=self.rank,
                        role=self.catalog.get("split_role", "unknown"),
                        gib=round(loaded / (2**30), 2),
                        total_gib=round(self.total_bytes / (2**30), 2),
                        fp16_mib_s=round(mib_s, 1),
                        bad_pages=bad_pages_local,
                        seconds=round(elapsed, 1),
                        eta_s=round(eta_s, 1),
                    )
                    last_log = now

        # Explicitly drop thread-local Lance dataset handles to release FDs immediately.
        for cache in all_caches:
            cache.clear()
        all_caches.clear()

        # Cross-rank two-pass Chan FP64 reduction (immune to high-DC catastrophic cancellation).
        n_loc = moments[:, 0]
        m_loc = moments[:, 1]
        m2_loc = moments[:, 2]
        n_and_sum = np.column_stack([n_loc, n_loc * m_loc]).astype(np.float64, copy=False)
        chunk_rows = 262144
        if dist.is_available() and dist.is_initialized():
            for start in range(0, self.total_rec_slots, chunk_rows):
                part = torch.from_numpy(n_and_sum[start : start + chunk_rows]).to(self.device)
                dist.all_reduce(part)
                n_and_sum[start : start + chunk_rows] = part.cpu().numpy()

        global_n = n_and_sum[:, 0]
        safe_gn = np.maximum(global_n, 1.0)
        global_mean64 = np.where(global_n > 0.0, n_and_sum[:, 1] / safe_gn, 0.0)
        del n_and_sum

        # Pass 2: shift each rank's local M2 around exact global_mean64 and sum across ranks.
        m2_global = m2_loc + n_loc * np.square(m_loc - global_mean64, dtype=np.float64)
        if dist.is_available() and dist.is_initialized():
            for start in range(0, self.total_rec_slots, chunk_rows):
                part = torch.from_numpy(m2_global[start : start + chunk_rows]).to(self.device)
                dist.all_reduce(part)
                m2_global[start : start + chunk_rows] = part.cpu().numpy()

        var64 = np.maximum(0.0, m2_global / safe_gn)
        global_std64 = np.sqrt(var64)
        # Preserve tiny-scale datasets like ds004577 (~2.2e-11 >> 1e-15); only mask truly dead channels (<1e-15).
        dead_rec = (global_n <= 0.0) | (global_std64 < 1e-15)
        self.rec_means = np.where(dead_rec, 0.0, global_mean64).astype(np.float32)
        self.rec_stds = np.where(dead_rec, 1.0, global_std64).astype(np.float32)

        # Pre-bake exact FP64 `(page_std / rec_std)` -> pool["std"] and `(page_mean - rec_mean) / rec_std` -> pool["mean"].
        # Eliminates inter-page FP32 DC loss and cuts runtime GPU H2D normalization metadata in half!
        safe_rec_std64 = np.where(dead_rec, 1.0, global_std64)
        for loc_seg_id in range(len(self.seg_pool_start)):
            c_val = int(self.seg_c[loc_seg_id])
            p0 = int(self.seg_pool_start[loc_seg_id])
            np_seg = int(self.seg_num_pages[loc_seg_id])
            g_rid = int(self.seg_rec_id[loc_seg_id])
            g_lid = int(self.seg_layout_id[loc_seg_id])
            flat_ch = self.rec_ch_offset[g_rid] + self.layout_channels[g_lid]
            rm64 = global_mean64[flat_ch]
            rs64 = safe_rec_std64[flat_ch]
            dr = dead_rec[flat_ch]
            pm64 = pool_mean64[c_val][p0 : p0 + np_seg]
            ps64 = pool_std64[c_val][p0 : p0 + np_seg]
            live = (ps64 > 0.0) & (~dr[None, :])
            self.c_pools[c_val]["std"][p0 : p0 + np_seg] = np.where(live, ps64 / rs64[None, :], 0.0).astype(np.float32)
            self.c_pools[c_val]["mean"][p0 : p0 + np_seg] = np.where(
                live, (pm64 - rm64[None, :]) / rs64[None, :], 0.0
            ).astype(np.float32)

        del moments, m2_global, pool_mean64, pool_std64, global_mean64, global_std64, safe_rec_std64

        # Post-QC filtering: drop any owned view overlapping a runtime-detected `pool["bad"]` page,
        # then run ONE dist.all_gather_object so all 16 ranks hold identical bucket counts & Plan-B weights!
        filtered_owned_views: dict[tuple[int, int], np.ndarray] = {}
        local_counts: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        dropped_views_local = 0

        for bkey, raw_v in self._raw_local_owned_views.items():
            if len(raw_v) == 0:
                filtered_owned_views[bkey] = raw_v
                continue
            c_val, h_val = bkey
            length = wr.samples_for_h(h_val)
            pool_bad = self.c_pools[c_val]["bad"]
            if not pool_bad.any():
                kept = raw_v
            else:
                loc_sids = raw_v[:, 0]
                s0s = raw_v[:, 1]
                p_starts = self.seg_pool_start[loc_sids]
                k0s = s0s // PAGE_SAMPLES
                k1s = (s0s + length - 1) // PAGE_SAMPLES
                keep_mask = np.ones(len(raw_v), dtype=bool)
                # Fast vectorized check for single-page views (vast majority); exact loop for multi-page views.
                single = k0s == k1s
                if single.any():
                    keep_mask[single] = ~pool_bad[p_starts[single] + k0s[single]]
                multi_idx = np.flatnonzero(~single)
                for mi in multi_idx.tolist():
                    p0 = int(p_starts[mi] + k0s[mi])
                    p1 = int(p_starts[mi] + k1s[mi])
                    if pool_bad[p0 : p1 + 1].any():
                        keep_mask[mi] = False
                kept = raw_v[keep_mask]
                dropped_views_local += int((~keep_mask).sum())

            filtered_owned_views[bkey] = kept
            if len(kept) > 0:
                keys_1d = kept[:, 3] * 2 + kept[:, 2]
                u_k, u_cnt = np.unique(keys_1d, return_counts=True)
                local_counts[bkey] = {(kv // 2, kv % 2): int(cntv) for kv, cntv in zip(u_k.tolist(), u_cnt.tolist())}

        # Compute post-QC surviving local intrinsic tokens per dataset from non-bad owned pages.
        local_intrinsic: dict[int, float] = defaultdict(float)
        for _si, _fo, _inf, _gr, c_val, pool_idx, _glid, _grid, vs, is_owned, ds_id in self._page_load_specs:
            if not is_owned:
                continue
            if not self.c_pools[c_val]["bad"][pool_idx]:
                ph = max(1, (vs - wr.PATCH_SIZE) // wr.PATCH_STEP + 1)
                local_intrinsic[ds_id] += float(c_val * ph)

        # Free raw specs now that pages are in RAM!
        self._page_load_specs = []
        self._raw_local_owned_views = {}

        if dist.is_available() and dist.is_initialized():
            gathered = [None] * self.world
            dist.all_gather_object(gathered, (local_counts, dict(local_intrinsic), bad_pages_local, dropped_views_local))
        else:
            gathered = [(local_counts, dict(local_intrinsic), bad_pages_local, dropped_views_local)]

        global_bkt_dsev: dict[tuple[int, int], dict[tuple[int, int], np.ndarray]] = defaultdict(dict)
        global_intrinsic: dict[str, float] = {d: 0.0 for d in self.dataset_names}
        tot_bad_pages = 0
        tot_dropped_views = 0

        for r_idx, (r_counts, r_intr, r_bad, r_drop) in enumerate(gathered):
            tot_bad_pages += int(r_bad)
            tot_dropped_views += int(r_drop)
            for d_i, tok in r_intr.items():
                global_intrinsic[self.dataset_names[int(d_i)]] += float(tok)
            for bkey, dmap in r_counts.items():
                target_dmap = global_bkt_dsev[bkey]
                for pair_k, cntv in dmap.items():
                    vec = target_dmap.get(pair_k)
                    if vec is None:
                        vec = np.zeros(self.world, dtype=np.int64)
                        target_dmap[pair_k] = vec
                    vec[r_idx] = int(cntv)

        self.post_qc_dropped_pages = tot_bad_pages
        self.post_qc_dropped_views = tot_dropped_views
        self._apply_global_counts(global_bkt_dsev, dict(global_intrinsic), filtered_owned_views)
        gc.collect()

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        elapsed = max(1e-3, time.monotonic() - started)
        event(
            "ram_ready",
            rank=self.rank,
            role=self.catalog.get("split_role", "unknown"),
            gib=round(loaded / (2**30), 2),
            fp16_mib_s=round((loaded / (2**20)) / elapsed, 1),
            post_qc_bad_pages_global=tot_bad_pages,
            post_qc_dropped_views_global=tot_dropped_views,
            active_buckets=len(self.bucket_keys),
            seconds=round(elapsed, 1),
        )

    def _cyclic_draw_range(
        self,
        local_idx: np.ndarray,
        start_pos: int,
        end_pos: int,
        seed_base: int,
    ) -> np.ndarray:
        n = len(local_idx)
        if end_pos <= start_pos or n == 0:
            return np.empty(0, dtype=np.int64)
        first_cycle = start_pos // n
        last_cycle = (end_pos - 1) // n
        chunks = []
        for cyc in range(first_cycle, last_cycle + 1):
            c_rng = np.random.default_rng(seed_base + cyc * 1000003)
            perm = local_idx[c_rng.permutation(n)]
            s = max(start_pos, cyc * n) - cyc * n
            e = min(end_pos, (cyc + 1) * n) - cyc * n
            chunks.append(perm[s:e])
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def _weighted_range(
        self, mult: float, n_rows: int, epoch: int, r: int, c: int, h: int, d_i: int, ev_val: int
    ) -> tuple[int, int]:
        if n_rows <= 0 or mult <= 0.0:
            return 0, 0
        exact = mult * float(n_rows)
        phase = float(np.random.default_rng(17 + r * 131 + c * 37 + h * 11 + d_i * 7 + ev_val * 3).random())
        return int(math.floor(epoch * exact + phase)), int(math.floor((epoch + 1) * exact + phase))

    def plan(self, epoch: int, token_budget: int, pad: bool = True) -> list[tuple[tuple[int, int], np.ndarray, np.ndarray]]:
        if not self.weighted or not pad:
            return self._plan_unweighted(epoch, token_budget, pad=pad)
        return self._plan_weighted(epoch, token_budget)

    def _plan_unweighted(
        self, epoch: int, token_budget: int, pad: bool = True
    ) -> list[tuple[tuple[int, int], np.ndarray, np.ndarray]]:
        order_rng = np.random.default_rng(42 + epoch)
        local_rng = np.random.default_rng(100000 * self.rank + 42 + epoch)
        batches: list[tuple[tuple[int, int], np.ndarray, np.ndarray]] = []
        for key in self.bucket_keys:
            b = self.buckets[key]
            if not pad and not b["owns"]:
                continue
            if b["owns"]:
                ix = np.arange(len(b["views"]), dtype=np.int64)
                real_mask = np.ones(len(ix), dtype=bool)
            else:
                ix = np.empty(0, dtype=np.int64)
                real_mask = np.empty(0, dtype=bool)
            if pad and len(ix) < b["size"]:
                deficit = b["size"] - len(ix)
                extra = local_rng.choice(len(b["views"]), deficit, replace=True)
                ix = np.concatenate([ix, extra])
                real_mask = np.concatenate([real_mask, np.zeros(deficit, dtype=bool)])
            perm = local_rng.permutation(len(ix))
            ix = ix[perm]
            real_mask = real_mask[perm]
            c, h = key
            size = self.batch_size_for_bucket(c, h, token_budget)
            batches.extend((key, ix[i : i + size], real_mask[i : i + size]) for i in range(0, len(ix), size))
        return [batches[i] for i in order_rng.permutation(len(batches))]

    def _plan_weighted(
        self, epoch: int, token_budget: int
    ) -> list[tuple[tuple[int, int], np.ndarray, np.ndarray]]:
        assert self.mult_cont_arr is not None and self.mult_ev_arr is not None
        order_rng = np.random.default_rng(42 + epoch)
        local_rng = np.random.default_rng(100000 * self.rank + 42 + epoch)
        batches: list[tuple[tuple[int, int], np.ndarray, np.ndarray]] = []

        for key in self.bucket_keys:
            b = self.buckets[key]
            c, h = key
            dmap = self.global_bucket_dsev_rank_counts[key]
            rank_totals = np.zeros(self.world, dtype=np.int64)
            my_ranges: list[tuple[tuple[int, int], int, int]] = []
            for (d_i, ev_val) in sorted(dmap.keys()):
                mult = float(self.mult_ev_arr[d_i] if ev_val == 1 else self.mult_cont_arr[d_i])
                cnt_vec = dmap[(d_i, ev_val)]
                for r in range(self.world):
                    sp, ep = self._weighted_range(mult, int(cnt_vec[r]), epoch, r, c, h, d_i, ev_val)
                    q = ep - sp
                    rank_totals[r] += q
                    if r == self.rank and q > 0:
                        my_ranges.append(((d_i, ev_val), sp, ep))

            l_max = int(rank_totals.max())
            if l_max == 0:
                continue

            parts = []
            for (d_i, ev_val), sp, ep in my_ranges:
                local_idx = b["local_by_dsev"][(d_i, ev_val)]
                seed_base = 1000003 * (self.rank + 1) + 7919 * (d_i + 1) + 257 * c + 13 * h + 5 * ev_val
                parts.append(self._cyclic_draw_range(local_idx, sp, ep, seed_base))
            ix = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            n_real = len(ix)

            if n_real < l_max:
                deficit = l_max - n_real
                if n_real > 0:
                    extra = local_rng.choice(ix, size=deficit, replace=True)
                else:
                    extra = local_rng.choice(len(b["views"]), size=deficit, replace=True)
                ix = np.concatenate([ix, extra])
                real_mask = np.zeros(l_max, dtype=bool)
                real_mask[:n_real] = True
            else:
                ix = ix[:l_max]
                real_mask = np.ones(l_max, dtype=bool)

            perm = local_rng.permutation(len(ix))
            ix = ix[perm]
            real_mask = real_mask[perm]
            size = self.batch_size_for_bucket(c, h, token_budget)
            batches.extend((key, ix[i : i + size], real_mask[i : i + size]) for i in range(0, len(ix), size))

        return [batches[i] for i in order_rng.permutation(len(batches))]

    def weighted_bucket_lmax(self, epoch: int = 0) -> dict[tuple[int, int], int]:
        if not self.weighted or self.mult_cont_arr is None or self.mult_ev_arr is None:
            return {key: int(b["size"]) for key, b in self.buckets.items()}
        out: dict[tuple[int, int], int] = {}
        for key in self.bucket_keys:
            c, h = key
            dmap = self.global_bucket_dsev_rank_counts[key]
            rank_totals = np.zeros(self.world, dtype=np.int64)
            for (d_i, ev_val), cnt_vec in dmap.items():
                mult = float(self.mult_ev_arr[d_i] if ev_val == 1 else self.mult_cont_arr[d_i])
                for r in range(self.world):
                    sp, ep = self._weighted_range(mult, int(cnt_vec[r]), epoch, r, c, h, d_i, ev_val)
                    rank_totals[r] += ep - sp
            out[key] = int(rank_totals.max())
        return out

    def plan_steps(
        self,
        epoch: int,
        token_budget: int,
        min_step_tokens_ratio: float = 0.50,
        target_step_tokens_ratio: float = 0.85,
        max_microsteps: int = 16,
        grad_accum_steps: int = 1,
    ) -> list[list[tuple[tuple[int, int], np.ndarray, np.ndarray]]]:
        """Group tiny-bucket batches and optional grad_accum_steps into multi-microstep DDP optimizer steps."""
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        raw_batches = self.plan(epoch, token_budget, pad=True)
        if min_step_tokens_ratio <= 0.0:
            all_steps = [[spec] for spec in raw_batches]
        else:
            min_tok = float(token_budget) * float(min_step_tokens_ratio)
            target_tok = float(token_budget) * float(target_step_tokens_ratio)
            max_tok = float(token_budget) * 1.25

            full_steps: list[list[tuple[tuple[int, int], np.ndarray, np.ndarray]]] = []
            small_batches: list[tuple[tuple[int, int], np.ndarray, np.ndarray]] = []
            for spec in raw_batches:
                (c, h), ids, _valid = spec
                tok = float(len(ids) * c * h)
                if tok >= min_tok:
                    full_steps.append([spec])
                else:
                    small_batches.append(spec)

            packed_steps: list[list[tuple[tuple[int, int], np.ndarray, np.ndarray]]] = []
            cur_group: list[tuple[tuple[int, int], np.ndarray, np.ndarray]] = []
            cur_tok = 0.0
            for spec in small_batches:
                (c, h), ids, _valid = spec
                tok = float(len(ids) * c * h)
                if cur_group and (cur_tok + tok > max_tok or len(cur_group) >= max_microsteps):
                    packed_steps.append(cur_group)
                    cur_group = []
                    cur_tok = 0.0
                cur_group.append(spec)
                cur_tok += tok
                if cur_tok >= target_tok or len(cur_group) >= max_microsteps:
                    packed_steps.append(cur_group)
                    cur_group = []
                    cur_tok = 0.0
            if cur_group:
                if packed_steps and cur_tok < min_tok and len(packed_steps[-1]) + len(cur_group) <= max_microsteps:
                    packed_steps[-1].extend(cur_group)
                else:
                    packed_steps.append(cur_group)

            all_steps = full_steps + packed_steps

        step_rng = np.random.default_rng(1042 + epoch)
        ordered = [all_steps[i] for i in step_rng.permutation(len(all_steps))]
        if grad_accum_steps > 1:
            merged: list[list[tuple[tuple[int, int], np.ndarray, np.ndarray]]] = []
            for i in range(0, len(ordered), grad_accum_steps):
                chunk = ordered[i : i + grad_accum_steps]
                merged.append([spec for grp in chunk for spec in grp])
            return merged
        return ordered

    def steps(
        self,
        token_budget: int,
        epoch: int = 0,
        min_step_tokens_ratio: float = 0.50,
        grad_accum_steps: int = 1,
    ) -> int:
        return len(
            self.plan_steps(
                epoch,
                token_budget,
                min_step_tokens_ratio=min_step_tokens_ratio,
                grad_accum_steps=grad_accum_steps,
            )
        )

    @staticmethod
    def masked_channels_per_step(c: int) -> int:
        """Exact per-time-patch masked channel count for C >= 3 (matches Combo B for C >= 8)."""
        if c < 8:
            return max(1, min(c - 1, int(round(0.55 * c))))
        return int(0.55 * c)

    def spatial_masks_from_layouts(
        self, layout_ids: np.ndarray, c: int, h: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        b = len(layout_ids)
        near = np.stack([self.layout_near[int(i)] for i in layout_ids])
        dropout_near = np.stack([self.layout_dropout_near[int(i)] for i in layout_ids])
        target_main = self.masked_channels_per_step(c)

        def spatial(adjacency: np.ndarray, target: int, initial: np.ndarray | None = None) -> np.ndarray:
            if target <= 0:
                return np.zeros((b, c), dtype=bool)
            mask = np.zeros((b, c), dtype=bool) if initial is None else initial.copy()
            while True:
                active = np.flatnonzero(mask.sum(-1) < target)
                if not len(active):
                    break
                scores = rng.random((len(active), c))
                scores[mask[active]] = -1.0
                center = scores.argmax(-1)
                mask[active] |= adjacency[active, center]
            chosen = np.argsort(~mask, axis=-1, kind="stable")[:, :target]
            result = np.zeros_like(mask)
            result[np.arange(b)[:, None], chosen] = True
            return result

        time_masks = []
        if h >= 3:
            dropout_target = int(0.1 * c)
            dropout = spatial(dropout_near, dropout_target) if dropout_target > 0 else np.zeros((b, c), dtype=bool)
            for _ in range(h // 3):
                m = spatial(near, target_main, dropout)
                time_masks.extend([m] * 3)
            for _ in range(h % 3):
                time_masks.append(spatial(near, target_main))
        else:
            for _ in range(h):
                time_masks.append(spatial(near, target_main))

        mask = np.stack(time_masks, axis=-1).reshape(b, c * h)
        all_indices = np.broadcast_to(np.arange(c * h), mask.shape)
        return all_indices[mask].reshape(b, -1).copy(), all_indices[~mask].reshape(b, -1).copy()

    def _gather_rec_stats(self, g_rids: np.ndarray, g_lids: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
        """Gather per-example recording `(rec_means, rec_stds)` of shape `[B, C]` float32."""
        b = len(g_rids)
        assert self.rec_means is not None and self.rec_stds is not None
        r_offsets = self.rec_ch_offset[g_rids]  # [B]
        channels = np.stack([self.layout_channels[int(i)] for i in g_lids])  # [B, C]
        flat_idx = r_offsets[:, None] + channels
        return self.rec_means[flat_idx], self.rec_stds[flat_idx]

    def cpu_batch(
        self,
        spec: tuple[tuple[int, int], np.ndarray, np.ndarray],
        seed: int,
        is_train: bool = True,
        include_meta: bool = False,
    ) -> dict:
        key, ids, valid_mask = spec
        c, h = key
        b_len = len(ids)
        length = wr.samples_for_h(h)
        rng = np.random.default_rng(seed)

        bkt = self.buckets[key]
        pin = self.device.type == "cuda"

        def to_cpu_t(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            return t.pin_memory() if pin else t

        # Empty-rank local dummy synthesis (zero borrowed segments, zero wasted RAM/S3, sample_valid=False).
        if not bkt["owns"]:
            fb_lid = int(bkt["fallback_lid"])
            g_lids = np.full(b_len, fb_lid, dtype=np.int64)
            pos = np.broadcast_to(self.layouts[fb_lid], (b_len, c, 3)).copy()
            masked, unmasked = self.spatial_masks_from_layouts(g_lids, c, h, rng)
            x_payload = ("norm_fp16", to_cpu_t(np.zeros((b_len, c, length), dtype=np.float16)))
            ctx_payload = None
            if h <= 3:
                ctx_payload = (
                    "prenorm",
                    to_cpu_t(np.zeros((b_len, c, PAGE_SAMPLES), dtype=np.float16)),
                    to_cpu_t(np.zeros(b_len, dtype=np.int64)),
                    to_cpu_t(np.zeros(b_len, dtype=bool)),
                )
            out = {
                "x_payload": x_payload,
                "pos": to_cpu_t(pos),
                "masked": to_cpu_t(masked),
                "unmasked": to_cpu_t(unmasked),
                "ctx_payload": ctx_payload,
                "h_idx": wr.H_TO_IDX[h],
            }
            if include_meta:
                out["ds_ids"] = to_cpu_t(np.zeros(b_len, dtype=np.int64))
                out["valid_lens"] = to_cpu_t(np.full(b_len, length, dtype=np.int64))
            else:
                out["sample_valid"] = to_cpu_t(np.zeros(b_len, dtype=bool))
            return out

        v_rows = bkt["views"][ids]  # [B, 4]: [loc_seg_id, start_in_seg, is_event, ds_id]
        loc_sids = v_rows[:, 0]
        s0_arr = v_rows[:, 1].copy()
        ds_ids = v_rows[:, 3]

        p_starts = self.seg_pool_start[loc_sids]
        tot_samples = self.seg_total_samples[loc_sids]
        g_lids = self.seg_layout_id[loc_sids]

        pool = self.c_pools[c]
        pool_x = pool["x"]
        # After preload(), pool["std"] holds FP64-baked scale=(page_std/rec_std) and pool["mean"] holds
        # FP64-baked shift=(page_mean-rec_mean)/rec_std (with exact 0.0 for dead channels).
        pool_shift = pool["mean"]
        pool_scale = pool["std"]
        pool_bad = pool["bad"]

        # Optional random training jitter (±20 samples = ±0.1s) on EVENT views only (keeps continuous
        # page-aligned H=11 views on the zero-copy single-page fast path), staying inside segment & clean pages.
        if is_train and self.jitter_samples > 0:
            ev_mask = v_rows[:, 2] == 1
            if ev_mask.any():
                jit = rng.integers(-self.jitter_samples, self.jitter_samples + 1, size=b_len)
                s_cand = np.where(ev_mask, np.clip(s0_arr + jit, 0, np.maximum(0, tot_samples - length)), s0_arr)
                if pool_bad.any():
                    for i in np.flatnonzero(s_cand != s0_arr).tolist():
                        pk0 = int(p_starts[i] + s_cand[i] // PAGE_SAMPLES)
                        pk1 = int(p_starts[i] + (s_cand[i] + length - 1) // PAGE_SAMPLES)
                        if not pool_bad[pk0 : pk1 + 1].any():
                            s0_arr[i] = s_cand[i]
                else:
                    s0_arr = s_cand

        pos = np.stack([self.layouts[int(i)] for i in g_lids])
        masked, unmasked = self.spatial_masks_from_layouts(g_lids, c, h, rng)

        k0 = s0_arr // PAGE_SAMPLES
        k1 = (s0_arr + length - 1) // PAGE_SAMPLES
        o0 = s0_arr - k0 * PAGE_SAMPLES
        all_single_page = bool((k0 == k1).all())

        if all_single_page:
            p_ids = p_starts + k0
            if length == PAGE_SAMPLES and bool((o0 == 0).all()):
                x16 = np.ascontiguousarray(pool_x[p_ids])
            elif bool((o0 == o0[0]).all()):
                off = int(o0[0])
                x16 = np.ascontiguousarray(pool_x[p_ids, :, off : off + length])
            else:
                x16 = np.empty((b_len, c, length), dtype=np.float16)
                for i in range(b_len):
                    off = int(o0[i])
                    x16[i] = pool_x[int(p_ids[i]), :, off : off + length]
            x_payload = ("baked_fp16", to_cpu_t(x16), to_cpu_t(pool_shift[p_ids]), to_cpu_t(pool_scale[p_ids]))
        else:
            # Multi-page seamless stitching using FP64-baked (scale, shift), then compact fp16 transfer.
            x_norm = np.empty((b_len, c, length), dtype=np.float32)
            for i in range(b_len):
                reconstruct_span_f32(
                    pool_x,
                    pool_shift,
                    pool_scale,
                    int(p_starts[i]),
                    int(s0_arr[i]),
                    length,
                    x_norm[i],
                )
            np.clip(x_norm, -15.0, 15.0, out=x_norm)
            x_payload = ("norm_fp16", to_cpu_t(x_norm.astype(np.float16)))

        # Short-window H in {1, 2, 3}: hybrid GPU single-page context fast path + CPU boundary stitching.
        ctx_payload = None
        if h <= 3:
            ctx_raw_fp16 = np.zeros((b_len, c, PAGE_SAMPLES), dtype=np.float16)
            ctx_sh = np.zeros((b_len, c), dtype=np.float32)
            ctx_sc = np.zeros((b_len, c), dtype=np.float32)
            ctx_prenorm = np.zeros(b_len, dtype=bool)
            ctx_offs = np.zeros(b_len, dtype=np.int64)
            ctx_valid = np.zeros(b_len, dtype=bool)
            half_pad = (((PAGE_SAMPLES - length) // 2) // 20) * 20

            # Fast vectorized classification of single-page interior rows (>= 100 samples = 0.5s buffer each side).
            can_single = (
                valid_mask
                & (tot_samples >= PAGE_SAMPLES)
                & (k0 == k1)
                & (((k0 + 1) * PAGE_SAMPLES) <= tot_samples)
                & (o0 >= 100)
                & ((o0 + length) <= (PAGE_SAMPLES - 100))
            )
            single_p_ids = p_starts + k0
            if can_single.any() and pool_bad.any():
                can_single &= ~pool_bad[single_p_ids]

            s_idx = np.flatnonzero(can_single)
            if len(s_idx) > 0:
                sp_ids = single_p_ids[s_idx]
                ctx_raw_fp16[s_idx] = pool_x[sp_ids]
                ctx_sh[s_idx] = pool_shift[sp_ids]
                ctx_sc[s_idx] = pool_scale[sp_ids]
                ctx_offs[s_idx] = o0[s_idx]
                ctx_valid[s_idx] = True

            # Minority (~15-20%) near/across page boundaries.
            rem_idx = np.flatnonzero(valid_mask & (tot_samples >= PAGE_SAMPLES) & (~can_single))
            if len(rem_idx) > 0:
                scratch = np.empty((c, PAGE_SAMPLES), dtype=np.float32)
                for i in rem_idx.tolist():
                    seg_len = int(tot_samples[i])
                    s_i = int(s0_arr[i])
                    c0 = max(0, min(seg_len - PAGE_SAMPLES, s_i - half_pad))
                    ck0 = c0 // PAGE_SAMPLES
                    ck1 = (c0 + PAGE_SAMPLES - 1) // PAGE_SAMPLES
                    ps = int(p_starts[i])

                    if pool_bad[ps + ck0 : ps + ck1 + 1].any():
                        if k0[i] == k1[i]:
                            alt_c0 = int(k0[i]) * PAGE_SAMPLES
                            if alt_c0 + PAGE_SAMPLES <= seg_len and not pool_bad[ps + int(k0[i])]:
                                c0 = alt_c0
                                ck0 = ck1 = int(k0[i])
                            else:
                                continue
                        else:
                            continue

                    if ck0 == ck1:
                        p = ps + ck0
                        ctx_raw_fp16[i] = pool_x[p]
                        ctx_sh[i] = pool_shift[p]
                        ctx_sc[i] = pool_scale[p]
                        ctx_offs[i] = s_i - c0
                        ctx_valid[i] = True
                    else:
                        reconstruct_span_f32(pool_x, pool_shift, pool_scale, ps, c0, PAGE_SAMPLES, scratch)
                        np.clip(scratch, -15.0, 15.0, out=scratch)
                        ctx_raw_fp16[i] = scratch.astype(np.float16)
                        ctx_prenorm[i] = True
                        ctx_offs[i] = s_i - c0
                        ctx_valid[i] = True

            if bool(ctx_prenorm.all()):
                ctx_payload = ("prenorm", to_cpu_t(ctx_raw_fp16), to_cpu_t(ctx_offs), to_cpu_t(ctx_valid))
            else:
                ctx_payload = (
                    "hybrid",
                    to_cpu_t(ctx_raw_fp16),
                    to_cpu_t(ctx_sh),
                    to_cpu_t(ctx_sc),
                    to_cpu_t(ctx_prenorm),
                    to_cpu_t(ctx_offs),
                    to_cpu_t(ctx_valid),
                )

        out = {
            "x_payload": x_payload,
            "pos": to_cpu_t(pos),
            "masked": to_cpu_t(masked),
            "unmasked": to_cpu_t(unmasked),
            "ctx_payload": ctx_payload,
            "h_idx": wr.H_TO_IDX[h],
        }
        if include_meta:
            out["ds_ids"] = to_cpu_t(ds_ids)
            out["valid_lens"] = to_cpu_t(np.full(b_len, length, dtype=np.int64))
        else:
            out["sample_valid"] = to_cpu_t(valid_mask)
        return out

    def batches(
        self,
        plan: list[tuple[tuple[int, int], np.ndarray, np.ndarray]],
        epoch: int,
        start_step: int = 0,
        is_train: bool = True,
        include_meta: bool = False,
        custom_seeds: list[int] | None = None,
    ) -> Iterator[tuple]:
        pool = ThreadPoolExecutor(max_workers=self.prefetch_workers)
        is_cuda = self.device.type == "cuda"

        def prepare(item):
            if is_cuda:
                torch.cuda.set_device(self.device)
            idx, spec = item
            seed = custom_seeds[idx] if custom_seeds is not None else (42 + self.rank * 1000000 + epoch * 100000 + idx)
            return self.cpu_batch(spec, seed, is_train=is_train, include_meta=include_meta)

        items = iter(enumerate(plan, 0 if custom_seeds is not None else start_step))
        pending = [pool.submit(prepare, item) for _, item in zip(range(self.prefetch_depth), items)]
        stream = torch.cuda.Stream(device=self.device) if is_cuda else None

        def transfer(cpu_dict: dict) -> tuple:
            def to_dev(t: torch.Tensor) -> torch.Tensor:
                return t.to(self.device, non_blocking=is_cuda) if is_cuda else t

            xp = cpu_dict["x_payload"]
            if xp[0] == "baked_fp16":
                _, x16, sh, sc = xp
                x16_d = to_dev(x16)
                sh_d = to_dev(sh)
                sc_d = to_dev(sc)
                live = sc_d > 0.0
                x = torch.where(
                    live[..., None],
                    (x16_d.float() * sc_d[..., None] + sh_d[..., None]).clamp_(-15.0, 15.0),
                    0.0,
                )
            else:
                x = to_dev(xp[1]).float()

            pos = to_dev(cpu_dict["pos"])
            masked = to_dev(cpu_dict["masked"])
            unmasked = to_dev(cpu_dict["unmasked"])

            cp = cpu_dict["ctx_payload"]
            if cp is not None:
                if cp[0] == "prenorm":
                    _, c_raw, c_offs, c_valid = cp
                    ctx_eeg = to_dev(c_raw)
                else:
                    _, c_raw, c_sh, c_sc, c_pre, c_offs, c_valid = cp
                    c_raw_d = to_dev(c_raw)
                    c_pre_d = to_dev(c_pre)
                    c_sh_d = to_dev(c_sh)
                    c_sc_d = to_dev(c_sc)
                    c_live = c_sc_d > 0.0
                    c_norm = torch.where(
                        c_live[..., None],
                        (c_raw_d.float() * c_sc_d[..., None] + c_sh_d[..., None]).clamp_(-15.0, 15.0),
                        0.0,
                    ).to(torch.float16)
                    ctx_eeg = torch.where(c_pre_d[:, None, None], c_raw_d, c_norm)
                ctx_offs = to_dev(c_offs)
                ctx_valid = to_dev(c_valid)
            else:
                ctx_eeg = ctx_offs = ctx_valid = None

            if include_meta:
                ds_ids = to_dev(cpu_dict["ds_ids"])
                valid_lens = to_dev(cpu_dict["valid_lens"])
                return (x, pos, masked, unmasked, ds_ids, valid_lens, ctx_eeg, ctx_offs, ctx_valid, cpu_dict["h_idx"])
            sample_valid = to_dev(cpu_dict["sample_valid"])
            return (x, pos, masked, unmasked, sample_valid, ctx_eeg, ctx_offs, ctx_valid)

        def next_gpu():
            if not pending:
                return None
            cpu_dict = pending.pop(0).result()
            item = next(items, None)
            if item is not None:
                pending.append(pool.submit(prepare, item))
            if is_cuda and stream is not None:
                with torch.cuda.stream(stream):
                    gpu = transfer(cpu_dict)
            else:
                gpu = transfer(cpu_dict)
            return gpu, cpu_dict

        try:
            current = next_gpu()
            while current is not None:
                if is_cuda and stream is not None:
                    torch.cuda.current_stream(self.device).wait_stream(stream)
                gpu, _cpu_ref = current
                if is_cuda:
                    cur_stream = torch.cuda.current_stream(self.device)
                    for item in gpu:
                        if torch.is_tensor(item):
                            item.record_stream(cur_stream)
                following = next_gpu()
                yield gpu
                current = following
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def step_batches(
        self,
        step_plan: list[list[tuple[tuple[int, int], np.ndarray, np.ndarray]]],
        epoch: int,
        start_step: int = 0,
        is_train: bool = True,
        include_meta: bool = False,
    ) -> Iterator[tuple[list[tuple[int, int, float]], Iterator[tuple]]]:
        """Stream grouped microbatches ONE at a time so GPU input VRAM stays O(1) microbatch."""
        flat_specs: list[tuple[tuple[int, int], np.ndarray, np.ndarray]] = []
        group_meta: list[list[tuple[int, int, float]]] = []
        flat_seeds: list[int] = []
        for step_idx, group in enumerate(step_plan, start_step):
            meta_list: list[tuple[int, int, float]] = []
            for micro_idx, spec in enumerate(group):
                (c_val, h_val), ids, valid_mask = spec
                b_n = int(len(ids))
                tot_tok = b_n * int(c_val) * int(h_val)
                valid_ex = float(valid_mask.sum())
                masked_tok = valid_ex * float(self.masked_channels_per_step(int(c_val)) * int(h_val))
                meta_list.append((b_n, tot_tok, masked_tok))
                flat_specs.append(spec)
                flat_seeds.append(42 + self.rank * 10000000 + epoch * 1000000 + step_idx * 1024 + micro_idx)
            group_meta.append(meta_list)

        gen = self.batches(
            flat_specs, epoch, start_step=0, is_train=is_train, include_meta=include_meta, custom_seeds=flat_seeds
        )
        try:
            for meta_list in group_meta:
                gsz = len(meta_list)

                def _stream_group(n: int = gsz):
                    for _ in range(n):
                        yield next(gen)

                yield meta_list, _stream_group()
        finally:
            gen.close()
