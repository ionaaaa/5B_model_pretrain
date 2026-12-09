"""16-GPU (2x8xH20) DDP pretraining for REVE-FBMAE (22L+4L dual-head) on pretrain_V2 variable-length corpus.

Features:
  - Segment-intact 16-rank FP16 RAM preload with relative dead-channel QC & cross-page stitching
  - Event-driven variable-length (10 canonical H buckets: 1.0s-29.8s) + 70/30 event/multiscale context mix
  - Zero-leakage 10s parent-context 6-band FBMAE targets for short windows H in {1, 2, 3}
  - Plan-B 3-tier domain-capped power-law sampling (Clinical 28% / Sleep 12% / Public 60%, 3.60B tok/ep)
  - Inter-node RoCE RDMA bandwidth bench + bf16_compress_hook + async 7-float forward all_reduce hiding
  - Multi-shape fragmentation OOM preflight + 16-GPU GPUMonitor hard efficiency gate
  - Registry-selected model architecture + per-dataset AND per-length-bucket R2/PCC validation
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
HF_TEMPLATE_DIR = Path(
    os.environ.get("REVE_HF_TEMPLATE_DIR", EXP_ROOT / "upstream" / "hf" / "reve-base")
).resolve()

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _runtime_env  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

torch.serialization.set_crc32_options(False)

from bandpower_targets_varlen import BAND_DEFS, BAND_NAMES, NOTCH_EXCLUSIONS_HZ  # noqa: E402
from model_registry import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    build_model,
    get_model_spec,
    model_names,
)
from ram_data_v2_varlen import MAX_RANK_RAM_BYTES, PAGE_SAMPLES, MultiNodeVarlenRamCorpus, event  # noqa: E402
from val_metrics_varlen import (  # noqa: E402
    bandpower_per_example_moments,
    summarize_and_write_val_metrics,
    waveform_per_example_moments,
)
import window_rules as wr  # noqa: E402
from utils.stable_adamw import StableAdamW  # noqa: E402

CHECKPOINT_WRITER = ThreadPoolExecutor(max_workers=1)
CHECKPOINT_PENDING = None
VERIFIER_MODEL = None
RESUME_SCHEMA_VERSION = 5


def validate_output_dir(output: Path) -> Path:
    root = EXP_ROOT.resolve()
    out = _runtime_env.enforce_cfs_path(output, label="output", must_under_exp=True)
    if out == root or root not in out.parents:
        raise ValueError(f"Output directory must stay strictly inside {root}: {out}")
    rel = out.relative_to(root)
    top = rel.parts[0]
    if top in {"scripts", "review-stage", "index_generations"} or top.startswith("data_index") or any(
        p.startswith(".") for p in rel.parts
    ):
        raise ValueError(f"Refusing reserved or hidden directory inside output path: {out}")
    return out


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_namespace(v) for v in obj]
    return obj


def build_config(
    tf_lambda: float = 0.5,
    token_avg_lambda: float = 0.0,
    model_name: str = DEFAULT_MODEL_NAME,
) -> tuple[SimpleNamespace, dict]:
    model_spec = get_model_spec(model_name)
    cfg_dict = {
        "encoder": {
            "transformer": {
                "embed_dim": 512,
                "depth": 22,
                "heads": 8,
                "head_dim": 64,
                "mlp_dim_ratio": 2.66,
                "use_geglu": True,
            },
            "freqs": 4,
            "noise_ratio": 0.0025,
            "patch_size": 200,
            "patch_overlap": 20,
        },
        "decoder": {
            "transformer": {
                "embed_dim": 512,
                "depth": 4,
                "heads": 8,
                "head_dim": 64,
                "mlp_dim_ratio": 2.66,
                "use_geglu": True,
            },
            "masking": {"use_block": True, "ratio": 0.55},
        },
        "init": {
            "init_method": "full_megatron",
            "init_std": 0.02,
            "init_cutoff_factor": 3.0,
            "hidden_size": 512,
            "num_hidden_layers": 26,
            "init_cls": True,
        },
        "model_name": model_name,
        "token_avg": model_spec.auxiliary_query_losses,
        "token_avg_lambda": float(token_avg_lambda if model_spec.auxiliary_query_losses else 0.0),
        "tf_lambda": float(tf_lambda),
        "bands": [{"name": n, "low_hz": lo, "high_hz": hi} for n, lo, hi in BAND_DEFS],
        "notch_exclusions_hz": [list(pair) for pair in NOTCH_EXCLUSIONS_HZ],
    }
    return to_namespace(cfg_dict), cfg_dict


class NodeGPUMonitor:
    """Per-node 1s nvidia-smi monitor using monotonic timestamps (immune to inter-node clock skew)."""

    def __init__(self, output: Path, node_rank: int, local_world: int = 8) -> None:
        self.output = output
        self.node_rank = int(node_rank)
        self.local_world = int(local_world)
        self.lock = threading.Lock()
        self.samples: list[tuple[float, list[tuple[int, float, float, float]]]] = []
        self.stop_event = threading.Event()
        self.csv_path = output / f"gpu_node{self.node_rank}.csv"
        self.mirror_path = (output / "gpu.csv") if self.node_rank == 0 else None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self) -> None:
        mirror_f = self.mirror_path.open("a", buffering=1) if self.mirror_path is not None else None
        try:
            with self.csv_path.open("a", buffering=1) as f:
                while not self.stop_event.is_set():
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,utilization.gpu,power.draw,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    wall = time.time()
                    mono = time.monotonic()
                    rows = []
                    for line in result.stdout.splitlines():
                        try:
                            index, util, power, memory = [float(x.strip()) for x in line.split(",")]
                        except ValueError:
                            continue
                        rows.append((int(index), util, power, memory))
                        line_out = f"{wall:.3f},{int(index)},{util},{power},{memory}\n"
                        f.write(line_out)
                        if mirror_f is not None:
                            mirror_f.write(line_out)
                    if {r[0] for r in rows} == set(range(self.local_world)):
                        with self.lock:
                            self.samples.append((mono, sorted(rows)))
                    self.stop_event.wait(1.0)
        finally:
            if mirror_f is not None:
                mirror_f.close()

    def ready(self, mono_start: float) -> bool:
        with self.lock:
            picked = [(t, r) for t, r in self.samples if t >= mono_start]
        return len(picked) >= 100 and (picked[-1][0] - picked[0][0]) >= 120.0

    def summarize(self, mono_start: float, mono_end: float, enforce_gate: bool = True) -> dict:
        with self.lock:
            picked = [(t, r) for t, r in self.samples if mono_start <= t <= mono_end]
        span = (picked[-1][0] - picked[0][0]) if len(picked) >= 2 else 0.0
        if enforce_gate and (len(picked) < 100 or span < 120.0):
            return {
                "node_rank": self.node_rank,
                "passed": False,
                "reason": "Insufficient complete post-warmup samples",
                "samples": len(picked),
                "seconds": span,
                "gpus": [],
            }
        if not picked:
            return {
                "node_rank": self.node_rank,
                "passed": False,
                "reason": "No GPU samples captured",
                "samples": 0,
                "seconds": 0.0,
                "gpus": [],
            }
        data = np.asarray([r for _, r in picked], dtype=np.float64)
        rows = []
        for gpu in range(self.local_world):
            util, power, mem = data[:, gpu, 1], data[:, gpu, 2], data[:, gpu, 3]
            rows.append(
                {
                    "node_rank": self.node_rank,
                    "local_gpu": gpu,
                    "global_gpu": self.node_rank * self.local_world + gpu,
                    "utilization_mean": round(float(util.mean()), 2),
                    "utilization_p10": round(float(np.percentile(util, 10)), 2),
                    "power_mean_w": round(float(power.mean()), 2),
                    "power_p10_w": round(float(np.percentile(power, 10)), 2),
                    "memory_max_mib": round(float(mem.max()), 1),
                }
            )
        passed = all(
            r["utilization_mean"] > 90.0
            and r["utilization_p10"] >= 90.0
            and r["power_mean_w"] > 300.0
            and r["power_p10_w"] > 300.0
            for r in rows
        )
        return {
            "node_rank": self.node_rank,
            "passed": passed,
            "seconds": round(span, 2),
            "samples": len(picked),
            "gpus": rows,
        }

    def rolling(self, window_sec: float = 30.0) -> dict | None:
        cutoff = time.monotonic() - window_sec
        with self.lock:
            picked = [r for t, r in self.samples if t >= cutoff]
        if not picked:
            return None
        data = np.asarray(picked, dtype=np.float64)
        per_gpu_util = data[:, :, 1].mean(axis=0)
        per_gpu_pwr = data[:, :, 2].mean(axis=0)
        per_gpu_mem = data[:, :, 3].max(axis=0)
        return {
            "node_rank": self.node_rank,
            "util_min": round(float(per_gpu_util.min()), 1),
            "util_mean": round(float(per_gpu_util.mean()), 1),
            "power_min_w": round(float(per_gpu_pwr.min()), 1),
            "power_mean_w": round(float(per_gpu_pwr.mean()), 1),
            "mem_max_mib": round(float(per_gpu_mem.max()), 1),
        }


def benchmark_roce_allreduce(device: torch.device, rank: int, world: int, size_mb: int = 128, iters: int = 20) -> dict | None:
    """Measure inter-node 16-GPU bf16 AllReduce bandwidth before preloading."""
    numel = (size_mb * (2**20)) // 2
    buf = torch.ones(numel, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        dist.all_reduce(buf)
    torch.cuda.synchronize(device)
    dist.barrier()
    times = []
    for _ in range(iters):
        t0 = time.monotonic()
        dist.all_reduce(buf)
        torch.cuda.synchronize(device)
        times.append(time.monotonic() - t0)
    del buf
    torch.cuda.empty_cache()
    if rank != 0:
        return None
    med_s = float(np.median(times))
    bytes_total = float(numel * 2)
    algbw_gbps = (bytes_total / med_s) / 1e9
    busbw_gbps = algbw_gbps * (2.0 * (world - 1) / max(1, world))
    res = {
        "size_mib": size_mb,
        "iters": iters,
        "median_ms": round(med_s * 1000.0, 2),
        "algbw_gbps": round(algbw_gbps, 2),
        "busbw_gbps": round(busbw_gbps, 2),
    }
    event("roce_allreduce_bench", **res)
    return res


def make_optimizer(model: torch.nn.Module, lr: float) -> StableAdamW:
    return StableAdamW(model.parameters(), lr=lr, betas=(0.92, 0.999), weight_decay=0.01, eps=1e-9, return_norms=False)


def select_worst_realizable_buckets(
    corpus: MultiNodeVarlenRamCorpus,
    budget: int,
    validation: MultiNodeVarlenRamCorpus | None = None,
) -> list[tuple[int, int, int, int]]:
    """Select worst realizable (bs, c, h, num_masked) buckets across channel, length, and short-ctx extremes."""
    candidates = []
    corpora = [corpus] + ([validation] if validation is not None else [])
    for corp in corpora:
        lmax_map = corp.weighted_bucket_lmax(epoch=0) if corp.weighted else {}
        for (c, h), b in corp.buckets.items():
            eff_size = max(int(b["size"]), int(lmax_map.get((c, h), 0)), 1)
            bs = min(eff_size, corp.batch_size_for_bucket(c, h, budget))
            masked_per_step = MultiNodeVarlenRamCorpus.masked_channels_per_step(c)
            num_masked = h * masked_per_step
            num_visible = h * (c - masked_per_step)
            candidates.append((bs * num_visible, bs * c * h, c * h, bs, c, h, num_masked))

    if not candidates:
        return []

    picks = [
        max(candidates, key=lambda x: (x[0], x[1], x[2])),  # max visible tokens
        max(candidates, key=lambda x: (x[3] * x[6], x[1], x[2])),  # max masked tokens
        max(candidates, key=lambda x: (x[1], x[0], x[2])),  # max total tokens
        max(candidates, key=lambda x: (x[2], x[0], x[1])),  # max per-sample seq len C*H (e.g. 129x33 or 256x11)
        max(candidates, key=lambda x: (x[3] * x[4], x[0], x[1])),  # max STFT B*C overall
        max(candidates, key=lambda x: (x[4], x[2], x[1])),  # max C (256ch)
        max(candidates, key=lambda x: (x[5], x[2], x[1])),  # max H (33 = 29.8s)
    ]
    # Explicitly test worst short-window H<=3 bucket (allocates 10s parent ctx_eeg [B, C, 2000] + STFT).
    short_cands = [x for x in candidates if x[5] <= 3]
    if short_cands:
        picks.append(max(short_cands, key=lambda x: (x[3] * x[4], x[1], x[2])))
        h1_cands = [x for x in short_cands if x[5] == 1]
        if h1_cands:
            picks.append(max(h1_cands, key=lambda x: (x[3] * x[4], x[1], x[2])))

    # Worst bucket per channel tier (low-ch sleep/MI 3..8, clinical 16..24, 58..66, 120..132, 200..256).
    for lo, hi in ((3, 8), (16, 24), (58, 66), (120, 132), (200, 256)):
        tier = [x for x in candidates if lo <= x[4] <= hi]
        if tier:
            picks.append(max(tier, key=lambda x: (x[1], x[2], x[3])))

    seen = set()
    ordered = []
    for item in picks:
        spec = (item[3], item[4], item[5], item[6])
        if spec not in seen:
            seen.add(spec)
            ordered.append(spec)
    return ordered


def check_budget_fits_memory(
    raw_model: torch.nn.Module,
    corpus: MultiNodeVarlenRamCorpus,
    budget: int,
    lr: float,
    device: torch.device,
    validation: MultiNodeVarlenRamCorpus | None = None,
    initial_state: dict[str, torch.Tensor] | None = None,
    min_free_gib: float = 8.0,
) -> tuple[bool, float]:
    """Back-to-back multi-shape fragmentation OOM preflight WITHOUT clearing cache between buckets."""
    saved_init = (
        initial_state
        if initial_state is not None
        else {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    )
    picked = select_worst_realizable_buckets(corpus, budget, validation=validation)
    ok = 1
    peak_mib_local = 0.0
    opt = None
    ddp_bucket_reserve = None
    live_transfer_reserve = None
    try:
        opt = make_optimizer(raw_model, lr)
        for group in opt.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    opt._init_state(group, opt.state[p], p)
        ddp_bucket_reserve = torch.empty(128 * (2**20), dtype=torch.uint8, device=device)
        max_transfer_bytes = max(
            bs * c * wr.samples_for_h(h) * 8 + (bs * c * PAGE_SAMPLES * 4 if h <= 3 else 0)
            for bs, c, h, _ in picked
        )
        live_transfer_reserve = torch.empty(min(max_transfer_bytes, 1024 * (2**20)), dtype=torch.uint8, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        for bs, c, h, num_masked in picked:
            length = wr.samples_for_h(h)
            num_patches = c * h
            eeg = torch.randn(bs, c, length, device=device, dtype=torch.float32)
            pos = torch.zeros(bs, c, 3, device=device, dtype=torch.float32)
            perm = torch.arange(num_patches, device=device).unsqueeze(0).expand(bs, -1)
            b_m, b_u = perm[:, :num_masked].contiguous(), perm[:, num_masked:].contiguous()
            ctx_eeg = ctx_offsets = ctx_valid = None
            if h <= 3:
                ctx_eeg = torch.randn(bs, c, PAGE_SAMPLES, device=device, dtype=torch.float16)
                ctx_offsets = torch.full((bs,), max(0, (PAGE_SAMPLES - length) // 2), device=device, dtype=torch.long)
                ctx_valid = torch.ones(bs, device=device, dtype=torch.bool)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _details = raw_model(
                    eeg,
                    pos,
                    b_m,
                    b_u,
                    ctx_eeg=ctx_eeg,
                    ctx_offsets=ctx_offsets,
                    ctx_valid=ctx_valid,
                    return_details=True,
                    distributed_sync=False,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 5.0, foreach=True, error_if_nonfinite=False)
            opt.step()
            torch.cuda.synchronize(device)
            free_after, total_mem = torch.cuda.mem_get_info(device)
            reserved_after = torch.cuda.memory_reserved(device)
            peak_reserved = max(reserved_after, torch.cuda.max_memory_reserved(device))
            min_driver_free_at_peak = free_after + reserved_after - peak_reserved
            peak_mib_local = max(peak_mib_local, (total_mem - min_driver_free_at_peak) / (2**20))
            if min(min_driver_free_at_peak, free_after) < int(min_free_gib * (2**30)):
                ok = 0
            opt.zero_grad(set_to_none=True)
            del eeg, pos, perm, b_m, b_u, ctx_eeg, ctx_offsets, ctx_valid, loss, _details
            if not ok:
                break
    except torch.cuda.OutOfMemoryError:
        ok = 0
    finally:
        if opt is not None:
            del opt
        if ddp_bucket_reserve is not None:
            del ddp_bucket_reserve
        if live_transfer_reserve is not None:
            del live_transfer_reserve
        raw_model.zero_grad(set_to_none=True)
        raw_model.load_state_dict(saved_init)
        gc.collect()
        torch.cuda.empty_cache()

    flag = torch.tensor([ok], dtype=torch.int32, device=device)
    peak_t = torch.tensor([peak_mib_local], dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    return bool(flag.item()), float(peak_t.item())


def collect_used_subjects(corpus: MultiNodeVarlenRamCorpus) -> set[tuple[str, str]]:
    used: set[tuple[str, str]] = set()
    for spec, source in zip(corpus.catalog["sources"], corpus.sources):
        segs = np.load(corpus.index / spec["segs_file"])
        views = np.load(corpus.index / spec["views_file"])
        if not len(segs) or not len(views):
            continue
        used_segs = np.unique(views[:, 0])
        used_rids = np.unique(segs[used_segs, 3])
        records = source["records"]
        for rid in used_rids.tolist():
            rec = records[int(rid)]
            used.add((str(rec["dataset"]), str(rec["subject"])))
    return used


def check_sister_group_subject_overlap(
    train_subjects: set[tuple[str, str]],
    val_subjects: set[tuple[str, str]],
) -> int:
    rules_cfg = wr.load_rules_config()
    overlap = len(train_subjects & val_subjects)
    for _gname, members in rules_cfg.get("sister_subject_groups", {}).items():
        mset = set(members)
        tr_s = {s for d, s in train_subjects if d in mset}
        va_s = {s for d, s in val_subjects if d in mset}
        overlap += len(tr_s & va_s)
    return overlap


def train_step(
    model: torch.nn.Module,
    opt: StableAdamW,
    step_item,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Run one DDP optimizer step streaming 1+ variable-length microbatches (O(1) live GPU batch VRAM, zero sync)."""
    device = next(model.parameters()).device
    if isinstance(step_item, tuple) and len(step_item) == 2 and isinstance(step_item[0], list):
        micro_meta, micro_iter = step_item
        n_micro = len(micro_meta)
        if n_micro == 1:
            weights_t = None
        else:
            tok_cpu = torch.tensor([float(m[2]) for m in micro_meta], dtype=torch.float64)
            tok_t = tok_cpu.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else tok_cpu
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
            weights_t = (tok_t / tok_t.sum().clamp_min(1.0)).float()
    else:
        micro_batches = step_item if isinstance(step_item, list) else [step_item]
        n_micro = len(micro_batches)
        if n_micro == 1:
            weights_t = None
        else:
            local_toks = []
            for mb in micro_batches:
                x, _pos, masked, _u, sample_valid, _ce, _co, _cv = mb
                tok_per_ex = float(masked.shape[1])
                valid_ex_t = (
                    sample_valid.double().sum()
                    if sample_valid is not None
                    else torch.tensor(float(len(x)), dtype=torch.float64, device=device)
                )
                local_toks.append(valid_ex_t * tok_per_ex)
            tok_t = torch.stack(local_toks)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
            weights_t = (tok_t / tok_t.sum().clamp_min(1.0)).float()
        micro_iter = iter(micro_batches)

    opt.zero_grad(set_to_none=True)
    use_amp = device.type == "cuda"
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    any_nonfinite = torch.zeros((), dtype=torch.bool, device=device)
    agg_details: dict[str, torch.Tensor] | None = None

    for idx, batch in enumerate(micro_iter):
        x, pos, masked, unmasked, sample_valid, ctx_eeg, ctx_offsets, ctx_valid = batch
        w_m = 1.0 if weights_t is None else weights_t[idx]
        sync_ctx = (
            model.no_sync()
            if (idx < n_micro - 1 and hasattr(model, "no_sync"))
            else contextlib.nullcontext()
        )
        with sync_ctx:
            amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                loss_m, det_m = model(
                    x,
                    pos,
                    masked,
                    unmasked,
                    sample_valid=sample_valid,
                    ctx_eeg=ctx_eeg,
                    ctx_offsets=ctx_offsets,
                    ctx_valid=ctx_valid,
                    return_details=True,
                )
            (loss_m * w_m).backward()

        loss_det = loss_m.detach().float()
        any_nonfinite = any_nonfinite | (~torch.isfinite(loss_det))
        loss_acc = loss_acc + loss_det * w_m
        zero_metric = torch.zeros((), dtype=torch.float32, device=device)
        loss_cls_wave = det_m.get("loss_cls_wave", zero_metric).detach().float()
        loss_cls_band = det_m.get("loss_cls_band", zero_metric).detach().float()
        if agg_details is None:
            agg_details = {
                "loss_wave": det_m["loss_wave"].detach().float() * w_m,
                "loss_band": det_m["loss_band"].detach().float() * w_m,
                "loss_cls_wave": loss_cls_wave * w_m,
                "loss_cls_band": loss_cls_band * w_m,
                "wave_abs_sum": det_m["wave_abs_sum"].detach().double(),
                "wave_count": det_m["wave_count"].detach().double(),
                "band_sq_err": det_m["band_sq_err"].detach().double(),
                "band_valid_counts": det_m["band_valid_counts"].detach().double(),
                "possible_band_frames": det_m["possible_band_frames"].detach().double(),
            }
        else:
            agg_details["loss_wave"] = agg_details["loss_wave"] + det_m["loss_wave"].detach().float() * w_m
            agg_details["loss_band"] = agg_details["loss_band"] + det_m["loss_band"].detach().float() * w_m
            agg_details["loss_cls_wave"] = agg_details["loss_cls_wave"] + loss_cls_wave * w_m
            agg_details["loss_cls_band"] = agg_details["loss_cls_band"] + loss_cls_band * w_m
            agg_details["wave_abs_sum"] = agg_details["wave_abs_sum"] + det_m["wave_abs_sum"].detach().double()
            agg_details["wave_count"] = agg_details["wave_count"] + det_m["wave_count"].detach().double()
            agg_details["band_sq_err"] = agg_details["band_sq_err"] + det_m["band_sq_err"].detach().double()
            agg_details["band_valid_counts"] = agg_details["band_valid_counts"] + det_m["band_valid_counts"].detach().double()
            agg_details["possible_band_frames"] = agg_details["possible_band_frames"] + det_m["possible_band_frames"].detach().double()
        del batch, x, pos, masked, unmasked, sample_valid, ctx_eeg, ctx_offsets, ctx_valid, loss_m, det_m

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True, error_if_nonfinite=False)
    bad = (any_nonfinite | (~torch.isfinite(norm))).to(torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        raise FloatingPointError("Nonfinite training loss or gradient norm; optimizer update was not applied")
    opt.step()
    assert agg_details is not None
    return loss_acc, norm.detach(), agg_details


def gather_rolling_gpu_stats(
    monitor: NodeGPUMonitor | None,
    rank: int,
    local_rank: int,
    world: int,
) -> dict | None:
    local_stat = monitor.rolling(30.0) if (local_rank == 0 and monitor is not None) else None
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(local_stat, gathered, dst=0)
    if rank != 0:
        return None
    node_stats = [x for x in gathered if x is not None]
    if not node_stats:
        return None
    return {
        "nodes_reporting": len(node_stats),
        "util_min_pct": min(x["util_min"] for x in node_stats),
        "util_mean_pct": round(float(np.mean([x["util_mean"] for x in node_stats])), 1),
        "power_min_w": min(x["power_min_w"] for x in node_stats),
        "power_mean_w": round(float(np.mean([x["power_mean_w"] for x in node_stats])), 1),
        "mem_max_mib": max(x["mem_max_mib"] for x in node_stats),
    }


def log_step(
    phase: str,
    step: int,
    loss: torch.Tensor,
    norm: torch.Tensor,
    details: dict[str, torch.Tensor],
    begin: float,
    samples: int,
    tokens: int,
    lr: float,
    rank: int,
    local_rank: int,
    world: int,
    monitor: NodeGPUMonitor | None,
    data_waits_ms: list[float],
    step_times_ms: list[float],
) -> None:
    scalars = torch.stack(
        [
            loss.double(),
            norm.double(),
            details["loss_wave"].double(),
            details["loss_band"].double(),
            details["loss_cls_wave"].double(),
            details["loss_cls_band"].double(),
            details["wave_abs_sum"].double(),
            details["wave_count"].double(),
        ]
    )
    vec = torch.cat(
        [
            scalars,
            details["band_sq_err"].double(),
            details["band_valid_counts"].double(),
            details["possible_band_frames"].reshape(1).double(),
        ]
    )
    dist.all_reduce(vec)
    vals = vec.tolist()
    if not all(math.isfinite(v) for v in vals):
        raise FloatingPointError(f"Nonfinite {phase} metrics at step {step}: {vals}")

    gpu_roll = gather_rolling_gpu_stats(monitor, rank, local_rank, world)
    if rank == 0:
        w = float(world)
        elapsed = max(1e-6, time.monotonic() - begin)
        possible = vals[20]
        band_mse = {}
        band_cov = {}
        for i, name in enumerate(BAND_NAMES):
            cnt = vals[14 + i]
            band_mse[name] = round(vals[8 + i] / cnt, 6) if cnt > 0.0 else None
            band_cov[name] = round(cnt / possible, 6) if possible > 0.0 else 0.0
        wave_l1 = vals[6] / vals[7] if vals[7] > 0.0 else vals[2] / w
        supported = [v for v in band_mse.values() if v is not None]
        band_mse_mean = (sum(supported) / len(supported)) if supported else None
        event(
            "step",
            phase=phase,
            step=step,
            lr=lr,
            loss=vals[0] / w,
            gradient_norm=vals[1] / w,
            loss_wave=wave_l1,
            loss_band=band_mse_mean,
            loss_cls_wave=vals[4] / w,
            loss_cls_band=vals[5] / w,
            band_mse=band_mse,
            band_valid_coverage=band_cov,
            seconds=round(elapsed, 2),
            windows_per_second=round(samples / elapsed, 1),
            tokens_per_second=round(tokens / elapsed, 1),
            mean_step_ms=round(float(np.mean(step_times_ms)), 2) if step_times_ms else None,
            median_data_wait_ms=round(float(np.median(data_waits_ms)), 3) if data_waits_ms else None,
            p95_data_wait_ms=round(float(np.percentile(data_waits_ms, 95)), 3) if data_waits_ms else None,
            gpu_16=gpu_roll,
        )


def extract_complete_encoder(
    model_state: dict[str, torch.Tensor],
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, torch.Tensor]:
    spec = get_model_spec(model_name)
    encoder = {k.removeprefix("encoder."): v.contiguous() for k, v in model_state.items() if k.startswith("encoder.")}
    if spec.learnable_query:
        if "cls_query_token" not in model_state:
            raise KeyError(f"Model {model_name} is missing cls_query_token")
        encoder["cls_query_token"] = model_state["cls_query_token"].contiguous()
    elif "cls_query_token" in model_state:
        raise KeyError(f"Model {model_name} unexpectedly contains cls_query_token")
    if len(encoder) != spec.expected_encoder_tensors:
        raise AssertionError(
            f"Expected {spec.expected_encoder_tensors} encoder tensors for {model_name}, got {len(encoder)}"
        )
    for k, v in encoder.items():
        if not torch.isfinite(v).all().item():
            raise ValueError(f"Nonfinite tensor {k} in encoder export")
    return encoder


def get_verifier_model() -> torch.nn.Module:
    global VERIFIER_MODEL
    if VERIFIER_MODEL is None:
        pkg_name = "reve_hf_template_v2_varlen"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(HF_TEMPLATE_DIR)]
        sys.modules[pkg_name] = pkg

        cfg_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.configuration_reve", str(HF_TEMPLATE_DIR / "configuration_reve.py")
        )
        cfg_mod = importlib.util.module_from_spec(cfg_spec)
        sys.modules[cfg_spec.name] = cfg_mod
        cfg_spec.loader.exec_module(cfg_mod)

        mdl_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.modeling_reve", str(HF_TEMPLATE_DIR / "modeling_reve.py")
        )
        mdl_mod = importlib.util.module_from_spec(mdl_spec)
        sys.modules[mdl_spec.name] = mdl_mod
        mdl_spec.loader.exec_module(mdl_mod)

        raw_cfg = json.loads((HF_TEMPLATE_DIR / "config.json").read_text())
        VERIFIER_MODEL = mdl_mod.Reve(cfg_mod.ReveConfig(**raw_cfg))
    return VERIFIER_MODEL


def atomic_write_text(path: Path, text: str) -> None:
    pending = path.with_name(f"{path.stem}.pending{path.suffix}")
    pending.write_text(text, encoding="utf-8")
    os.replace(pending, path)


def atomic_torch_save(obj, path: Path) -> None:
    pending = path.with_name(f"{path.stem}.pending{path.suffix}")
    torch.save(obj, pending)
    os.replace(pending, path)


def export_hf_model_dir(
    target_dir: Path,
    encoder_state: dict[str, torch.Tensor],
    cfg_dict: dict,
    source_ckpt: str,
    epoch: int,
    step: int,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    verifier = get_verifier_model()
    verifier.load_state_dict(encoder_state, strict=True)

    for fname in ("configuration_reve.py", "modeling_reve.py"):
        dst = target_dir / fname
        pending = target_dir / f"{fname}.pending"
        shutil.copy2(HF_TEMPLATE_DIR / fname, pending)
        os.replace(pending, dst)

    pending_st = target_dir / "model.pending.safetensors"
    save_file({k: v.contiguous() for k, v in encoder_state.items()}, str(pending_st))
    os.replace(pending_st, target_dir / "model.safetensors")

    cfg_json = json.loads((HF_TEMPLATE_DIR / "config.json").read_text())
    cfg_json["source_encoder"] = source_ckpt
    cfg_json["pretraining_epoch"] = int(epoch)
    cfg_json["pooling_initialization"] = "trained cls_query_token from the same pretraining checkpoint"
    atomic_write_text(target_dir / "config.json", json.dumps(cfg_json, indent=2) + "\n")

    cls_t = encoder_state["cls_query_token"].float()
    provenance = {
        "source_encoder": source_ckpt,
        "pretraining_epoch": int(epoch),
        "global_step": int(step),
        "tensor_count": len(encoder_state),
        "model_name": cfg_dict["model_name"],
        "cls_query_token_shape": list(cls_t.shape),
        "cls_query_token_norm": float(cls_t.norm().item()),
        "cls_query_token_std": float(cls_t.std().item()),
        "pooling_initialization": cfg_json["pooling_initialization"],
        "corpus": "pretrain_V2_full_varlen_1s_to_30s",
        "h_buckets": list(wr.H_BUCKETS),
        "tf_lambda": cfg_dict["tf_lambda"],
        "token_avg_lambda": cfg_dict["token_avg_lambda"],
        "bands": cfg_dict["bands"],
        "notch_exclusions_hz": cfg_dict["notch_exclusions_hz"],
    }
    atomic_write_text(target_dir / "provenance.json", json.dumps(provenance, indent=2) + "\n")


def export_encoder_artifact_dir(
    target_dir: Path,
    encoder_state: dict[str, torch.Tensor],
    cfg_dict: dict,
    source_ckpt: str,
    epoch: int,
    step: int,
) -> None:
    """Export a self-describing encoder artifact when the old HF query contract does not apply."""
    spec = get_model_spec(cfg_dict["model_name"])
    if spec.hf_export_compatible:
        raise ValueError(f"{spec.name} should use export_hf_model_dir")
    target_dir.mkdir(parents=True, exist_ok=True)
    pending = target_dir / "encoder.pending.safetensors"
    save_file({k: v.contiguous() for k, v in encoder_state.items()}, str(pending))
    os.replace(pending, target_dir / "encoder.safetensors")
    provenance = {
        "artifact_format": "encoder_state_without_hf_query_compatibility",
        "model_name": spec.name,
        "display_name": spec.display_name,
        "source_encoder": source_ckpt,
        "pretraining_epoch": int(epoch),
        "global_step": int(step),
        "tensor_count": len(encoder_state),
        "learnable_query": False,
        "hf_export_compatible": False,
        "corpus": "pretrain_V2_full_varlen_1s_to_30s",
        "h_buckets": list(wr.H_BUCKETS),
        "tf_lambda": cfg_dict["tf_lambda"],
        "bands": cfg_dict["bands"],
        "notch_exclusions_hz": cfg_dict["notch_exclusions_hz"],
    }
    atomic_write_text(target_dir / "provenance.json", json.dumps(provenance, indent=2) + "\n")


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def sync_writer_health(rank: int, device: torch.device) -> None:
    global CHECKPOINT_PENDING
    ok = 1
    err_msg = ""
    if rank == 0 and CHECKPOINT_PENDING is not None:
        try:
            CHECKPOINT_PENDING.result()
        except Exception as exc:
            ok = 0
            err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            CHECKPOINT_PENDING = None
    flag = torch.tensor([ok], dtype=torch.int32, device=device)
    dist.broadcast(flag, 0)
    if flag.item() == 0:
        raise RuntimeError(f"Background checkpoint writer failed on rank 0: {err_msg}")


def write_checkpoint_bundle(
    payload: dict,
    encoder_state: dict[str, torch.Tensor],
    output: Path,
    cfg_dict: dict,
    periodic_save: bool,
    is_best: bool,
    best_validation_loss: float,
) -> None:
    epoch = int(payload["epoch"])
    step = int(payload["step"])
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_spec = get_model_spec(cfg_dict["model_name"])

    def export_artifact(path: Path, source_ckpt: Path) -> None:
        if model_spec.hf_export_compatible:
            export_hf_model_dir(path, encoder_state, cfg_dict, str(source_ckpt), epoch, step)
        else:
            export_encoder_artifact_dir(path, encoder_state, cfg_dict, str(source_ckpt), epoch, step)

    if periodic_save:
        ep_ckpt = ckpt_dir / f"checkpoint_epoch{epoch:03d}.pt"
        ep_enc = ckpt_dir / f"encoder_epoch{epoch:03d}.pth"
        artifact_group = "hf_exports" if model_spec.hf_export_compatible else "encoder_exports"
        ep_hf = output / artifact_group / f"epoch{epoch:03d}" / "model"
        atomic_torch_save(payload, ep_ckpt)
        atomic_torch_save(encoder_state, ep_enc)
        export_artifact(ep_hf, ep_ckpt)
        event(
            "periodic_complete_checkpoint",
            epoch=epoch,
            step=step,
            checkpoint=str(ep_ckpt),
            encoder=str(ep_enc),
            hf_dir=str(ep_hf),
            encoder_tensors=len(encoder_state),
        )

    if is_best:
        best_ckpt = output / "best.pt"
        best_enc = output / "encoder_best.pth"
        artifact_group = "hf_exports" if model_spec.hf_export_compatible else "encoder_exports"
        best_hf = output / artifact_group / "best" / "model"
        atomic_torch_save(payload, best_ckpt)
        atomic_torch_save(encoder_state, best_enc)
        export_artifact(best_hf, best_ckpt)
        event("best_checkpoint", epoch=epoch, validation_loss=best_validation_loss, path=str(best_ckpt))

    atomic_torch_save(encoder_state, output / "encoder.pth")
    atomic_torch_save(payload, output / "last.pt")
    event("checkpoint", epoch=epoch, next_batch=payload["next_batch"], step=step, path=str(output / "last.pt"))


def save_checkpoint(
    model: DDP,
    opt: StableAdamW,
    output: Path,
    epoch: int,
    next_batch: int,
    step: int,
    token_budget: int,
    rank: int,
    device: torch.device,
    cfg_dict: dict,
    save_every_epochs: int = 5,
    best_validation_loss: float = math.inf,
    best_epoch: int | None = None,
    best_step: int | None = None,
    is_best: bool = False,
    training_config: dict | None = None,
) -> None:
    global CHECKPOINT_PENDING
    sync_writer_health(rank, device)
    rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    all_rng = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(rng, all_rng, dst=0)

    snap_ok = 1
    err_msg = ""
    if rank == 0:
        try:
            model_state = cpu_copy(model.module.state_dict())
            model_name = str((training_config or {}).get("model_name", cfg_dict.get("model_name", DEFAULT_MODEL_NAME)))
            encoder_state = extract_complete_encoder(model_state, model_name=model_name)
            payload = {
                "model": model_state,
                "optimizer": cpu_copy(opt.state_dict()),
                "epoch": epoch,
                "next_batch": next_batch,
                "step": step,
                "token_budget": token_budget,
                "rng": all_rng,
                "config": cfg_dict,
                "best_validation_loss": best_validation_loss,
                "best_epoch": best_epoch,
                "best_step": best_step,
                "training_config": training_config,
            }
            training_epochs = int((training_config or {}).get("epochs", 0))
            periodic_save = (next_batch == 0) and (epoch % save_every_epochs == 0 or epoch == training_epochs)
            CHECKPOINT_PENDING = CHECKPOINT_WRITER.submit(
                write_checkpoint_bundle,
                payload,
                encoder_state,
                output,
                cfg_dict,
                periodic_save,
                is_best,
                best_validation_loss,
            )
        except Exception as exc:
            snap_ok = 0
            err_msg = f"{type(exc).__name__}: {exc}"
    flag = torch.tensor([snap_ok], dtype=torch.int32, device=device)
    dist.broadcast(flag, 0)
    if flag.item() == 0:
        raise RuntimeError(f"Checkpoint snapshot failed on rank 0: {err_msg}")


@torch.no_grad()
def validate(
    model: DDP,
    corpus: MultiNodeVarlenRamCorpus,
    token_budget: int,
    epoch: int,
    step: int,
    rank: int,
    output_dir: Path,
    compute_r2_pcc: bool = False,
) -> float:
    """Validate on held-out subjects; compute per-dataset AND per-length-bucket R2/PCC on periodic save epochs."""
    model.module.eval()
    device = corpus.device
    num_ds = corpus.num_datasets
    num_h = len(wr.H_BUCKETS)

    totals = torch.zeros(16, dtype=torch.float64, device=device)
    wave_stats = torch.zeros((num_ds, 10), dtype=torch.float64, device=device) if compute_r2_pcc else None
    band_stats = torch.zeros((num_ds, len(BAND_NAMES), 8), dtype=torch.float64, device=device) if compute_r2_pcc else None
    h_wave_stats = torch.zeros((num_h, 10), dtype=torch.float64, device=device) if compute_r2_pcc else None
    h_band_stats = torch.zeros((num_h, len(BAND_NAMES), 8), dtype=torch.float64, device=device) if compute_r2_pcc else None

    started = time.monotonic()
    with torch.random.fork_rng(devices=[device]):
        plan = corpus.plan(0, token_budget, pad=False)
        for batch in corpus.batches(plan, 0, is_train=False, include_meta=True):
            x, pos, masked, unmasked, ds_ids, valid_lens, ctx_eeg, ctx_offs, ctx_valid, h_idx = batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, details = model.module(
                    x,
                    pos,
                    masked,
                    unmasked,
                    sample_valid=None,
                    ctx_eeg=ctx_eeg,
                    ctx_offsets=ctx_offs,
                    ctx_valid=ctx_valid,
                    return_details=True,
                    distributed_sync=False,
                    return_reconstructions=compute_r2_pcc,
                )
            totals[0] += details["wave_abs_sum"].double()
            totals[1] += details["wave_count"].double()
            totals[2:8] += details["band_sq_err"].double()
            totals[8:14] += details["band_valid_counts"].double()
            totals[14] += details["possible_band_frames"].double()
            totals[15] += float(len(ds_ids))

            if compute_r2_pcc:
                w_mom = waveform_per_example_moments(
                    details["pred_pixel_values"],
                    details["masked_patches"],
                    valid_mask=details["masked_wave_valid"],
                )
                cov = torch.stack(
                    [
                        torch.ones(len(ds_ids), dtype=torch.float64, device=device),
                        valid_lens.double(),
                    ],
                    dim=1,
                )
                w_row = torch.cat([cov, w_mom], dim=1)
                wave_stats.index_add_(0, ds_ids, w_row)
                h_wave_stats[int(h_idx)] += w_row.sum(dim=0)

                b_mom = bandpower_per_example_moments(
                    details["pred_band_values"],
                    details["masked_tf_targets"],
                    details["masked_tf_valid"],
                )
                band_stats.index_add_(0, ds_ids, b_mom)
                h_band_stats[int(h_idx)] += b_mom.sum(dim=0)

    dist.all_reduce(totals)
    if compute_r2_pcc:
        dist.all_reduce(wave_stats)
        dist.all_reduce(band_stats)
        dist.all_reduce(h_wave_stats)
        dist.all_reduce(h_band_stats)

    vals = totals.tolist()
    wave_count = vals[1]
    if wave_count <= 0.0:
        raise RuntimeError("Validation produced zero masked waveform samples")
    val_wave_l1 = vals[0] / wave_count
    possible = vals[14]
    band_mse = {}
    band_cov = {}
    supported_mses = []
    for i, name in enumerate(BAND_NAMES):
        cnt = vals[8 + i]
        cov = (cnt / possible) if possible > 0.0 else 0.0
        band_cov[name] = round(cov, 6)
        if cnt > 0.0:
            mse = vals[2 + i] / cnt
            band_mse[name] = round(mse, 6)
            supported_mses.append(mse)
        else:
            band_mse[name] = None
    val_band_mse = (sum(supported_mses) / len(supported_mses)) if supported_mses else 0.0
    val_total_loss = val_wave_l1 + model.module.tf_lambda * val_band_mse
    if not (math.isfinite(val_total_loss) and math.isfinite(val_wave_l1) and math.isfinite(val_band_mse)):
        raise FloatingPointError(f"Nonfinite validation metrics at epoch {epoch}: {vals}")

    val_loss_dict = {
        "loss": val_total_loss,
        "wave_l1": val_wave_l1,
        "band_mse": val_band_mse if supported_mses else None,
        "band_mse_by_band": band_mse,
        "band_valid_coverage": band_cov,
    }
    r2_pcc_summary = None
    if compute_r2_pcc:
        if not (
            torch.isfinite(wave_stats).all().item()
            and torch.isfinite(band_stats).all().item()
            and torch.isfinite(h_wave_stats).all().item()
            and torch.isfinite(h_band_stats).all().item()
        ):
            raise FloatingPointError(f"Nonfinite validation R2/PCC statistics at epoch {epoch}")
        if rank == 0:
            r2_pcc_summary = summarize_and_write_val_metrics(
                output_dir=output_dir,
                epoch=epoch,
                step=step,
                dataset_names=corpus.dataset_names,
                wave_totals=wave_stats.cpu().numpy(),
                band_totals=band_stats.cpu().numpy(),
                val_loss_summary=val_loss_dict,
                h_wave_totals=h_wave_stats.cpu().numpy(),
                h_band_totals=h_band_stats.cpu().numpy(),
            )

    if rank == 0:
        payload = {
            "epoch": epoch,
            "step": step,
            "compute_r2_pcc": compute_r2_pcc,
            **val_loss_dict,
            "objective": "global_masked_wave_l1_plus_6band_balanced_mse_varlen_without_cls_aux",
            "views": int(round(vals[15])),
            "datasets": corpus.num_datasets,
            "seconds": round(time.monotonic() - started, 2),
        }
        if r2_pcc_summary is not None:
            payload["wave_r2_pooled"] = r2_pcc_summary["waveform"]["pooled"]["r2"]
            payload["wave_pcc_pooled"] = r2_pcc_summary["waveform"]["pooled"]["pcc"]
            payload["wave_r2_macro"] = r2_pcc_summary["waveform"]["macro"]["r2"]["mean"]
            payload["wave_pcc_macro"] = r2_pcc_summary["waveform"]["macro"]["pcc"]["mean"]
            payload["band_r2_balanced"] = r2_pcc_summary["bandpower"]["balanced_mean_r2"]
            payload["band_pcc_balanced"] = r2_pcc_summary["bandpower"]["balanced_mean_pcc"]
            payload["band_r2_macro"] = r2_pcc_summary["bandpower"]["macro"]["band_balanced_r2"]["mean"]
            payload["band_pcc_macro"] = r2_pcc_summary["bandpower"]["macro"]["band_balanced_pcc"]["mean"]
            payload["metrics_json"] = r2_pcc_summary["summary_json"]
            payload["metrics_csv"] = r2_pcc_summary["per_dataset_csv"]
            payload["metrics_h_csv"] = r2_pcc_summary["per_length_bucket_csv"]
        event("validation", **payload)

    model.module.train()
    return val_total_loss


def compute_lr(
    epoch: int,
    fraction: float,
    total_epochs: int,
    peak_lr: float,
    lr_schedule: str,
    warmup_epochs: float,
) -> float:
    if lr_schedule == "cyclic":
        if fraction < 0.1:
            return 1e-5 + (peak_lr - 1e-5) * fraction / 0.1
        if fraction < 0.9:
            return peak_lr
        return peak_lr + (1e-6 - peak_lr) * (fraction - 0.9) / 0.1
    progress = epoch + fraction
    if warmup_epochs > 0.0 and progress < warmup_epochs:
        return 1e-5 + (peak_lr - 1e-5) * progress / warmup_epochs
    decay = (progress - warmup_epochs) / max(1.0, float(total_epochs) - warmup_epochs)
    decay = min(1.0, max(0.0, decay))
    return 1e-6 + 0.5 * (peak_lr - 1e-6) * (1.0 + math.cos(math.pi * decay))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-name", choices=model_names(), default=DEFAULT_MODEL_NAME)
    p.add_argument("--index", type=Path, default=EXP_ROOT / "data_index_train")
    p.add_argument("--validation-index", type=Path, default=EXP_ROOT / "data_index_val")
    p.add_argument("--no-validation", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--save-every-epochs", type=int, default=5)
    p.add_argument("--token-budgets", type=int, nargs="+", default=[131072, 114688, 98304, 81920])
    p.add_argument("--mid-tok-budget-scale", type=float, default=0.85)
    p.add_argument("--high-tok-budget-scale", type=float, default=0.60)
    p.add_argument("--max-short-bc", type=int, default=32768)
    p.add_argument("--lr", type=float, default=8.5e-4)
    p.add_argument("--lr-schedule", choices=["cosine", "cyclic"], default="cosine")
    p.add_argument("--warmup-epochs", type=float, default=4.0)
    p.add_argument("--tf-lambda", type=float, default=0.5)
    p.add_argument("--token-avg-lambda", type=float, default=0.0)
    p.add_argument("--epoch-tokens", type=float, default=3.60e9)
    p.add_argument("--r-clinical", type=float, default=0.28)
    p.add_argument("--r-sleep", type=float, default=0.12)
    p.add_argument("--sample-alpha", type=float, default=0.65)
    p.add_argument("--max-rep", type=float, default=6.0)
    p.add_argument("--emd-cap", type=float, default=1.0)
    p.add_argument("--event-ratio", type=float, default=0.70)
    p.add_argument("--max-ev-rep", type=float, default=12.0)
    p.add_argument("--jitter-samples", type=int, default=20)
    p.add_argument("--io-workers", type=int, default=6)
    p.add_argument("--max-batch", type=int, default=4096)
    p.add_argument("--min-step-tokens-ratio", type=float, default=0.50)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--exclude-budgets", type=int, nargs="*", default=[])
    p.add_argument("--prefetch-workers", type=int, default=4)
    p.add_argument("--prefetch-depth", type=int, default=6)
    p.add_argument("--expected-world-size", type=int, default=16)
    p.add_argument("--disable-bf16-comm-hook", action="store_true")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()

    if args.grad_accum_steps < 1:
        raise ValueError(f"--grad-accum-steps must be >= 1, got {args.grad_accum_steps}")
    if args.expected_world_size != 16:
        raise ValueError(f"16-GPU trainer requires --expected-world-size=16, got {args.expected_world_size}")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 8))
    node_rank = rank // local_world

    if world != 16 or local_world != 8:
        raise ValueError(
            f"16-GPU trainer requires WORLD_SIZE=16 and LOCAL_WORLD_SIZE=8, got world={world}, local_world={local_world}"
        )

    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=3), device_id=device)

    args.output = validate_output_dir(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    monitor = NodeGPUMonitor(args.output, node_rank=node_rank, local_world=local_world) if local_rank == 0 else None
    seed_all(42 + rank)

    # 1. Startup 2-second inter-node RoCE RDMA AllReduce bandwidth probe.
    roce_bench = benchmark_roce_allreduce(device, rank, world)

    # 2. Construct deterministic 16-rank shards and verify combined RAM & zero subject overlap.
    corpus = MultiNodeVarlenRamCorpus(
        args.index,
        rank=rank,
        world=world,
        device=device,
        io_workers=args.io_workers,
        max_batch=args.max_batch,
        prefetch_workers=args.prefetch_workers,
        prefetch_depth=args.prefetch_depth,
        mid_tok_budget_scale=args.mid_tok_budget_scale,
        high_tok_budget_scale=args.high_tok_budget_scale,
        max_short_bc=args.max_short_bc,
        weighted=True,
        epoch_tokens=args.epoch_tokens,
        r_clinical=args.r_clinical,
        r_sleep=args.r_sleep,
        alpha=args.sample_alpha,
        max_rep=args.max_rep,
        emd_cap=args.emd_cap,
        event_ratio=args.event_ratio,
        max_ev_rep=args.max_ev_rep,
        jitter_samples=args.jitter_samples,
    )

    validation = None
    if not args.no_validation and args.validation_index is not None:
        validation = MultiNodeVarlenRamCorpus(
            args.validation_index,
            rank=rank,
            world=world,
            device=device,
            io_workers=args.io_workers,
            max_batch=args.max_batch,
            prefetch_workers=args.prefetch_workers,
            prefetch_depth=args.prefetch_depth,
            mid_tok_budget_scale=args.mid_tok_budget_scale,
            high_tok_budget_scale=args.high_tok_budget_scale,
            max_short_bc=args.max_short_bc,
            weighted=False,
            jitter_samples=0,
        )

    if corpus.catalog.get("split_role") != "train":
        raise ValueError(f"Expected train index split_role='train', got {corpus.catalog.get('split_role')!r}")
    if validation is not None:
        if validation.catalog.get("split_role") != "val":
            raise ValueError(f"Expected val index split_role='val', got {validation.catalog.get('split_role')!r}")
        if corpus.catalog.get("build_id") != validation.catalog.get("build_id"):
            raise ValueError(
                f"Train/val index build_id mismatch: train={corpus.catalog.get('build_id')!r} "
                f"vs val={validation.catalog.get('build_id')!r}"
            )

    combined_bytes = int(corpus.total_bytes) + int(validation.total_bytes if validation is not None else 0)
    combined_tensor = torch.tensor([combined_bytes], dtype=torch.int64, device=device)
    dist.all_reduce(combined_tensor, op=dist.ReduceOp.MAX)
    max_combined_bytes = int(combined_tensor.item())
    if max_combined_bytes > MAX_RANK_RAM_BYTES:
        raise MemoryError(
            f"Combined train+val rank shard ({max_combined_bytes / 2**30:.2f} GiB) exceeds 155 GiB hard cap"
        )

    if validation is not None:
        overlap_count = (
            check_sister_group_subject_overlap(collect_used_subjects(corpus), collect_used_subjects(validation))
            if rank == 0
            else 0
        )
        overlap_tensor = torch.tensor([overlap_count], dtype=torch.int64, device=device)
        dist.broadcast(overlap_tensor, 0)
        if int(overlap_tensor.item()) > 0:
            raise ValueError(f"Subject leakage detected: {int(overlap_tensor.item())} subjects overlap train/val")

    curr_bands = [{"name": n, "low_hz": lo, "high_hz": hi} for n, lo, hi in BAND_DEFS]
    curr_notches = [list(pair) for pair in NOTCH_EXCLUSIONS_HZ]
    model_spec = get_model_spec(args.model_name)
    cfg_ns, cfg_dict = build_config(
        tf_lambda=args.tf_lambda,
        token_avg_lambda=args.token_avg_lambda,
        model_name=args.model_name,
    )
    training_config = {
        "resume_schema_version": RESUME_SCHEMA_VERSION,
        "model_name": args.model_name,
        "model_display_name": model_spec.display_name,
        "world_size": world,
        "data_index": str(args.index.resolve()),
        "validation_index": str(args.validation_index.resolve()) if validation is not None else None,
        "train_build_id": corpus.catalog.get("build_id"),
        "val_build_id": validation.catalog.get("build_id") if validation is not None else None,
        "index_source_versions": [[s["id"], int(s["version"]), int(s["views"])] for s in corpus.catalog["sources"]],
        "validation_source_versions": (
            [[s["id"], int(s["version"]), int(s["views"])] for s in validation.catalog["sources"]]
            if validation is not None
            else None
        ),
        "h_buckets": list(wr.H_BUCKETS),
        "lr": float(args.lr),
        "lr_schedule": args.lr_schedule,
        "warmup_epochs": float(args.warmup_epochs),
        "epochs": int(args.epochs),
        "save_every_epochs": int(args.save_every_epochs),
        "tf_lambda": float(args.tf_lambda),
        "token_avg_lambda": float(cfg_dict["token_avg_lambda"]),
        "max_batch": int(args.max_batch),
        "mid_tok_budget_scale": float(args.mid_tok_budget_scale),
        "high_tok_budget_scale": float(args.high_tok_budget_scale),
        "max_short_bc": int(args.max_short_bc),
        "min_step_tokens_ratio": float(args.min_step_tokens_ratio),
        "grad_accum_steps": int(args.grad_accum_steps),
        "jitter_samples": int(args.jitter_samples),
        "bf16_comm_hook": not args.disable_bf16_comm_hook,
        "data_views": int(corpus.catalog["views"]),
        "bands": curr_bands,
        "notch_exclusions_hz": curr_notches,
        "seed": 42,
    }

    resume_state = None
    excluded_set = set(int(b) for b in (args.exclude_budgets or []))
    candidate_budgets = [int(b) for b in args.token_budgets if int(b) not in excluded_set]
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        req_keys = {"model", "optimizer", "epoch", "next_batch", "step", "token_budget", "rng", "training_config"}
        if not isinstance(resume_state, dict) or not req_keys.issubset(resume_state.keys()):
            raise ValueError(f"Resume checkpoint missing required keys: {sorted(req_keys - set(resume_state.keys()))}")
        saved_rng = resume_state["rng"]
        if not isinstance(saved_rng, list) or len(saved_rng) != world:
            raise ValueError(f"Resume checkpoint RNG length {len(saved_rng) if isinstance(saved_rng, list) else None} != {world}")
        saved_tcfg = resume_state["training_config"]
        if saved_tcfg.get("resume_schema_version") != RESUME_SCHEMA_VERSION:
            raise ValueError(f"Incompatible resume_schema_version={saved_tcfg.get('resume_schema_version')!r}")
        for key, expected_val in training_config.items():
            if json.loads(json.dumps(saved_tcfg.get(key))) != json.loads(json.dumps(expected_val)):
                raise ValueError(f"Resume training_config mismatch on {key!r}")
        candidate_budgets = [int(resume_state["token_budget"])]

    # 3. High-throughput segment-intact streaming preload into pageable FP16 CPU RAM + post-QC sync.
    corpus.preload()
    if validation is not None:
        validation.preload()

    training_config["sampling"] = corpus.sampling_meta
    if resume_state is not None:
        saved_samp = resume_state["training_config"].get("sampling")
        if json.loads(json.dumps(saved_samp)) != json.loads(json.dumps(corpus.sampling_meta)):
            raise ValueError("Resume post-QC sampling_meta mismatch")

    raw_model = build_model(args.model_name, cfg_ns).to(device)
    model = DDP(
        raw_model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=64,
    )
    if not args.disable_bf16_comm_hook and world > 1:
        model.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
    model.train()
    initial = {k: v.detach().cpu().clone() for k, v in model.module.state_dict().items()}

    if rank == 0:
        event(
            "model_ready",
            encoder_parameters=sum(p.numel() for p in model.module.encoder.parameters()),
            total_parameters=sum(p.numel() for p in model.parameters()),
            world_size=world,
            bf16_comm_hook=not args.disable_bf16_comm_hook,
            epochs=args.epochs,
            save_every_epochs=args.save_every_epochs,
            lr=args.lr,
            warmup_epochs=args.warmup_epochs,
            sampling=corpus.sampling_meta,
            train_datasets=corpus.num_datasets,
            train_views=corpus.catalog["views"],
            train_hours=corpus.catalog["hours"],
            val_datasets=validation.num_datasets if validation is not None else 0,
            val_views=validation.catalog["views"] if validation is not None else 0,
            val_hours=validation.catalog["hours"] if validation is not None else 0.0,
            max_combined_rank_gib=round(max_combined_bytes / (2**30), 3),
        )

    # 4. Back-to-back multi-shape fragmentation OOM precheck + 16-GPU real-training hard efficiency gate.
    selected = None
    gate_result = None
    for budget in candidate_budgets:
        model.module.load_state_dict(initial)
        seed_all(42 + rank)
        fits, peak_mib = check_budget_fits_memory(
            model.module,
            corpus,
            budget,
            args.lr,
            device,
            validation=validation,
            initial_state=initial,
            min_free_gib=8.0,
        )
        if not fits:
            if rank == 0:
                event("probe_skipped_oom", token_budget=budget, preflight_peak_mib=round(peak_mib, 1))
            continue

        model.module.load_state_dict(initial)
        seed_all(42 + rank)
        opt = make_optimizer(model, args.lr)
        if rank == 0:
            event("probe_start", token_budget=budget, preflight_peak_mib=round(peak_mib, 1))
        begin = time.monotonic()
        sample_count = 0
        token_count = 0
        local_mono_start: float | None = None
        waits: list[float] = []
        stimes: list[float] = []
        step = 0
        probe_epoch = 0
        done_probe = False
        while not done_probe:
            step_plan = corpus.plan_steps(
                probe_epoch,
                budget,
                min_step_tokens_ratio=args.min_step_tokens_ratio,
                grad_accum_steps=args.grad_accum_steps,
            )
            iterator = corpus.step_batches(step_plan, probe_epoch, is_train=True)
            try:
                t_wait0 = time.monotonic()
                for step_item in iterator:
                    step += 1
                    waits.append((time.monotonic() - t_wait0) * 1000.0)
                    t_step0 = time.monotonic()
                    micro_meta = step_item[0]
                    loss, norm, details = train_step(model, opt, step_item)
                    stimes.append((time.monotonic() - t_step0) * 1000.0)
                    sample_count += sum(m[0] for m in micro_meta) * world
                    token_count += sum(m[1] for m in micro_meta) * world
                    if step % 25 == 0:
                        log_step(
                            "probe", step, loss, norm, details, begin, sample_count, token_count,
                            args.lr, rank, local_rank, world, monitor, waits[-25:], stimes[-25:],
                        )
                    if step == 30:
                        torch.cuda.synchronize(device)
                        dist.barrier()
                        local_mono_start = time.monotonic()
                    local_ready = 1
                    if local_rank == 0 and monitor is not None:
                        local_ready = int(
                            local_mono_start is not None
                            and (time.monotonic() - local_mono_start) >= 126.0
                            and monitor.ready(local_mono_start)
                        )
                    ready_t = torch.tensor([local_ready], dtype=torch.int32, device=device)
                    dist.all_reduce(ready_t, op=dist.ReduceOp.MIN)
                    timeout_local = int(
                        step >= 4000
                        or (local_mono_start is not None and (time.monotonic() - local_mono_start) >= 240.0)
                    ) if rank == 0 else 0
                    timeout_t = torch.tensor([timeout_local], dtype=torch.int32, device=device)
                    dist.broadcast(timeout_t, 0)
                    if ready_t.item() == 1 or timeout_t.item() == 1:
                        done_probe = True
                        break
                    t_wait0 = time.monotonic()
            finally:
                iterator.close()
            probe_epoch += 1

        torch.cuda.synchronize(device)
        dist.barrier()
        local_mono_end = time.monotonic()
        node_gate = (
            monitor.summarize(local_mono_start or local_mono_end, local_mono_end, enforce_gate=True)
            if (local_rank == 0 and monitor is not None)
            else None
        )
        gathered_gates = [None] * world if rank == 0 else None
        dist.gather_object(node_gate, gathered_gates, dst=0)

        passed_flag = 0
        if rank == 0:
            node_results = sorted([g for g in gathered_gates if g is not None], key=lambda g: g["node_rank"])
            all_gpus = [gpu for nr in node_results for gpu in nr["gpus"]]
            gpu_ids = sorted(int(g["global_gpu"]) for g in all_gpus)
            all_passed = (
                len(node_results) == 2
                and len(all_gpus) == 16
                and gpu_ids == list(range(16))
                and all(nr["passed"] for nr in node_results)
            )
            gate_result = {
                "passed": all_passed,
                "token_budget": budget,
                "nodes": len(node_results),
                "total_gpus_verified": len(all_gpus),
                "seconds_min": min(nr["seconds"] for nr in node_results) if node_results else 0.0,
                "samples_min": min(nr["samples"] for nr in node_results) if node_results else 0,
                "gpus": all_gpus,
            }
            event("performance_gate", **gate_result)
            passed_flag = int(all_passed)

        passed_t = torch.tensor([passed_flag], dtype=torch.int32, device=device)
        dist.broadcast(passed_t, 0)
        del opt
        gc.collect()
        torch.cuda.empty_cache()
        if passed_t.item():
            selected = budget
            break

    if selected is None:
        raise RuntimeError("16-GPU efficiency gate failed across all candidate token budgets. Aborting.")

    # 5. Reset cleanly to initial weights so probe updates never affect epoch 0.
    model.module.load_state_dict(initial)
    del initial
    seed_all(42 + rank)
    opt = make_optimizer(model, args.lr)

    first_epoch = 0
    first_batch = 0
    global_step = 0
    best_validation_loss = math.inf
    best_epoch: int | None = None
    best_step: int | None = None

    if resume_state is not None:
        model.module.load_state_dict(resume_state["model"])
        opt.load_state_dict(resume_state["optimizer"])
        first_epoch = int(resume_state["epoch"])
        first_batch = int(resume_state["next_batch"])
        global_step = int(resume_state["step"])
        best_validation_loss = float(resume_state.get("best_validation_loss", math.inf))
        best_epoch = resume_state.get("best_epoch")
        best_step = resume_state.get("best_step")
        rng = resume_state["rng"][rank]
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        del resume_state

    if rank == 0:
        run = {
            "model": model_spec.display_name,
            "initialization": "random",
            "corpus_notice": (
                "Option 1A pure pretrain_V2 full pool (3D Neuromag Head mapped from channel names; "
                "5 non-scalp sets excluded; ds004324/ds006018/tusz-tueg deduplicated; 57 constant recordings dropped; "
                "includes tueg, HBN R1-R9, physionet-2018-sleep-arousal, ds004504, ds004579, bnci2015-004, tusz "
                "which overlap downstream benchmarks and must be disclosed in evaluation reports)."
            ),
            **training_config,
            "token_budget": selected,
            "io_workers": args.io_workers,
            "precision": "bf16_autocast_with_fp32_residuals",
            "ram_dtype": "affine_float16_with_per_page_fp32_mean_std",
            "normalization": "per recording and channel (float64 moments, 1e-15 floor); clip +/-15",
            "short_window_fbmae": "H in {1,2,3} uses no_grad 10s parent context STFT + local background Z-score (zero encoder leakage)",
            "data_hours": corpus.catalog["hours"],
            "validation_views": validation.catalog["views"] if validation is not None else 0,
            "validation_hours": validation.catalog["hours"] if validation is not None else 0.0,
            "post_qc_train_bad_pages": corpus.post_qc_dropped_pages,
            "post_qc_train_dropped_views": corpus.post_qc_dropped_views,
            "post_qc_val_bad_pages": validation.post_qc_dropped_pages if validation is not None else 0,
            "roce_allreduce_bench": roce_bench,
            "gate": gate_result,
            "started": time.time(),
            "steps_epoch0": corpus.steps(
                selected,
                epoch=0,
                min_step_tokens_ratio=args.min_step_tokens_ratio,
                grad_accum_steps=args.grad_accum_steps,
            ),
            "multipliers_cont_ev": {d: list(v) for d, v in (corpus.multipliers or {}).items()},
        }
        atomic_write_text(args.output / "run.json", json.dumps(run, indent=2, ensure_ascii=False) + "\n")
        event("formal_training_started", **run)

    # 6. Formal 50-epoch training loop.
    begin = time.monotonic()
    sample_count = 0
    token_count = 0
    for epoch in range(first_epoch, args.epochs):
        dist.barrier()
        ep_mono_start = time.monotonic()
        step_plan = corpus.plan_steps(
            epoch,
            selected,
            min_step_tokens_ratio=args.min_step_tokens_ratio,
            grad_accum_steps=args.grad_accum_steps,
        )
        steps = len(step_plan)
        offset = first_batch if epoch == first_epoch else 0
        waits = []
        stimes = []
        t_wait0 = time.monotonic()
        for batch_index, step_item in enumerate(
            corpus.step_batches(step_plan[offset:], epoch, start_step=offset, is_train=True), offset
        ):
            waits.append((time.monotonic() - t_wait0) * 1000.0)
            fraction = batch_index / max(1, steps - 1)
            lr = compute_lr(epoch, fraction, args.epochs, args.lr, args.lr_schedule, args.warmup_epochs)
            for group in opt.param_groups:
                group["lr"] = lr
            t_step0 = time.monotonic()
            micro_meta = step_item[0]
            loss, norm, details = train_step(model, opt, step_item)
            stimes.append((time.monotonic() - t_step0) * 1000.0)
            global_step += 1
            sample_count += sum(m[0] for m in micro_meta) * world
            token_count += sum(m[1] for m in micro_meta) * world
            if global_step % 50 == 0 or global_step == 1:
                log_step(
                    "train", global_step, loss, norm, details, begin, sample_count, token_count,
                    lr, rank, local_rank, world, monitor, waits[-50:], stimes[-50:],
                )
            t_wait0 = time.monotonic()

        torch.cuda.synchronize(device)
        dist.barrier()
        ep_mono_end = time.monotonic()

        # Emit full 16-GPU Epoch 1 health report right after Epoch 1 training completes!
        if epoch == 0:
            node_ep1 = (
                monitor.summarize(ep_mono_start, ep_mono_end, enforce_gate=False)
                if (local_rank == 0 and monitor is not None)
                else None
            )
            gathered_ep1 = [None] * world if rank == 0 else None
            dist.gather_object(node_ep1, gathered_ep1, dst=0)
            if rank == 0:
                nodes = sorted([g for g in gathered_ep1 if g is not None], key=lambda g: g["node_rank"])
                all_gpus = [gpu for nr in nodes for gpu in nr["gpus"]]
                gpu_ids = sorted(int(g["global_gpu"]) for g in all_gpus)
                report = {
                    "epoch": 1,
                    "steps": steps,
                    "train_seconds": round(ep_mono_end - ep_mono_start, 2),
                    "all_16_passed": (
                        len(nodes) == 2
                        and len(all_gpus) == 16
                        and gpu_ids == list(range(16))
                        and all(nr["passed"] for nr in nodes)
                    ),
                    "util_min_mean_pct": min(g["utilization_mean"] for g in all_gpus) if all_gpus else None,
                    "power_min_mean_w": min(g["power_mean_w"] for g in all_gpus) if all_gpus else None,
                    "mem_max_mib": max(g["memory_max_mib"] for g in all_gpus) if all_gpus else None,
                    "gpus": all_gpus,
                }
                atomic_write_text(args.output / "epoch1_health_report.json", json.dumps(report, indent=2) + "\n")
                event("epoch1_health_report", **report)

        epoch_num = epoch + 1
        is_periodic_save = (epoch_num % args.save_every_epochs == 0) or (epoch_num == args.epochs)

        is_best = False
        if validation is not None:
            val_loss = validate(
                model,
                validation,
                selected,
                epoch_num,
                global_step,
                rank,
                args.output,
                compute_r2_pcc=is_periodic_save,
            )
            if val_loss < best_validation_loss:
                best_validation_loss = val_loss
                best_epoch = epoch_num
                best_step = global_step
                is_best = True

        save_checkpoint(
            model,
            opt,
            args.output,
            epoch_num,
            0,
            global_step,
            selected,
            rank,
            device,
            cfg_dict,
            save_every_epochs=args.save_every_epochs,
            best_validation_loss=best_validation_loss,
            best_epoch=best_epoch,
            best_step=best_step,
            is_best=is_best,
            training_config=training_config,
        )
        if rank == 0:
            event("epoch_complete", epoch=epoch_num, step=global_step, periodic_save=is_periodic_save)

    sync_writer_health(rank, device)
    CHECKPOINT_WRITER.shutdown(wait=True)
    dist.barrier()
    if monitor is not None:
        monitor.stop_event.set()
    if rank == 0:
        event("training_complete", epochs=args.epochs, step=global_step)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
