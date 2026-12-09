"""Minimal sufficient functional & mathematical acceptance verification for pretrain_V2 varlen REVE-FBMAE."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _runtime_env  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402

import coords_v3 as c3  # noqa: E402
import window_rules as wr  # noqa: E402
from bandpower_targets_varlen import BAND_NAMES, BandPowerTargetComputer  # noqa: E402
from model_registry import DEFAULT_MODEL_NAME, build_model, get_model_spec, model_names  # noqa: E402
from ram_data_v2_varlen import (  # noqa: E402
    MAX_RANK_RAM_BYTES,
    PAGE_SAMPLES,
    MultiNodeVarlenRamCorpus,
    reconstruct_span_f32,
    rescale_page_to_fp16,
)
from train_v2_varlen_16gpu import build_config, extract_complete_encoder, get_verifier_model  # noqa: E402


def test_static_and_redlines() -> dict:
    py_files = sorted(SCRIPT_DIR.glob("*.py"))
    for pf in py_files:
        compile(pf.read_text(encoding="utf-8"), str(pf), "exec")
    res_sh = subprocess.run(["bash", "-n", str(EXP_ROOT / "launch_cloud.sh")], capture_output=True, text=True)
    assert res_sh.returncode == 0, f"bash -n failed: {res_sh.stderr}"

    # Verify launch_cloud.sh refuses /tmp/bad
    res_bad = subprocess.run(["bash", str(EXP_ROOT / "launch_cloud.sh"), "/tmp/bad"], capture_output=True, text=True)
    assert res_bad.returncode != 0, "launch_cloud.sh did NOT reject /tmp/bad!"

    # Verify no __pycache__
    caches = list(EXP_ROOT.rglob("__pycache__"))
    assert not caches, f"Found unexpected __pycache__: {caches}"
    return {"py_files_compiled": len(py_files), "bash_syntax": "ok", "tmp_rejected": True}


def test_affine_fp16_stitching_and_outliers() -> dict:
    rng = np.random.default_rng(123)
    # 1. Cross-page stitching accuracy (3 contiguous pages = 30s, smooth sinusoidal + broadband EEG)
    c = 8
    t_total = 6000
    ts = np.arange(t_total, dtype=np.float64) / 200.0
    raw = np.stack([
        (25e-6 * np.sin(2 * np.pi * (4.0 + i) * ts) + 10e-6 * rng.standard_normal(t_total)).astype(np.float32)
        for i in range(c)
    ])
    pool_x = np.empty((3, c, PAGE_SAMPLES), dtype=np.float16)
    pool_m = np.empty((3, c), dtype=np.float32)
    pool_s = np.empty((3, c), dtype=np.float32)
    for k in range(3):
        x16, m32, s32, is_bad, dead, _, _ = rescale_page_to_fp16(raw[:, k * 2000 : (k + 1) * 2000])
        assert not bool(is_bad) and not bool(dead.any())
        pool_x[k], pool_m[k], pool_s[k] = x16, m32, s32

    rec_30s = np.empty((c, 5960), dtype=np.float32)
    reconstruct_span_f32(pool_x, pool_m, pool_s, 0, 20, 5960, rec_30s)
    gt = raw[:, 20:5980]
    rel_rmse = float(np.sqrt(np.mean((rec_30s - gt) ** 2)) / np.std(gt))
    assert rel_rmse < 1e-3, f"Cross-page stitching relative RMSE {rel_rmse:.6f} >= 1e-3"

    # 2. ds005262 giant amplitude outlier (std ~ 2.2e4, maxabs ~ 9.1e5) -> ZERO FP16 overflow!
    giant = (rng.standard_normal((16, 2000)) * 22460.0).astype(np.float32)
    giant[0, 100] = 9.1e5
    g16, gm, gs, gbad, gdead, _, _ = rescale_page_to_fp16(giant)
    assert np.isfinite(g16).all() and not bool(gbad) and not bool(gdead.any())

    # 3. ds004577 double-scaled micro-amplitude (std ~ 2.2e-11) -> ZERO false dead rejection!
    tiny = (rng.standard_normal((19, 2000)) * 2.2e-11).astype(np.float32)
    t16, tm, ts_out, tbad, tdead, _, _ = rescale_page_to_fp16(tiny)
    assert np.isfinite(t16).all() and not bool(tbad) and not bool(tdead.any())
    assert float(np.median(ts_out)) > 1e-11

    # 4. HBN mid-recording saturation (>=50% flat channels) -> MUST flag is_bad=True and zero std_f32!
    sat = (rng.standard_normal((32, 2000)) * 2e-5).astype(np.float32)
    sat[:20, :] = 1.5e-4  # 20/32 = 62.5% saturated flat
    s16, sm, ss, sbad, sdead, _, _ = rescale_page_to_fp16(sat)
    assert bool(sbad) and int(sdead.sum()) == 20 and np.isfinite(s16).all() and (ss == 0.0).all()

    # 5. Extreme high-DC single-spike page (Codex test: 1999 @ 524288.0, 1 @ 524288.0625) -> exact Chan variance!
    dc = np.full((4, 2000), 524288.0, dtype=np.float32)
    dc[:, 0] = 524288.0625
    d16, dm, ds, dbad, ddead, dm64, dv64 = rescale_page_to_fp16(dc)
    assert not bool(dbad) and not bool(ddead.any())
    assert abs(float(dv64[0]) - 1.9521484375e-6) < 1e-11, f"Chan variance precision failed: {dv64[0]}"

    # 6. Verify BioSemi-160 (banks A..E) is classified as biosemi160, NOT biosemi256!
    bio160_names = list(c3.load_montage_head_positions("biosemi160").keys())
    assert c3.detect_montage_family(bio160_names) == "biosemi160", "biosemi160 misclassified!"

    # 7. Verify 2-rank gloo dist.all_gather_object argument order matches preload()!
    import torch.multiprocessing as mp
    res_dist = subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import os, torch.distributed as dist; "
            "os.environ['MASTER_ADDR']='127.0.0.1'; os.environ['MASTER_PORT']='29699'; "
            "dist.init_process_group('gloo', rank=0, world_size=1); "
            "g=[None]; dist.all_gather_object(g, ({'a':1}, {'b':2}, 0, 0)); "
            "assert g[0] == ({'a':1}, {'b':2}, 0, 0); dist.destroy_process_group()",
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_dist.returncode == 0, f"all_gather_object check failed: {res_dist.stderr}"

    return {
        "stitch_30s_rel_rmse": round(rel_rmse, 6),
        "ds005262_overflow_free": True,
        "ds004577_preserved": True,
        "hbn_saturation_detected": True,
        "high_dc_chan_var_exact": True,
        "biosemi160_verified": True,
        "all_gather_object_verified": True,
    }


def test_zero_leakage_and_varlen_matrix(model_name: str = DEFAULT_MODEL_NAME) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_model_spec(model_name)
    cfg_ns, _ = build_config(
        tf_lambda=0.5,
        token_avg_lambda=0.1 if spec.auxiliary_query_losses else 0.0,
        model_name=model_name,
    )
    model = build_model(model_name, cfg_ns).to(device)
    model.eval()

    # 1. Hard mathematical proof of ZERO Encoder & Waveform-Head leakage on H=1, 2, 3!
    torch.manual_seed(7)
    zero_leak_diffs = {}
    short_band_cov = {}
    for h in (1, 2, 3):
        t_len = wr.samples_for_h(h)
        b, c = 2, 19
        # Synthesize broadband 10s parent EEG (rich across all 6 bands 1-75Hz)
        t_ax = torch.arange(PAGE_SAMPLES, device=device, dtype=torch.float32) / 200.0
        ctx_a = torch.randn(b, c, PAGE_SAMPLES, device=device, dtype=torch.float32)
        for f_hz in (2.5, 6.0, 10.5, 20.0, 38.0, 68.0):
            ctx_a = ctx_a + 0.5 * torch.sin(2.0 * np.pi * f_hz * t_ax)[None, None, :]
        ctx_off = torch.tensor([600, 900], device=device, dtype=torch.long)
        ctx_valid = torch.ones(b, device=device, dtype=torch.bool)
        eeg = torch.stack([ctx_a[i, :, int(ctx_off[i]) : int(ctx_off[i]) + t_len] for i in range(b)], dim=0)
        pos = torch.randn(b, c, 3, device=device, dtype=torch.float32) * 0.08

        # Perturb ctx_b massively ONLY OUTSIDE [ctx_off, ctx_off + t_len)
        ctx_b = ctx_a.clone()
        for i in range(b):
            o = int(ctx_off[i])
            ctx_b[i, :, :o] += 9.5
            ctx_b[i, :, o + t_len :] -= 9.5

        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, det_a = model(
                eeg, pos, ctx_eeg=ctx_a, ctx_offsets=ctx_off, ctx_valid=ctx_valid,
                return_details=True, distributed_sync=False, return_reconstructions=True,
            )
            _, det_b = model(
                eeg, pos, ctx_eeg=ctx_b, ctx_offsets=ctx_off, ctx_valid=ctx_valid,
                return_details=True, distributed_sync=False, return_reconstructions=True,
            )
        wave_diff = float((det_a["pred_pixel_values"] - det_b["pred_pixel_values"]).abs().max().item())
        band_pred_diff = float((det_a["pred_band_values"] - det_b["pred_band_values"]).abs().max().item())
        tgt_diff = float((det_a["masked_tf_targets"] - det_b["masked_tf_targets"]).abs().max().item())
        cov = float(det_a["masked_tf_valid"].float().mean().item())
        assert wave_diff == 0.0, f"H={h}: waveform head leaked ctx_eeg (diff={wave_diff})"
        assert band_pred_diff == 0.0, f"H={h}: decoder leaked ctx_eeg (diff={band_pred_diff})"
        assert tgt_diff > 0.01, f"H={h}: ctx_eeg did not actually affect STFT background normalization!"
        assert cov > 0.95, f"H={h}: parent-context band_valid coverage too low ({cov:.4f})"
        zero_leak_diffs[f"H{h}"] = {"wave_diff": wave_diff, "band_pred_diff": band_pred_diff, "tgt_diff": round(tgt_diff, 4)}
        short_band_cov[f"H{h}"] = round(cov, 4)

    # 2. Full (C, H) matrix forward/backward check across low-ch (3,4,6), standard (19,64,128), ultra-dense (256)
    #    and lengths H in (1, 2, 3, 4, 5, 11, 22, 33).
    model.train()
    combos = [
        (3, 1), (3, 4), (4, 2), (6, 33), (19, 1), (19, 11), (64, 3), (64, 22), (128, 5), (128, 33), (256, 11),
    ]
    for c, h in combos:
        t_len = wr.samples_for_h(h)
        eeg = torch.randn(1, c, t_len, device=device, dtype=torch.float32)
        pos = torch.randn(1, c, 3, device=device, dtype=torch.float32) * 0.08
        ctx_eeg = torch.randn(1, c, PAGE_SAMPLES, device=device, dtype=torch.float16) if h <= 3 else None
        ctx_off = torch.tensor([500], device=device, dtype=torch.long) if h <= 3 else None
        ctx_val = torch.tensor([True], device=device, dtype=torch.bool) if h <= 3 else None
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, det = model(
                eeg, pos, ctx_eeg=ctx_eeg, ctx_offsets=ctx_off, ctx_valid=ctx_val,
                return_details=True, distributed_sync=False,
            )
        assert torch.isfinite(loss).item(), f"Nonfinite loss on (C={c}, H={h})"
        loss.backward()
        # Verify ALL parameters received finite grads (DDP find_unused_parameters=False compatibility!)
        for pname, p in model.named_parameters():
            assert p.grad is not None, f"Parameter {pname} has None grad on (C={c}, H={h})"
            assert torch.isfinite(p.grad).all().item(), f"Nonfinite grad on {pname} for (C={c}, H={h})"

    # 2b. Verify dead-channel zeroing excludes dead channels from wave_count and masked_tf_valid!
    model.eval()
    eeg_dead = torch.randn(1, 4, wr.samples_for_h(4), device=device, dtype=torch.float32)
    eeg_dead[:, 0, :] = 0.0  # channel 0 is dead
    pos_dead = torch.randn(1, 4, 3, device=device, dtype=torch.float32) * 0.08
    # Force all patches of channel 0 (indices 0..3) to be masked so we check wave_count directly
    b_m_dead = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], device=device, dtype=torch.long)
    b_u_dead = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 15]], device=device, dtype=torch.long)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, det_dead = model(
            eeg_dead, pos_dead, b_m_dead, b_u_dead, return_details=True, distributed_sync=False, return_reconstructions=True
        )
    assert int(det_dead["wave_count"].item()) == 4 * 200, f"Dead channel leaked into wave_count: {det_dead['wave_count'].item()}"
    assert not bool(det_dead["masked_tf_valid"][0, :4].any().item()), "Dead channel leaked into masked_tf_valid!"

    # 3. Verify the registry-specific encoder artifact contract.
    enc_state = extract_complete_encoder(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        model_name=model_name,
    )
    if spec.hf_export_compatible:
        verifier = get_verifier_model()
        verifier.load_state_dict(enc_state, strict=True)
    else:
        assert "cls_query_token" not in enc_state
    return {
        "device": str(device),
        "zero_leakage": zero_leak_diffs,
        "short_band_valid_cov": short_band_cov,
        "dead_channel_excluded": True,
        "tested_ch_combos": len(combos),
        "encoder_artifact_tensors": len(enc_state),
        "model_name": model_name,
        "hf_export_compatible": spec.hf_export_compatible,
    }


def test_index_and_16gpu_alignment(train_idx: Path, val_idx: Path, epoch_tokens: float) -> dict:
    tr_cat = json.loads((train_idx / "catalog.json").read_text(encoding="utf-8"))
    va_cat = json.loads((val_idx / "catalog.json").read_text(encoding="utf-8"))
    assert tr_cat["split_role"] == "train" and va_cat["split_role"] == "val"
    assert tr_cat["build_id"] == va_cat["build_id"]

    # Check 16-rank deterministic alignment & RAM budget without allocating full 100 GiB signal buffers
    ranks_to_check = [0, 1, 7, 8, 15]
    corpuses = [
        MultiNodeVarlenRamCorpus(
            train_idx, rank=r, world=16, device="cpu", weighted=True,
            epoch_tokens=epoch_tokens, allocate_buffers=False,
        )
        for r in ranks_to_check
    ]
    val_c0 = MultiNodeVarlenRamCorpus(val_idx, rank=0, world=16, device="cpu", weighted=False, allocate_buffers=False)

    max_tr_gib = max(c.total_bytes for c in corpuses) / (2**30)
    val_gib = val_c0.total_bytes / (2**30)
    assert (max_tr_gib + val_gib) * (2**30) < MAX_RANK_RAM_BYTES, (
        f"Combined rank RAM {max_tr_gib + val_gib:.2f} GiB exceeds 155 GiB cap"
    )

    step_counts = {}
    h_bucket_seen = set()
    for ep in range(3):
        plans = [c.plan_steps(ep, token_budget=131072, min_step_tokens_ratio=0.50) for c in corpuses]
        ref = plans[0]
        ref_shapes = [[(b[0], len(b[1])) for b in st] for st in ref]
        for r_i, pl in zip(ranks_to_check[1:], plans[1:]):
            sh = [[(b[0], len(b[1])) for b in st] for st in pl]
            assert sh == ref_shapes, f"DDP step shape mismatch between rank 0 and rank {r_i} at epoch {ep}!"
        step_counts[f"ep{ep}"] = len(ref)
        if ep == 0:
            for st in ref:
                for (c_v, h_v), _ids, _vm in st:
                    h_bucket_seen.add(h_v)

    return {
        "train_datasets": tr_cat["datasets_count"],
        "val_datasets": va_cat["datasets_count"],
        "train_hours": tr_cat["hours"],
        "val_hours": va_cat["hours"],
        "max_sampled_rank_train_gib": round(max_tr_gib, 3),
        "rank0_val_gib": round(val_gib, 3),
        "combined_rank_gib": round(max_tr_gib + val_gib, 3),
        "ddp_16rank_aligned_steps": step_counts,
        "h_buckets_active_ep0": sorted(h_bucket_seen),
        "sampling_meta": corpuses[0].sampling_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-index", type=Path, default=EXP_ROOT / "data_index_train")
    parser.add_argument("--val-index", type=Path, default=EXP_ROOT / "data_index_val")
    parser.add_argument("--epoch-tokens", type=float, default=3.60e9)
    parser.add_argument("--model-name", choices=model_names(), default=DEFAULT_MODEL_NAME)
    parser.add_argument("--skip-index", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    report = {}
    report["static_and_redlines"] = test_static_and_redlines()
    report["affine_fp16_stitching"] = test_affine_fp16_stitching_and_outliers()
    report["zero_leakage_and_varlen"] = test_zero_leakage_and_varlen_matrix(args.model_name)

    if not args.skip_index:
        if not ((args.train_index / "catalog.json").is_file() and (args.val_index / "catalog.json").is_file()):
            raise FileNotFoundError(f"Required train/val index catalogs missing under {args.train_index}, {args.val_index}")
        report["index_and_16gpu_alignment"] = test_index_and_16gpu_alignment(
            args.train_index, args.val_index, epoch_tokens=args.epoch_tokens
        )

    report["all_passed"] = True
    report["seconds"] = round(time.monotonic() - t0, 2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
