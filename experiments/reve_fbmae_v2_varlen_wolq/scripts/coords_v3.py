"""Unified Neuromag Head (meters) 3D electrode coordinate mapper for pretrain_V2 datasets.

Resolving all 186 published pretrain_V2 datasets onto REVE's exact Neuromag Head (meters) frame:
- Standard 10-05 / 10-20 / postfixed + spherical midpoints (cfc*, ccp*) + clinical aliases (T1/T2, T3-T6)
- Prefix/suffix cleaning (EEGstream EE225_, BrainVision RDA_, PSG_, EEG , -M1/-M2/-LE/-REF/-AVG)
- EGI GSN-HydroCel-32 / 65_1.0 / 129 / 257
- BioSemi-64 (official A1..B32 -> MNE biosemi64 order), BioSemi-128 (+10-05 hybrid for ds004000),
  BioSemi-160, BioSemi-256 (A1..H32, excluding standard 10-05 labels from bank detection)
- Hyperscanning split for ds007471 (*_R / *_L -> two independent 27-channel scalp recordings)
- Verified Combo-B measured table for bnci2014-002 (EEG1..EEG15)
- Strict geometric invariants: radius in [0.055, 0.175] m, min pair dist >= 0.002 m, 10-05 cosine >= 0.85/0.94
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import _runtime_env  # noqa: F401
import mne
import numpy as np

MIN_USABLE_CHANNELS = 3
MIN_RADIUS_M = 0.055
MAX_RADIUS_M = 0.175
MIN_PAIR_DIST_M = 0.002
MIN_RAW_COSINE_MEDIAN = 0.85
MIN_CENTERED_COSINE_MEDIAN = 0.94

# Verified Combo-B measured head coordinates for bnci2014-002 (EEG1..EEG15).
COMBOB_BNCI2014_002_INDEX = Path(
    os.environ.get(
        "REVE_COMBOB_BNCI2014_002_INDEX",
        Path(__file__).resolve().parent.parent / "metadata" / "eegdash_20261025__bnci2014_002.json",
    )
)

SPHERICAL_MIDPOINTS: Dict[str, Tuple[str, str]] = {
    "cfc7": ("ft7", "t7"),
    "cfc8": ("ft8", "t8"),
    "cfc5": ("fc5", "c5"),
    "cfc3": ("fc3", "c3"),
    "cfc1": ("fc1", "c1"),
    "cfc2": ("fc2", "c2"),
    "cfc4": ("fc4", "c4"),
    "cfc6": ("fc6", "c6"),
    "ccp7": ("t7", "tp7"),
    "ccp8": ("t8", "tp8"),
}

CHANNEL_ALIASES: Dict[str, str] = {
    "t3": "t7",
    "t4": "t8",
    "t5": "p7",
    "t6": "p8",
    "t1": "ft9",   # Silverman anterior temporal left
    "t2": "ft10",  # Silverman anterior temporal right
    "mastoid r": "m2",
    "mastoid l": "m1",
    "p03": "po3",
    "p07": "po7",
}

STRIP_PREFIXES: Tuple[str, ...] = (
    "eegstream ee225_",
    "brainvision rda_",
    "biosemicustom256:",
    "biosemicustom256_",
    "biosemi128_",
    "biosemi128:",
    "psg_",
    "eeg ",
    "eeg_",
)

STRIP_SUFFIXES: Tuple[str, ...] = (
    "-ref",
    "-le",
    "-re",
    "-avg",
    "-m1",
    "-m2",
    "-a1",
    "-a2",
    "_ref",
    "_le",
    "_re",
)

NON_SCALP_RE = re.compile(
    r"^(resp|respiración|ecg\d*|ekg\d*|eog\d*|heog\d*|veog\d*|heo\d*|veo\d*|emg\d*|exg\d*|"
    r"gsr|eda|temp|plet|ppg|trig|sti|status|misc|aux\d*|photo|photic|ibi|bursts|suppr|"
    r"pg1|pg2|sp1|sp2|vref|ep1|ep2|mynas|cz2|nz|tm|hb_\d+|\d+\+|eeg\s*(2[6-9]|3[0-2])|(2[6-9]|3[0-2]))$",
    re.IGNORECASE,
)

# Exact datasets excluded as non-scalp / non-EEG / single-channel modalities.
EXCLUDED_NON_SCALP_DATASETS = frozenset({
    "ds004015",  # cEEGrid behind-the-ear flex electrodes
    "ds004369",  # peri-ocular EOG (E29/E30/E68/E84)
    "ds004381",  # 4-5ch bipolar intraoperative (includes Erb R/L)
    "ds006126",  # 3ch hand muscle EMG (FDI_R, ADM_R, APB_R)
    "ds007895",  # 1ch Fz only (cannot perform spatial masking)
})


def clean_channel_name(raw_name: str) -> str:
    """Normalize raw electrode label by stripping device prefixes, reference suffixes, and aliases."""
    key = str(raw_name).strip().casefold()
    for pfx in STRIP_PREFIXES:
        if key.startswith(pfx):
            key = key[len(pfx):]
            break
    for sfx in STRIP_SUFFIXES:
        if key.endswith(sfx):
            key = key[: -len(sfx)]
            break
    key = key.strip()
    return CHANNEL_ALIASES.get(key, key)


@lru_cache(maxsize=32)
def load_montage_head_positions(kind: str) -> Dict[str, np.ndarray]:
    """Load an MNE standard montage transformed into Neuromag Head coordinates (meters)."""
    montage = mne.channels.make_standard_montage(kind)
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    out: Dict[str, np.ndarray] = {}
    for raw_name, xyz in montage.get_positions()["ch_pos"].items():
        vec = np.asarray(xyz, dtype=np.float32)
        if np.isfinite(vec).all() and float(np.linalg.norm(vec)) > 0.0:
            out[raw_name.strip().casefold()] = vec
    return out


@lru_cache(maxsize=1)
def load_standard_1005_positions() -> Dict[str, np.ndarray]:
    """Load standard 10-05 / 10-20 / postfixed Neuromag Head coordinates + spherical midpoints."""
    pos: Dict[str, np.ndarray] = {}
    for kind in ("standard_1005", "standard_1020", "standard_postfixed"):
        for raw_k, vec in load_montage_head_positions(kind).items():
            pos.setdefault(clean_channel_name(raw_k), vec)
    for target, (a, b) in SPHERICAL_MIDPOINTS.items():
        va, vb = pos[a], pos[b]
        ra, rb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        mid = va / ra + vb / rb
        mid = (mid / float(np.linalg.norm(mid)) * (0.5 * (ra + rb))).astype(np.float32)
        pos[target] = mid
    return pos


@lru_cache(maxsize=1)
def load_biosemi64_ab_positions() -> Dict[str, np.ndarray]:
    """Map official BioSemi-64 A1..A32 / B1..B32 labels to MNE biosemi64 Neuromag Head positions."""
    montage = mne.channels.make_standard_montage("biosemi64")
    montage.apply_trans(mne.channels.compute_native_head_t(montage))
    items = list(montage.get_positions()["ch_pos"].items())
    if len(items) != 64:
        raise RuntimeError(f"Expected 64 channels in MNE biosemi64, got {len(items)}")
    out: Dict[str, np.ndarray] = {}
    for idx, (nm, xyz) in enumerate(items):
        vec = np.asarray(xyz, dtype=np.float32)
        bank = "a" if idx < 32 else "b"
        num = (idx % 32) + 1
        out[f"{bank}{num}"] = vec
        out[nm.strip().casefold()] = vec
    return out


@lru_cache(maxsize=1)
def load_bnci2014_002_positions() -> Dict[str, np.ndarray]:
    """Load verified Neuromag Head positions for bnci2014-002 (EEG1..EEG15) from Combo-B index."""
    if not COMBOB_BNCI2014_002_INDEX.is_file():
        return {}
    meta = json.loads(COMBOB_BNCI2014_002_INDEX.read_text(encoding="utf-8"))
    lay = meta["layouts"][0]
    return {
        str(nm).strip().casefold(): np.asarray(pos, dtype=np.float32)
        for nm, pos in zip(lay["names"], lay["positions"])
    }


def prewarm_all_montages() -> None:
    """Pre-load all MNE montages on the main thread before launching worker thread pools."""
    load_standard_1005_positions()
    load_biosemi64_ab_positions()
    load_bnci2014_002_positions()
    for kind in (
        "GSN-HydroCel-32",
        "GSN-HydroCel-65_1.0",
        "GSN-HydroCel-129",
        "GSN-HydroCel-257",
        "biosemi128",
        "biosemi160",
        "biosemi256",
    ):
        load_montage_head_positions(kind)


def detect_montage_family(names: Sequence[str], dataset_id: str = "") -> str:
    """Detect whether an electrode tuple belongs to EGI HydroCel, BioSemi ABC, or standard 10-05."""
    cleaned = [clean_channel_name(n) for n in names]
    scalp = [c for c in cleaned if not NON_SCALP_RE.match(c)]
    if not scalp:
        return "standard_1005"

    # 1. EGI HydroCel (E1..E257 + optional Cz/ref)
    egi_nums = [int(m.group(1)) for c in scalp if (m := re.fullmatch(r"e(\d+)", c))]
    egi_cz = sum(1 for c in scalp if c in ("cz", "ref"))
    if len(egi_nums) >= 3 and (len(egi_nums) + egi_cz) >= max(3, int(0.8 * len(scalp))):
        mx = max(egi_nums)
        if mx <= 32 and len(scalp) <= 33:
            return "GSN-HydroCel-32"
        if mx <= 65 and len(scalp) <= 65:
            return "GSN-HydroCel-65_1.0"
        if mx <= 129 and len(scalp) <= 129:
            return "GSN-HydroCel-129"
        return "GSN-HydroCel-257"

    # 2. BioSemi ABC (A1..H32). Must see high bank numbers (>=10, e.g., A10..A32) so 10-05 names
    # like C3/F7/A1/A2 are never mistaken for BioSemi banks; exclude known 10-05 names when counting banks!
    std_pos = load_standard_1005_positions()
    pure_ab = [c for c in scalp if re.fullmatch(r"[a-h](?:[1-9]|[12][0-9]|3[0-2])", c) and c not in std_pos]
    all_ab = [c for c in scalp if re.fullmatch(r"[a-h](?:[1-9]|[12][0-9]|3[0-2])", c)]
    has_high_ab = any(re.fullmatch(r"[a-h](?:1[0-9]|2[0-9]|3[0-2])", c) for c in pure_ab)
    if has_high_ab and len(all_ab) >= max(16, int(0.5 * len(scalp))):
        # Determine highest bank letter strictly from non-10-05 ABC labels so 10-05 F7/F8 in hybrid caps
        # (e.g., ds004000 BioSemi-128 with partial 10-05 aliases) never misclassify as BioSemi-256.
        # biosemi160 uses banks A..E (5*32=160); biosemi256 uses banks A..H (8*32=256).
        banks = {c[0] for c in pure_ab}
        if (banks & {"f", "g", "h"}) or len(scalp) > 160:
            return "biosemi256"
        if ("e" in banks) or len(scalp) > 128:
            return "biosemi160"
        if (banks & {"c", "d"}) or len(scalp) > 64:
            return "biosemi128"
        return "biosemi64_ab"

    return "standard_1005"


def is_hyperscanning_split_tuple(dataset_id: str, names: Sequence[str]) -> bool:
    """Detect ds007471 dual-brain hyperscanning recordings (*_R and *_L subjects in one row)."""
    if dataset_id != "ds007471":
        return False
    r_cnt = sum(1 for n in names if str(n).strip().endswith("_R"))
    l_cnt = sum(1 for n in names if str(n).strip().endswith("_L"))
    return r_cnt >= MIN_USABLE_CHANNELS and l_cnt >= MIN_USABLE_CHANNELS


def resolve_single_brain_positions(
    dataset_id: str,
    names: Sequence[str],
    channel_mask: np.ndarray | Sequence[bool],
    raw_indices: Sequence[int] | None = None,
) -> Tuple[dict | None, str, List[str]]:
    """Resolve usable channels & Neuromag Head 3D coordinates (meters) for one brain.

    Returns:
      (layout_dict_or_None, family_name, unresolved_names)
      layout_dict has: raw_channel_count, channels (indices into raw row), positions ([C,3]), names ([C]).
    """
    n_len = len(names)
    idx_map = list(range(n_len)) if raw_indices is None else [int(i) for i in raw_indices]
    mask_arr = np.asarray(channel_mask, dtype=bool)
    std_pos = load_standard_1005_positions()

    # Special verified measured table for bnci2014-002 (EEG1..EEG15).
    if dataset_id == "bnci2014-002":
        bnci_pos = load_bnci2014_002_positions()
        if bnci_pos and any(str(n).strip().casefold() in bnci_pos for n in names):
            keep_raw, keep_pos, keep_names = [], [], []
            for local_i, (raw_n, orig_i) in enumerate(zip(names, idx_map)):
                if not mask_arr[local_i]:
                    continue
                key_n = str(raw_n).strip().casefold()
                if key_n in bnci_pos:
                    keep_raw.append(orig_i)
                    keep_pos.append(bnci_pos[key_n])
                    keep_names.append(str(raw_n).strip())
            if len(keep_raw) < MIN_USABLE_CHANNELS:
                return None, "bnci2014_002_measured", []
            lay = {
                "raw_channel_count": len(mask_arr) if raw_indices is None else max(idx_map) + 1,
                "channels": keep_raw,
                "positions": np.stack(keep_pos, axis=0).astype(np.float32).tolist(),
                "names": keep_names,
            }
            validate_layout(dataset_id, lay, "bnci2014_002_measured")
            return lay, "bnci2014_002_measured", []

    family = detect_montage_family(names, dataset_id=dataset_id)
    keep_raw: List[int] = []
    keep_pos: List[np.ndarray] = []
    keep_names: List[str] = []
    unresolved: List[str] = []

    if family.startswith("GSN-HydroCel"):
        cap_pos = load_montage_head_positions(family)
        ref_aliases = {"ref", "cz"}
        if "65" in family:
            ref_aliases.add("e65")
        elif "129" in family:
            ref_aliases.add("e129")
        elif "257" in family:
            ref_aliases.add("e257")
        for local_i, (raw_n, orig_i) in enumerate(zip(names, idx_map)):
            if not mask_arr[local_i]:
                continue
            raw_s = str(raw_n).strip()
            c = clean_channel_name(raw_s)
            if NON_SCALP_RE.match(raw_s) or (NON_SCALP_RE.match(c) and c not in ref_aliases):
                continue
            vec = cap_pos.get(c)
            if vec is None and c in ref_aliases:
                vec = cap_pos.get("cz")
            if vec is not None:
                keep_raw.append(orig_i)
                keep_pos.append(vec)
                keep_names.append(raw_s)
            else:
                unresolved.append(raw_s)
    elif family == "biosemi64_ab":
        cap_pos = load_biosemi64_ab_positions()
        for local_i, (raw_n, orig_i) in enumerate(zip(names, idx_map)):
            if not mask_arr[local_i]:
                continue
            raw_s = str(raw_n).strip()
            c = clean_channel_name(raw_s)
            if NON_SCALP_RE.match(raw_s) or NON_SCALP_RE.match(c):
                continue
            vec = cap_pos.get(c)
            if vec is not None:
                keep_raw.append(orig_i)
                keep_pos.append(vec)
                keep_names.append(raw_s)
            else:
                unresolved.append(raw_s)
    elif family.startswith("biosemi"):
        cap_pos = load_montage_head_positions(family)
        allow_std_fallback = family == "biosemi128"
        for local_i, (raw_n, orig_i) in enumerate(zip(names, idx_map)):
            if not mask_arr[local_i]:
                continue
            raw_s = str(raw_n).strip()
            c = clean_channel_name(raw_s)
            if NON_SCALP_RE.match(raw_s) or NON_SCALP_RE.match(c):
                continue
            vec = cap_pos.get(c)
            if vec is None and allow_std_fallback:
                vec = std_pos.get(c)
            if vec is not None:
                keep_raw.append(orig_i)
                keep_pos.append(vec)
                keep_names.append(raw_s)
            else:
                unresolved.append(raw_s)
    else:
        for local_i, (raw_n, orig_i) in enumerate(zip(names, idx_map)):
            if not mask_arr[local_i]:
                continue
            raw_s = str(raw_n).strip()
            c = clean_channel_name(raw_s)
            if NON_SCALP_RE.match(raw_s) or NON_SCALP_RE.match(c):
                continue
            vec = std_pos.get(c)
            if vec is not None:
                keep_raw.append(orig_i)
                keep_pos.append(vec)
                keep_names.append(raw_s)
            else:
                unresolved.append(raw_s)

    if len(keep_raw) < MIN_USABLE_CHANNELS:
        return None, family, unresolved

    # Deduplicate identical 3D positions if a dataset carries duplicate electrode labels (e.g., two Cz channels).
    xyz_all = np.stack(keep_pos, axis=0).astype(np.float32)
    dedup_raw, dedup_pos, dedup_names = [], [], []
    for raw_i, vec, nm in zip(keep_raw, xyz_all, keep_names):
        if dedup_pos:
            dists = np.linalg.norm(np.stack(dedup_pos, axis=0) - vec[None, :], axis=-1)
            if float(dists.min()) < MIN_PAIR_DIST_M:
                continue
        dedup_raw.append(raw_i)
        dedup_pos.append(vec)
        dedup_names.append(nm)

    if len(dedup_raw) < MIN_USABLE_CHANNELS:
        return None, family, unresolved

    lay = {
        "raw_channel_count": n_len if raw_indices is None else max(idx_map) + 1,
        "channels": dedup_raw,
        "positions": np.stack(dedup_pos, axis=0).astype(np.float32).tolist(),
        "names": dedup_names,
    }
    validate_layout(dataset_id, lay, family)
    return lay, family, unresolved


def resolve_row_layouts(
    dataset_id: str,
    names: Sequence[str],
    channel_mask: np.ndarray | Sequence[bool],
) -> List[Tuple[str, dict, str, List[str]]]:
    """Resolve one or two (for hyperscanning ds007471) verified layouts for a raw row.

    Returns list of `(brain_suffix, layout_dict, family, unresolved_names)`.
    `brain_suffix` is `""` for normal single-subject rows, or `"_R"` / `"_L"` for hyperscanning splits.
    """
    if dataset_id in EXCLUDED_NON_SCALP_DATASETS:
        return []
    mask_arr = np.asarray(channel_mask, dtype=bool)
    raw_total = len(names)

    if is_hyperscanning_split_tuple(dataset_id, names):
        out: List[Tuple[str, dict, str, List[str]]] = []
        for sfx in ("_R", "_L"):
            sub_idx = [i for i, n in enumerate(names) if str(n).strip().endswith(sfx)]
            sub_names = [str(names[i]).strip()[:-2] for i in sub_idx]
            sub_mask = mask_arr[sub_idx]
            lay, fam, unres = resolve_single_brain_positions(dataset_id, sub_names, sub_mask, raw_indices=sub_idx)
            if lay is not None:
                lay["raw_channel_count"] = raw_total
                out.append((sfx, lay, f"hyperscan_{fam}", unres))
        return out

    lay, fam, unres = resolve_single_brain_positions(dataset_id, names, mask_arr, raw_indices=None)
    if lay is None:
        return []
    lay["raw_channel_count"] = raw_total
    return [("", lay, fam, unres)]


def validate_layout(dataset: str, layout: dict, family: str) -> None:
    """Enforce strict 3D geometric invariants matching REVE / FBMAE-200Hz-3D."""
    channels = layout["channels"]
    names = layout["names"]
    xyz = np.asarray(layout["positions"], dtype=np.float32)

    if len(channels) < MIN_USABLE_CHANNELS:
        raise AssertionError(f"{dataset}: layout channels {len(channels)} < {MIN_USABLE_CHANNELS}")
    if xyz.shape != (len(channels), 3) or len(names) != len(channels):
        raise AssertionError(f"{dataset}: shape mismatch {xyz.shape} vs {len(channels)} channels")
    if not np.isfinite(xyz).all():
        raise AssertionError(f"{dataset}: non-finite 3D coordinates")

    norms = np.linalg.norm(xyz, axis=1)
    if (norms < MIN_RADIUS_M).any() or (norms > MAX_RADIUS_M).any():
        raise AssertionError(
            f"{dataset}: coordinate radius out of [{MIN_RADIUS_M}, {MAX_RADIUS_M}] m: "
            f"[{norms.min():.4f}, {norms.max():.4f}]"
        )

    diff = xyz[:, None, :] - xyz[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    if float(dmat.min()) < MIN_PAIR_DIST_M:
        raise AssertionError(f"{dataset}: duplicate/too-close electrode distance {dmat.min():.5f} m")

    if family == "standard_1005":
        std_pos = load_standard_1005_positions()
        pairs = [(vec, std_pos[clean_channel_name(nm)]) for nm, vec in zip(names, xyz) if clean_channel_name(nm) in std_pos]
        if len(pairs) >= 3:
            a_mat = np.stack([p[0] for p in pairs])
            b_mat = np.stack([p[1] for p in pairs])
            raw_cos = [
                float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))
                for a, b in zip(a_mat, b_mat)
            ]
            ac = a_mat - a_mat.mean(axis=0, keepdims=True)
            bc = b_mat - b_mat.mean(axis=0, keepdims=True)
            cen_cos = [
                float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b)))
                for a, b in zip(ac, bc)
                if np.linalg.norm(a) > 1e-4 and np.linalg.norm(b) > 1e-4
            ]
            med_raw = float(np.median(raw_cos))
            med_cen = float(np.median(cen_cos)) if cen_cos else med_raw
            if med_raw < MIN_RAW_COSINE_MEDIAN or med_cen < MIN_CENTERED_COSINE_MEDIAN:
                raise AssertionError(
                    f"{dataset}: cosine mismatch vs standard_1005: raw={med_raw:.3f}, centered={med_cen:.3f}"
                )
