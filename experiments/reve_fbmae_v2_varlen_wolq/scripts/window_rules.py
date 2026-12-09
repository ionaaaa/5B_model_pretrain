"""Three-tier variable-length window generation (Tier 1 curated, Tier 2 IEI/duration, Tier 3 multi-scale).

All output windows align strictly to the 10 canonical REVE patch buckets:
  H_BUCKETS = (1, 2, 3, 4, 5, 8, 11, 16, 22, 33)
  T(H) = 200 + 180 * (H - 1)  [200, 380, 560, 740, 920, 1460, 2000, 2900, 3980, 5960 samples @ 200Hz]

Zero padding, zero cross-discontinuity stitching, deterministic deduplication across 10s Lance rows.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

SFREQ = 200.0
PATCH_SIZE = 200
PATCH_STEP = 180

H_BUCKETS: Tuple[int, ...] = (1, 2, 3, 4, 5, 8, 11, 16, 22, 33)
H_TO_IDX: Dict[int, int] = {h: i for i, h in enumerate(H_BUCKETS)}
H_SAMPLE_LENS: Tuple[int, ...] = tuple(PATCH_SIZE + PATCH_STEP * (h - 1) for h in H_BUCKETS)
H_DURATIONS_SEC: Tuple[float, ...] = tuple(t / SFREQ for t in H_SAMPLE_LENS)

RULES_JSON_PATH = Path(__file__).resolve().parent / "dataset_window_rules.json"

META_MARKER_RE = re.compile(
    r"^(boundary|new\s*segment/?|discontinuity|unscored|warmup|warm\s*up|block_start|block_end|"
    r"impedance|pause|break|n/a|none|null|comment|sync|empty|\d+\.\d+)$",
    re.IGNORECASE,
)


def load_rules_config(path: Path = RULES_JSON_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def samples_for_h(h: int) -> int:
    return PATCH_SIZE + PATCH_STEP * (int(h) - 1)


def snap_duration_to_h(duration_sec: float, max_samples: int | None = None) -> int | None:
    """Map target duration (sec) to nearest canonical H bucket fitting inside max_samples."""
    d = float(duration_sec)
    if not math.isfinite(d) or d <= 0.0:
        return None
    # Clamp sub-1s events (e.g. 0.8s P300) up to 1.0s (H=1) and >30s events down to 29.8s (H=33).
    d_clamped = max(1.0, min(29.8, d))
    best_h = None
    best_err = float("inf")
    for h, t_len, d_b in zip(H_BUCKETS, H_SAMPLE_LENS, H_DURATIONS_SEC):
        if max_samples is not None and t_len > max_samples:
            continue
        err = abs(math.log(d_clamped) - math.log(d_b))
        if err < best_err:
            best_err = err
            best_h = h
    return best_h


def _nested_get(obj: dict, dotted_field: str):
    cur = obj
    for part in dotted_field.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_meta_marker(ev: dict) -> bool:
    src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
    for cand in (
        ev.get("trial_type"),
        src.get("trial_type"),
        src.get("description"),
        src.get("type"),
        src.get("value"),
        src.get("marker_type"),
    ):
        if cand is not None:
            s = str(cand).strip()
            if s and META_MARKER_RE.match(s):
                return True
    return False


def _fit_window_in_seg(start_s: int, h: int, seg_total_samples: int) -> Tuple[int, int] | None:
    """Validate and lightly clamp [start_s, start_s + T(H)) inside [0, seg_total_samples]."""
    t_len = samples_for_h(h)
    if t_len > seg_total_samples:
        # Step down to largest fitting canonical H if event slightly exceeds segment length.
        h_down = None
        for cand_h, cand_t in zip(H_BUCKETS, H_SAMPLE_LENS):
            if cand_t <= seg_total_samples:
                h_down = cand_h
        if h_down is None:
            return None
        h = h_down
        t_len = samples_for_h(h)
    # Allow tiny boundary shift (<= 0.25s = 50 samples) when event starts right at segment start/end.
    if start_s < 0:
        if start_s >= -50:
            start_s = 0
        else:
            return None
    if start_s + t_len > seg_total_samples:
        if start_s + t_len <= seg_total_samples + 50:
            start_s = max(0, seg_total_samples - t_len)
        else:
            return None
    return int(start_s), int(h)


def _tile_interval_into_seg(
    start_s: int,
    end_s: int,
    seg_total_samples: int,
    preferred_h: int = 33,
    stride_ratio: float = 1.0,
) -> List[Tuple[int, int]]:
    """Tile a long event interval [start_s, end_s) inside segment bounds without crossing edges."""
    s0 = max(0, int(start_s))
    s1 = min(int(seg_total_samples), int(end_s))
    span = s1 - s0
    if span < PATCH_SIZE:
        return []
    t_pref = samples_for_h(preferred_h)
    if span < t_pref:
        h = snap_duration_to_h(span / SFREQ, max_samples=span)
        if h is None:
            return []
        return [(s0, h)]
    step = max(PATCH_SIZE, int(round(t_pref * stride_ratio)))
    out: List[Tuple[int, int]] = []
    pos = s0
    while pos + t_pref <= s1:
        out.append((pos, preferred_h))
        pos += step
    # Cover trailing remainder if >= 50% of a bucket.
    rem = s1 - pos
    if rem >= PATCH_SIZE and (not out or (s1 - out[-1][0] - t_pref) >= PATCH_SIZE):
        h_rem = snap_duration_to_h(rem / SFREQ, max_samples=rem)
        if h_rem is not None:
            out.append((s1 - samples_for_h(h_rem), h_rem))
    return out


def extract_hbn_events(
    recording_id: str,
    raw_events: List[dict],
    seg_start_abs: int,
    seg_total_samples: int,
) -> List[Tuple[int, int]]:
    """HBN 10-task variable-length router matching verified doc rules."""
    rec_low = recording_id.lower()
    out: List[Tuple[int, int]] = []

    def get_val(ev: dict) -> str:
        src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
        v = src.get("value")
        if v is None:
            v = ev.get("trial_type") or src.get("trial_type") or ""
        return str(v).strip()

    # Deduplicate by (round(onset, 3), value)
    seen = set()
    evs = []
    for ev in raw_events:
        onset = ev.get("onset_seconds")
        if onset is None:
            continue
        val = get_val(ev)
        key = (round(float(onset), 3), val)
        if key in seen:
            continue
        seen.add(key)
        evs.append((float(onset), float(ev.get("duration_seconds") or 0.0), val))
    evs.sort(key=lambda x: x[0])

    if "restingstate" in rec_low:
        # Pair instructed_toOpenEyes (~20s -> H=22) and instructed_toCloseEyes (~40s -> H=33).
        markers = [(on, val) for on, _dur, val in evs if val in ("instructed_toOpenEyes", "instructed_toCloseEyes")]
        for idx, (on, val) in enumerate(markers):
            s0 = int(round(on * SFREQ)) - seg_start_abs
            nxt_on = markers[idx + 1][0] if idx + 1 < len(markers) else (seg_start_abs + seg_total_samples) / SFREQ
            s1 = int(round(nxt_on * SFREQ)) - seg_start_abs
            pref_h = 22 if val == "instructed_toOpenEyes" else 33
            out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=pref_h))
        return out

    if any(m in rec_low for m in ("despicableme", "diaryofawimpykid", "funwithfractals", "thepresent")):
        starts = [on for on, _dur, val in evs if val == "video_start"]
        stops = [on for on, _dur, val in evs if val == "video_stop"]
        if starts:
            for st in starts:
                cand_stops = [sp for sp in stops if sp > st]
                sp = cand_stops[0] if cand_stops else (seg_start_abs + seg_total_samples) / SFREQ
                s0 = int(round(st * SFREQ)) - seg_start_abs
                s1 = int(round(sp * SFREQ)) - seg_start_abs
                out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=11))
        return out

    if "surroundsupp" in rec_low:
        for on, dur, val in evs:
            if val == "stim_ON":
                d = dur if dur >= 0.8 else 2.4
                h = snap_duration_to_h(d, max_samples=seg_total_samples)
                if h is not None:
                    fit = _fit_window_in_seg(int(round(on * SFREQ)) - seg_start_abs, h, seg_total_samples)
                    if fit is not None:
                        out.append(fit)
        return out

    if "contrastchangedetection" in rec_low:
        for idx, (on, _dur, val) in enumerate(evs):
            if val in ("left_target", "right_target"):
                resp_on = None
                for on2, _dur2, val2 in evs[idx + 1 :]:
                    if val2 == "contrastTrial_start":
                        break
                    if val2 in ("left_buttonPress", "right_buttonPress") and on2 > on:
                        resp_on = on2
                        break
                if resp_on is not None and 0.2 <= (resp_on - on) <= 10.0:
                    h = snap_duration_to_h(resp_on - on, max_samples=seg_total_samples)
                    if h is not None:
                        fit = _fit_window_in_seg(int(round(on * SFREQ)) - seg_start_abs, h, seg_total_samples)
                        if fit is not None:
                            out.append(fit)
        return out

    if "seqlearning" in rec_low:
        for on, _dur, val in evs:
            if val.startswith("dot_no") and val.endswith("_ON"):
                # Typical dot duration ~0.59s -> anchor [-0.2, +0.8)s = 1.0s (H=1)
                fit = _fit_window_in_seg(int(round((on - 0.2) * SFREQ)) - seg_start_abs, 1, seg_total_samples)
                if fit is not None:
                    out.append(fit)
        return out

    if "symbolsearch" in rec_low:
        for on, _dur, val in evs:
            if val == "trialResponse":
                fit = _fit_window_in_seg(int(round((on - 0.8) * SFREQ)) - seg_start_abs, 1, seg_total_samples)
                if fit is not None:
                    out.append(fit)
        return out

    return out


def extract_tier1_events(
    dataset_id: str,
    recording_id: str,
    rule: dict,
    raw_events: List[dict],
    seg_start_abs: int,
    seg_total_samples: int,
) -> List[Tuple[int, int]]:
    """Apply declarative Tier 1 curated event rule on one continuous segment."""
    mode = rule["mode"]
    out: List[Tuple[int, int]] = []

    if mode == "p300_merge":
        # Merge consecutive source_sample pulses with identical (target_code, stimulus/flash_code) -> take first onset.
        sample_f = rule["sample_field"]
        code_fs = rule["code_fields"]
        dedup_map: Dict[Tuple[int, Tuple[str, ...]], float] = {}
        for ev in raw_events:
            on = ev.get("onset_seconds")
            ss = _nested_get(ev, sample_f)
            if on is None or ss is None:
                continue
            codes = tuple(str(_nested_get(ev, cf) or "") for cf in code_fs)
            try:
                ss_i = int(round(float(ss)))
            except Exception:
                continue
            dedup_map.setdefault((ss_i, codes), float(on))
        items = sorted(dedup_map.items(), key=lambda x: x[0][0])
        prev_ss = None
        prev_codes = None
        off_s = float(rule.get("offset_start_sec", -0.2))
        h = snap_duration_to_h(float(rule.get("duration_sec", 1.0)), max_samples=seg_total_samples) or 1
        for (ss_i, codes), on in items:
            if prev_ss is not None and ss_i == prev_ss + 1 and codes == prev_codes:
                prev_ss = ss_i
                continue
            prev_ss = ss_i
            prev_codes = codes
            fit = _fit_window_in_seg(int(round((on + off_s) * SFREQ)) - seg_start_abs, h, seg_total_samples)
            if fit is not None:
                out.append(fit)
        return out

    if mode == "physionet_sleep_arousal":
        # Extract 30s sleep stages (H=33) and 15s arousal intervals (H=16), ignoring 'unscored'.
        sleep_stage_re = re.compile(r"(?:^|[\s_/-])(w|wake|n1|n2|n3|rem|nonrem|stage\s*[1234w])(?:$|[\s_/-])", re.IGNORECASE)
        seen = set()
        for ev in raw_events:
            on = ev.get("onset_seconds")
            dur = float(ev.get("duration_seconds") or 0.0)
            tt = str(ev.get("trial_type") or _nested_get(ev, "source.trial_type") or "").strip().lower()
            if on is None or not tt or "unscored" in tt:
                continue
            key = (round(float(on), 2), round(dur, 2), tt)
            if key in seen:
                continue
            seen.add(key)
            s0 = int(round(float(on) * SFREQ)) - seg_start_abs
            if "arousal" in tt or "rera" in tt or "apnea" in tt or "hypopnea" in tt:
                # Center or tile 15s (H=16) around arousal onset/interval.
                s1 = int(round((float(on) + max(dur, 15.0)) * SFREQ)) - seg_start_abs
                if dur <= 16.0:
                    fit = _fit_window_in_seg(s0 - int(2.0 * SFREQ), 16, seg_total_samples)
                    if fit is None:
                        fit = _fit_window_in_seg(s0, 16, seg_total_samples)
                    if fit is not None:
                        out.append(fit)
                else:
                    out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=16))
            elif sleep_stage_re.search(tt):
                s1 = int(round((float(on) + max(dur, 29.8)) * SFREQ)) - seg_start_abs
                out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=33))
        return out

    if mode == "sleep_epoch_30s":
        field = rule["field"]
        valid = {str(v).strip().casefold() for v in rule["valid_values"]}
        seen = set()
        for ev in raw_events:
            on = ev.get("onset_seconds")
            val = _nested_get(ev, field)
            if on is None or val is None or str(val).strip().casefold() not in valid:
                continue
            key = round(float(on), 2)
            if key in seen:
                continue
            seen.add(key)
            s0 = int(round(float(on) * SFREQ)) - seg_start_abs
            fit = _fit_window_in_seg(s0, 33, seg_total_samples)
            if fit is not None:
                out.append(fit)
        return out

    if mode == "tusz_seizure":
        seen = set()
        for ev in raw_events:
            src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
            if str(src.get("channel") or "").strip().upper() != "TERM":
                continue
            lbl = str(src.get("label") or "").strip().lower()
            if lbl not in ("seiz", "bckg"):
                continue
            on = ev.get("onset_seconds")
            dur = float(ev.get("duration_seconds") or 0.0)
            if on is None or dur < 1.0:
                continue
            key = (round(float(on), 3), round(dur, 3), lbl)
            if key in seen:
                continue
            seen.add(key)
            s0 = int(round(float(on) * SFREQ)) - seg_start_abs
            s1 = int(round((float(on) + dur) * SFREQ)) - seg_start_abs
            if lbl == "seiz":
                pref = snap_duration_to_h(min(29.8, dur), max_samples=seg_total_samples) or 11
                out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=pref))
            else:
                out.extend(_tile_interval_into_seg(s0, s1, seg_total_samples, preferred_h=11))
        return out

    if mode == "cinebrain_tr":
        stride = int(rule.get("stride_tr", 5))
        h = snap_duration_to_h(float(rule.get("duration_sec", 4.0)), max_samples=seg_total_samples) or 4
        pulses = []
        seen = set()
        for ev in raw_events:
            src = ev.get("source") if isinstance(ev.get("source"), dict) else {}
            if str(src.get("track") or "") == "MR_Pulse" and str(src.get("code") or "") == "TREV":
                on = ev.get("onset_seconds")
                if on is not None:
                    k = round(float(on), 3)
                    if k not in seen:
                        seen.add(k)
                        pulses.append(float(on))
        pulses.sort()
        for on in pulses[::stride]:
            fit = _fit_window_in_seg(int(round(on * SFREQ)) - seg_start_abs, h, seg_total_samples)
            if fit is not None:
                out.append(fit)
        return out

    if mode == "anchor_multi_rule":
        field = rule["field"]
        subrules = rule["rules"]
        seen = set()
        for ev in raw_events:
            on = ev.get("onset_seconds")
            val = _nested_get(ev, field)
            if on is None or val is None:
                continue
            vs = str(val).strip()
            for sr in subrules:
                if vs in sr["values"]:
                    k = (round(float(on), 3), vs)
                    if k in seen:
                        break
                    seen.add(k)
                    h = snap_duration_to_h(float(sr["duration_sec"]), max_samples=seg_total_samples)
                    if h is not None:
                        s0 = int(round((float(on) + float(sr["offset_start_sec"])) * SFREQ)) - seg_start_abs
                        fit = _fit_window_in_seg(s0, h, seg_total_samples)
                        if fit is not None:
                            out.append(fit)
                    break
        return out

    # Standard anchor modes: anchor_fixed, anchor_prefix, anchor_nonempty_field, anchor_duration_or_fixed
    field = rule["field"]
    off_s = float(rule.get("offset_start_sec", 0.0))
    seen = set()
    for ev in raw_events:
        on = ev.get("onset_seconds")
        if on is None:
            continue
        val = _nested_get(ev, field)
        vs = "" if val is None else str(val).strip()
        if mode == "anchor_fixed":
            if vs not in rule["values"]:
                continue
            dur = float(rule["duration_sec"])
        elif mode == "anchor_prefix":
            if not any(vs.startswith(p) for p in rule["prefixes"]):
                continue
            dur = float(rule["duration_sec"])
        elif mode == "anchor_nonempty_field":
            excl = {str(x).strip().casefold() for x in rule.get("exclude_values", [])}
            if not vs or vs.casefold() in excl or _is_meta_marker(ev):
                continue
            dur = float(rule["duration_sec"])
        elif mode == "anchor_duration_or_fixed":
            excl = {str(x).strip().casefold() for x in rule.get("exclude_values", [])}
            if not vs or vs.casefold() in excl or _is_meta_marker(ev):
                continue
            ev_dur = float(ev.get("duration_seconds") or 0.0)
            dur = ev_dur if 0.8 <= ev_dur <= 35.0 else float(rule["fallback_duration_sec"])
        else:
            continue

        k = (round(float(on), 3), vs)
        if k in seen:
            continue
        seen.add(k)
        s0 = int(round((float(on) + off_s) * SFREQ)) - seg_start_abs
        if dur > 30.5:
            out.extend(_tile_interval_into_seg(s0, s0 + int(round(dur * SFREQ)), seg_total_samples, preferred_h=11))
        else:
            h = snap_duration_to_h(dur, max_samples=seg_total_samples)
            if h is not None:
                fit = _fit_window_in_seg(s0, h, seg_total_samples)
                if fit is not None:
                    out.append(fit)
    return out


def extract_tier2_auto_events(
    raw_events: List[dict],
    seg_start_abs: int,
    seg_total_samples: int,
) -> Tuple[List[Tuple[int, int]], dict]:
    """Tier 2 generic event extractor: filter meta-markers, deduplicate, infer length from duration or median IEI."""
    seen = set()
    cleaned: List[Tuple[float, float]] = []
    for ev in raw_events:
        on = ev.get("onset_seconds")
        if on is None or _is_meta_marker(ev):
            continue
        on_f = float(on)
        dur_f = float(ev.get("duration_seconds") or 0.0)
        if not math.isfinite(on_f):
            continue
        # Quantize to 50 ms to collapse duplicate/multi-sample triggers.
        q = int(round(on_f * 20.0))
        if q in seen:
            continue
        seen.add(q)
        cleaned.append((on_f, dur_f if math.isfinite(dur_f) else 0.0))

    if not cleaned:
        return [], {"tier": "tier2_empty", "n_cleaned": 0, "inferred_sec": None}

    cleaned.sort(key=lambda x: x[0])
    # Merge rapid bursts closer than 0.10s (keep first onset).
    merged: List[Tuple[float, float]] = [cleaned[0]]
    for on_f, dur_f in cleaned[1:]:
        if on_f - merged[-1][0] >= 0.10:
            merged.append((on_f, dur_f))

    valid_durs = [d for _on, d in merged if 0.8 <= d <= 35.0]
    use_explicit_dur = len(valid_durs) >= max(1, int(0.5 * len(merged)))

    inferred_sec = 4.0
    if not use_explicit_dur:
        if len(merged) >= 2:
            diffs = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
            diffs = [d for d in diffs if 0.15 <= d <= 60.0]
            if diffs:
                med_iei = float(np.median(diffs))
                inferred_sec = max(1.0, min(10.0, med_iei))
            else:
                inferred_sec = 4.0
        else:
            inferred_sec = 4.0

    # Cap excessive dense trigger rate to avoid 20x overlap explosion on high-frequency marker streams.
    min_spacing_sec = max(0.4, 0.5 * (float(np.median(valid_durs)) if use_explicit_dur else inferred_sec))
    out: List[Tuple[int, int]] = []
    last_taken = -1e9
    for on_f, dur_f in merged:
        if on_f - last_taken < min_spacing_sec:
            continue
        if use_explicit_dur and 0.8 <= dur_f <= 35.0:
            dur_use = dur_f
            off_s = 0.0
        else:
            dur_use = inferred_sec
            off_s = -0.2 if dur_use <= 2.5 else 0.0
        s0 = int(round((on_f + off_s) * SFREQ)) - seg_start_abs
        if dur_use > 30.5:
            out.extend(_tile_interval_into_seg(s0, s0 + int(round(dur_use * SFREQ)), seg_total_samples, preferred_h=11))
        else:
            h = snap_duration_to_h(dur_use, max_samples=seg_total_samples)
            if h is not None:
                fit = _fit_window_in_seg(s0, h, seg_total_samples)
                if fit is not None:
                    out.append(fit)
        last_taken = on_f

    meta = {
        "tier": "tier2_explicit_dur" if use_explicit_dur else "tier2_iei",
        "n_cleaned": len(merged),
        "inferred_sec": round(float(np.median(valid_durs)) if use_explicit_dur else inferred_sec, 3),
    }
    return out, meta


def generate_continuous_multiscale_views(
    seg_total_samples: int,
    prior: Dict[str, float],
    rng: np.random.Generator,
    is_epoched: bool = False,
    epoched_native_h: int | None = None,
) -> List[Tuple[int, int]]:
    """Tile one continuous segment into non-overlapping multi-scale windows matching target prior."""
    if seg_total_samples < PATCH_SIZE:
        return []
    if is_epoched:
        h = epoched_native_h or snap_duration_to_h(seg_total_samples / SFREQ, max_samples=seg_total_samples)
        if h is None:
            return []
        fit = _fit_window_in_seg(0, h, seg_total_samples)
        return [fit] if fit is not None else []

    hs = [int(k) for k in prior.keys() if samples_for_h(int(k)) <= seg_total_samples]
    if not hs:
        h_max = max((h for h in H_BUCKETS if samples_for_h(h) <= seg_total_samples), default=None)
        return [(0, h_max)] if h_max is not None else []

    # Short-window H<=3 parent context constraint: only emit H<=3 when segment has >= 2000 samples (10s)
    # so short windows always receive clean 10s parent STFT background context.
    if seg_total_samples < 2000:
        hs_ge4 = [h for h in hs if h >= 4]
        if hs_ge4:
            hs = hs_ge4

    probs = np.asarray([float(prior[str(h)]) for h in hs], dtype=np.float64)
    probs = probs / probs.sum()

    out: List[Tuple[int, int]] = []
    pos = 0
    while pos + PATCH_SIZE <= seg_total_samples:
        rem = seg_total_samples - pos
        avail = [i for i, h in enumerate(hs) if samples_for_h(h) <= rem]
        if not avail:
            h_fit = max((h for h in H_BUCKETS if samples_for_h(h) <= rem), default=None)
            if h_fit is not None and (h_fit >= 4 or seg_total_samples >= 2000):
                out.append((pos, h_fit))
            break
        sub_p = probs[avail]
        sub_p = sub_p / sub_p.sum()
        chosen_h = hs[avail[int(rng.choice(len(avail), p=sub_p))]]
        t_len = samples_for_h(chosen_h)
        out.append((pos, chosen_h))
        pos += t_len
    return out


def extract_segment_views(
    dataset_id: str,
    recording_id: str,
    seg_start_abs: int,
    seg_total_samples: int,
    raw_events: List[dict],
    rules_cfg: dict,
    rng: np.random.Generator,
) -> Tuple[List[Tuple[int, int, int]], str]:
    """Generate virtual views `(start_in_seg, h_idx, is_event)` for one continuous physical segment.

    For event-bearing datasets, generates BOTH:
      - Event-native views (`is_event=1`), capped to prevent >3x waveform oversampling inside one segment
      - Continuous multi-scale views (`is_event=0`), enabling the exact 70%/30% event/context mix in sampler.
    For zero-event / corrupted-event datasets, generates continuous multi-scale views (`is_event=0`).
    """
    pre_ep = rules_cfg.get("pre_epoched_datasets", {})
    if dataset_id in pre_ep:
        native_h = int(pre_ep[dataset_id]["native_h"])
        fit = _fit_window_in_seg(0, native_h, seg_total_samples)
        if fit is None:
            return [], "pre_epoched_too_short"
        return [(fit[0], H_TO_IDX[fit[1]], 1)], f"pre_epoched_H{fit[1]}"

    corrupted = set(rules_cfg.get("corrupted_lance_events_datasets", []))
    zero_ev = set(rules_cfg.get("zero_event_continuous_datasets", []))
    sleep_set = set(rules_cfg.get("domain_tiers", {}).get("sleep", []))
    hbn_set = set(rules_cfg.get("hbn_datasets", []))
    priors = rules_cfg["multiscale_priors"]

    # Always prepare continuous views for 30% context mix (or 100% if zero-event / corrupted).
    if dataset_id in sleep_set:
        cont_prior = priors["sleep_continuous"]
    elif dataset_id in zero_ev or dataset_id in corrupted:
        cont_prior = priors["default_continuous"]
    else:
        cont_prior = priors["task_context_30pct"]

    cont_raw = generate_continuous_multiscale_views(seg_total_samples, cont_prior, rng)
    views: List[Tuple[int, int, int]] = [(s, H_TO_IDX[h], 0) for s, h in cont_raw]

    if dataset_id in zero_ev or dataset_id in corrupted or not raw_events:
        tag = "tier3_corrupted_ev_fallback" if dataset_id in corrupted else "tier3_continuous"
        return views, tag

    ev_windows: List[Tuple[int, int]] = []
    tier_tag = "tier3_no_matching_ev"
    if dataset_id in hbn_set:
        ev_windows = extract_hbn_events(recording_id, raw_events, seg_start_abs, seg_total_samples)
        tier_tag = "tier1_hbn"
    elif dataset_id in rules_cfg.get("tier1_rules", {}):
        ev_windows = extract_tier1_events(
            dataset_id, recording_id, rules_cfg["tier1_rules"][dataset_id],
            raw_events, seg_start_abs, seg_total_samples,
        )
        tier_tag = f"tier1_{rules_cfg['tier1_rules'][dataset_id]['mode']}"
    else:
        ev_windows, t2_meta = extract_tier2_auto_events(raw_events, seg_start_abs, seg_total_samples)
        tier_tag = str(t2_meta["tier"])

    # Drop H<=3 event windows on isolated short segments (<2000 samples) only if segment < 1000 samples
    # (Wait: keep them if >=2000 samples for full 10s parent STFT context; if <2000, still keep as valid
    # since trainer cleanly handles ctx_valid=False when segment < 1000).
    if ev_windows:
        # Cap total event-view samples per segment at <= 2.5x segment samples so dense triggers don't bloat index.
        max_ev_samples = max(seg_total_samples * 2.5, 4000.0)
        tot_ev_s = sum(samples_for_h(h) for _s, h in ev_windows)
        if tot_ev_s > max_ev_samples and len(ev_windows) > 1:
            keep_n = max(1, int(round(len(ev_windows) * (max_ev_samples / tot_ev_s))))
            pick_idx = np.linspace(0, len(ev_windows) - 1, keep_n, dtype=np.int64)
            ev_windows = [ev_windows[int(i)] for i in pick_idx]
        for s, h in ev_windows:
            views.append((int(s), H_TO_IDX[int(h)], 1))
    else:
        tier_tag = f"{tier_tag}_fallback_cont"

    return views, tier_tag
