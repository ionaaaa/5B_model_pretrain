"""Build full pretrain_V2 variable-length, coordinate-verified, subject-split index for 16xH20 REVE-FBMAE.

Outputs atomic symlinked directories under EXP_ROOT/index_generations/:
  - data_index_train/ (catalog.json + <src>.json + <src>_{pages,segs,views}.npy + audit reports)
  - data_index_val/   (catalog.json + <src>.json + <src>_{pages,segs,views}.npy + split_audit.json)

Zero writes to /home or /tmp; no checksum/hash computations; strictly read-only on COS.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import _runtime_env
import coords_v3 as c3
import window_rules as wr

import lance  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.fs as pafs  # noqa: E402

EXP_ROOT = _runtime_env.EXP_ROOT
DEFAULT_CREDENTIAL_FILE = Path(
    os.environ.get("REVE_COS_CREDENTIAL_FILE", EXP_ROOT / "credentials" / "tencent_cos.txt")
)
PROCESSED_BUCKET = "omni-eeg-processed-1442740494"
PROCESSED_ENDPOINT = f"https://{PROCESSED_BUCKET}.cos.ap-beijing.myqcloud.com"
COS_S3_FS_ENDPOINT = "https://cos.ap-beijing.myqcloud.com"

GENERIC_DIR_TOKENS = frozenset({
    "edf", "bdf", "data", "train", "training", "test", "testing", "dev", "eval", "val",
    "normal", "abnormal", "raw", "eeg", "bids", "sourcedata", "derivatives",
    "preprocessed_eeg", "bci database", "signals",
    "01_tcp_ar", "02_tcp_le", "03_tcp_ar_a", "04_tcp_le_a",
})

TUH_STEM_RE = re.compile(r"([a-z]{8}_s\d+_t\d+)", re.IGNORECASE)
TUH_PAT_RE = re.compile(r"([a-z]{8})_s\d+_t\d+", re.IGNORECASE)
PHYSIONET_SUBJ_RE = re.compile(r"((?:tr|te)\d+-\d+)", re.IGNORECASE)
BIDS_SUBJ_RE = re.compile(r"(sub-[A-Za-z0-9]+)")


def read_cos_credentials(credential_file: Path = DEFAULT_CREDENTIAL_FILE) -> Tuple[str, str]:
    if not Path(credential_file).is_file():
        raise FileNotFoundError(
            f"COS credential file not found: {credential_file}. Set REVE_COS_CREDENTIAL_FILE."
        )
    fields = [v.strip() for v in Path(credential_file).read_text(encoding="utf-8").splitlines() if v.strip()]
    if "SecretId" in fields and "SecretKey" in fields:
        return fields[fields.index("SecretId") + 1], fields[fields.index("SecretKey") + 1]
    return fields[1], fields[3]


def v2_storage_options(credential_file: Path = DEFAULT_CREDENTIAL_FILE) -> Dict[str, str]:
    sid, skey = read_cos_credentials(credential_file)
    return {
        "aws_access_key_id": sid,
        "aws_secret_access_key": skey,
        "endpoint": PROCESSED_ENDPOINT,
        "region": "ap-beijing",
        "virtual_hosted_style_request": "true",
    }


def make_s3_fs(credential_file: Path = DEFAULT_CREDENTIAL_FILE) -> pafs.S3FileSystem:
    sid, skey = read_cos_credentials(credential_file)
    return pafs.S3FileSystem(
        access_key=sid,
        secret_key=skey,
        endpoint_override=COS_S3_FS_ENDPOINT,
        region="ap-beijing",
        force_virtual_addressing=True,
    )


def _release_sort_key(tag: str) -> Tuple[int, int, str]:
    m_r = re.fullmatch(r"r(\d+)", tag)
    if m_r:
        return (2, int(m_r.group(1)), tag)
    m_v = re.fullmatch(r"v(\d+)", tag)
    if m_v:
        return (1, int(m_v.group(1)), tag)
    return (0, 0, tag)


def resolve_published_v2_release(fs: pafs.S3FileSystem, dataset_id: str) -> Optional[dict]:
    """Locate authoritative published pretrain_V2[_partial] release with passed acceptance + publication + _SUCCESS."""
    candidates = []
    for kind in ("pretrain_V2", "pretrain_V2_partial"):
        rel_root = f"{PROCESSED_BUCKET}/datasets/{dataset_id}/releases/{kind}"
        try:
            infos = fs.get_file_info(pafs.FileSelector(rel_root, recursive=False, allow_not_found=True))
        except FileNotFoundError:
            continue
        if not infos:
            continue
        tags = sorted(
            [Path(i.path).name for i in infos if i.type == pafs.FileType.Directory],
            key=_release_sort_key,
            reverse=True,
        )
        for tag in tags:
            tag_dir = f"{rel_root}/{tag}"
            children_infos = fs.get_file_info(pafs.FileSelector(tag_dir, recursive=False, allow_not_found=True))
            children = {Path(i.path).name for i in children_infos}
            if not {"data.lance", "acceptance.json", "publication.json", "_SUCCESS"}.issubset(children):
                continue
            last_exc = None
            acc = pub = None
            for attempt in range(3):
                try:
                    with fs.open_input_file(f"{tag_dir}/acceptance.json") as f:
                        acc = json.loads(f.read().decode("utf-8"))
                    with fs.open_input_file(f"{tag_dir}/publication.json") as f:
                        pub = json.loads(f.read().decode("utf-8"))
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(0.5 * (attempt + 1))
            if last_exc is not None:
                raise RuntimeError(f"Failed to read acceptance/publication JSON for {tag_dir}: {last_exc}") from last_exc
            if acc.get("status") != "passed" or pub.get("status") != "passed":
                continue
            const_recs = set()
            wf_list = acc.get("waveform_qc")
            if isinstance(wf_list, list):
                for item in wf_list:
                    p2p = item.get("channel_peak_to_peak_volts")
                    if isinstance(p2p, list) and len(p2p) > 0 and all(v == 0 for v in p2p):
                        rid = item.get("recording_id")
                        if rid:
                            const_recs.add(str(rid))
            prio = (2 if kind == "pretrain_V2" else 1,) + _release_sort_key(tag)
            candidates.append((
                prio,
                {
                    "dataset_id": dataset_id,
                    "release_kind": kind,
                    "release_tag": tag,
                    "lance_version": int(acc["lance_version"]),
                    "expected_windows": int(acc["windows"]),
                    "acc_events": acc.get("events"),
                    "constant_recordings": sorted(const_recs),
                    "uri": f"s3://{tag_dir}/data.lance",
                    "path": f"datasets/{dataset_id}/releases/{kind}/{tag}/data.lance",
                },
            ))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def parse_subject_id(dataset_id: str, recording_id: str) -> str:
    """Robust per-dataset subject identifier parser preventing collapse onto generic folder prefixes."""
    rec = str(recording_id).strip()
    if dataset_id in ("tueg", "tusz"):
        m = TUH_PAT_RE.search(rec)
        if m:
            return m.group(1).lower()
    if dataset_id == "physionet-2018-sleep-arousal-(nm000225)":
        m = PHYSIONET_SUBJ_RE.search(rec)
        if m:
            return m.group(1).lower()
    if dataset_id == "nmt":
        # abnormal/eval/0000036 -> keep full relative stem since 0000036 repeats across normal/abnormal
        return rec.replace("/", "__")
    if dataset_id == "bnci2014-004":
        m = re.match(r"^(B\d+)[TE]", rec, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    if dataset_id in ("bnci2014-008", "bnci2014-009"):
        m = re.match(r"^(A\d+)", rec, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    if dataset_id == "bnci2015-001":
        m = re.match(r"^(S\d+)[AB]?", rec, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    if dataset_id == "bnci2015-003":
        m = re.match(r"^(s\d+)", rec, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
    if dataset_id == "bnci2015-004":
        return rec.split("/")[0]
    if dataset_id == "inria-large":
        # e.g. 'BCI Database/Signals/DATA A/A1/A1_CE_baseline' -> 'A1'
        parts = [p for p in rec.split("/") if p]
        if len(parts) >= 2:
            return parts[-2]
        return rec.split("_")[0]
    if dataset_id == "figshare-29264621":
        # e.g. 'preprocessed_eeg/Subject01_task1_preproc' -> 'Subject01'
        return Path(rec).name.split("_")[0]
    if dataset_id == "figshare-7658315":
        # e.g. 'bdf/Fp1' -> 'Fp1'
        return Path(rec).name
    if dataset_id == "osf-q3u7j":
        return rec.split("-")[0].split("/")[0]
    if dataset_id == "figshare-5418967":
        # VAN_Exp_10_1 -> VAN_Exp_10
        parts = rec.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:-1])
    if dataset_id == "cinebrain-eeg-hf":
        return rec.split("/")[0]

    # General BIDS subject tag (sub-XXX)
    m = BIDS_SUBJ_RE.search(rec)
    if m:
        return m.group(1)

    # Smart path component fallback skipping generic folders like 'data', 'edf', 'train', 'test'
    parts = [p for p in rec.split("/") if p]
    for p in parts:
        pl = p.lower()
        if pl in GENERIC_DIR_TOKENS or re.fullmatch(r"\d{1,3}", pl):
            continue
        return p.split("_")[0] if ("_run-" in pl or "_ses-" in pl or "_task-" in pl) else p
    return parts[-1] if parts else rec


def extract_tuh_stem(recording_id: str) -> Optional[str]:
    m = TUH_STEM_RE.search(str(recording_id))
    return m.group(1).lower() if m else None


def atomic_write_text(path: Path, text: str) -> None:
    pending = path.with_name(f"{path.name}.pending")
    pending.write_text(text, encoding="utf-8")
    os.replace(pending, path)


def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    pending = path.with_name(f"{path.name}.pending.npy")
    with pending.open("wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(pending, path)


def _scan_fragment_chunk(
    uri: str,
    version: int,
    options: Dict[str, str],
    frag_ids_chunk: List[int],
    frag_ords_chunk: List[int],
    frag_starts_chunk: List[int],
    cols: List[str],
    has_seg_idx: bool,
    read_events: bool,
) -> List[tuple]:
    """Scan a contiguous chunk of Lance fragments and return lightweight per-row metadata tuples."""
    ds = lance.dataset(uri, version=version, storage_options=options)
    fmap = {int(f.fragment_id): f for f in ds.get_fragments()}
    frag_objs = [fmap[fid] for fid in frag_ids_chunk]
    frag_counts = [int(f.count_rows()) for f in frag_objs]

    # Map local row position -> (global_row_id, frag_ord, in_frag_row)
    rows_out: List[tuple] = []
    scanner = ds.scanner(columns=cols, fragments=frag_objs, batch_size=4096, batch_readahead=8, scan_in_order=True)

    cur_fi = 0
    cur_in_f = 0
    for rb in scanner.to_batches():
        n = len(rb)
        if n == 0:
            continue
        sr = rb.column("sample_rate_hz").to_numpy(zero_copy_only=False)
        if not (sr == 200).all():
            raise ValueError(f"{uri}: unexpected sample_rate_hz != 200")
        vs = rb.column("valid_samples").to_numpy(zero_copy_only=False)
        ss = rb.column("start_sample").to_numpy(zero_copy_only=False)
        es = rb.column("stop_sample").to_numpy(zero_copy_only=False)
        recs = rb.column("recording_id").to_pylist()
        cnames = rb.column("channel_names").to_pylist()
        seg_idxs = rb.column("continuous_segment_index").to_numpy(zero_copy_only=False) if has_seg_idx else None
        ev_col = rb.column("events_json").to_pylist() if read_events else None

        cm = rb.column("channel_mask")
        cm_off = cm.offsets.to_numpy(zero_copy_only=False)
        cm_val = cm.values.to_numpy(zero_copy_only=False)

        for i in range(n):
            while cur_fi < len(frag_counts) and cur_in_f >= frag_counts[cur_fi]:
                cur_fi += 1
                cur_in_f = 0
            g_row = frag_starts_chunk[cur_fi] + cur_in_f
            f_ord = frag_ords_chunk[cur_fi]
            in_f = cur_in_f
            cur_in_f += 1

            mask_bytes = cm_val[cm_off[i] : cm_off[i + 1]].tobytes()
            seg_i = int(seg_idxs[i]) if seg_idxs is not None else 0
            ej = ev_col[i] if (ev_col is not None and ev_col[i] and ev_col[i] not in ("[]", "null", "")) else None
            rows_out.append((
                int(g_row),
                int(f_ord),
                int(in_f),
                str(recs[i]),
                seg_i,
                tuple(cnames[i]),
                mask_bytes,
                int(ss[i]),
                int(es[i]),
                int(vs[i]),
                ej,
            ))
    del ds, fmap
    return rows_out


def scan_single_dataset(
    release_info: dict,
    options: Dict[str, str],
    rules_cfg: dict,
    tusz_exclude_stems: Optional[set[str]] = None,
    chunk_workers: int = 8,
) -> Optional[dict]:
    """Scan metadata of one pretrain_V2 dataset, resolve coordinates, build physical segments & virtual views."""
    t0 = time.monotonic()
    did = release_info["dataset_id"]
    uri = release_info["uri"]
    lv = int(release_info["lance_version"])

    ds = lance.dataset(uri, version=lv, storage_options=options)
    col_names = set(ds.schema.names)
    has_seg_idx = "continuous_segment_index" in col_names
    schema_type = "v3_full" if "channel_position_x" in col_names else ("v2_segidx" if has_seg_idx else "v1_base")
    frags = ds.get_fragments()
    frag_ids = [int(f.fragment_id) for f in frags]
    frag_counts = [int(f.count_rows()) for f in frags]
    total_rows = sum(frag_counts)
    if total_rows != release_info["expected_windows"]:
        raise RuntimeError(
            f"{did}: expected {release_info['expected_windows']} windows from acceptance.json, got {total_rows}"
        )
    del ds, frags

    if total_rows == 0:
        return None

    zero_ev_set = set(rules_cfg.get("zero_event_continuous_datasets", []))
    corrupted_ev_set = set(rules_cfg.get("corrupted_lance_events_datasets", []))
    pre_ep_set = set(rules_cfg.get("pre_epoched_datasets", {}).keys())
    read_events = (
        (did not in zero_ev_set)
        and (did not in corrupted_ev_set)
        and (did not in pre_ep_set)
        and (release_info.get("acc_events") != 0)
        and ("events_json" in col_names)
    )

    cols = [
        "recording_id", "channel_names", "channel_mask",
        "start_sample", "stop_sample", "valid_samples", "sample_rate_hz",
    ]
    if has_seg_idx:
        cols.append("continuous_segment_index")
    if read_events:
        cols.append("events_json")

    frag_starts = np.concatenate([[0], np.cumsum(frag_counts[:-1], dtype=np.int64)]).tolist()
    n_frags = len(frag_ids)

    # Parallelize chunk scanning for medium/large tables so 152k-fragment TUEG finishes rapidly.
    all_rows: List[tuple] = []
    if n_frags >= 256 and chunk_workers > 1:
        n_chunks = min(chunk_workers * 4, max(8, n_frags // 256))
        bounds = np.linspace(0, n_frags, n_chunks + 1, dtype=int).tolist()
        chunks = [
            (
                frag_ids[bounds[i] : bounds[i + 1]],
                list(range(bounds[i], bounds[i + 1])),
                frag_starts[bounds[i] : bounds[i + 1]],
            )
            for i in range(n_chunks)
            if bounds[i] < bounds[i + 1]
        ]
        with ThreadPoolExecutor(max_workers=chunk_workers) as pool:
            futs = [
                pool.submit(
                    _scan_fragment_chunk, uri, lv, options, fids, fords, fsts, cols, has_seg_idx, read_events
                )
                for fids, fords, fsts in chunks
            ]
            for fut in futs:
                all_rows.extend(fut.result())
    else:
        all_rows = _scan_fragment_chunk(
            uri, lv, options, frag_ids, list(range(n_frags)), frag_starts, cols, has_seg_idx, read_events
        )

    const_recs = set(release_info.get("constant_recordings") or [])
    dropped = Counter()
    layout_cache: Dict[Tuple[Tuple[str, ...], bytes], List[Tuple[str, int]]] = {}
    layouts: List[dict] = []
    layout_dedup: Dict[tuple, int] = {}
    layout_families: set[str] = set()
    unresolved_samples: List[str] = []

    record_map: Dict[Tuple[str, str], int] = {}
    records: List[dict] = []
    tusz_stems_found: set[str] = set()

    # Group kept pages by (rec_id, orig_seg_idx, layout_id) so we can detect contiguous runs.
    # Page entry: (global_row_id, frag_ord, in_frag_row, rec_id, lid, ss, es, vs, ev_json_str)
    grouped_pages: Dict[Tuple[int, int, int], List[tuple]] = defaultdict(list)

    for g_row, f_ord, in_f, rec_id_str, seg_i, ch_tuple, mask_bytes, ss, es, vs, ej in all_rows:
        if vs < wr.PATCH_SIZE:
            dropped["short_lt200"] += 1
            continue
        if rec_id_str in const_recs:
            dropped["constant_recording_qc"] += 1
            continue
        if tusz_exclude_stems is not None:
            stem = extract_tuh_stem(rec_id_str)
            if stem is not None and stem in tusz_exclude_stems:
                dropped["tusz_overlap_dedup"] += 1
                continue
        if did == "tusz":
            stem = extract_tuh_stem(rec_id_str)
            if stem is not None:
                tusz_stems_found.add(stem)

        ckey = (ch_tuple, mask_bytes)
        if ckey not in layout_cache:
            mask_arr = np.frombuffer(mask_bytes, dtype=np.bool_)
            resolved_list = c3.resolve_row_layouts(did, ch_tuple, mask_arr)
            lids_for_row: List[Tuple[str, int]] = []
            for brain_sfx, lay, fam, unres in resolved_list:
                layout_families.add(fam)
                if unres and len(unresolved_samples) < 10:
                    unresolved_samples.extend(u for u in unres[:4] if u not in unresolved_samples)
                xyz_flat = tuple(round(float(v), 6) for pt in lay["positions"] for v in pt)
                lkey = (lay["raw_channel_count"], tuple(lay["channels"]), xyz_flat, tuple(lay["names"]), brain_sfx)
                if lkey not in layout_dedup:
                    lay_copy = dict(lay, family=fam, brain_suffix=brain_sfx)
                    layout_dedup[lkey] = len(layouts)
                    layouts.append(lay_copy)
                lids_for_row.append((brain_sfx, layout_dedup[lkey]))
            layout_cache[ckey] = lids_for_row

        lids = layout_cache[ckey]
        if not lids:
            dropped["unresolvable_or_lt3ch"] += 1
            continue

        base_subj = parse_subject_id(did, rec_id_str)
        for brain_sfx, lid in lids:
            rkey = (rec_id_str, brain_sfx)
            if rkey not in record_map:
                record_map[rkey] = len(records)
                records.append({
                    "dataset": did,
                    "path": f"{rec_id_str}{brain_sfx}",
                    "raw_recording_id": rec_id_str,
                    "subject": base_subj,
                    "brain_suffix": brain_sfx,
                })
            rid = record_map[rkey]
            grouped_pages[(rid, seg_i, lid)].append((g_row, f_ord, in_f, ss, es, vs, ej))

    del all_rows
    if not grouped_pages:
        return {
            "dataset": did,
            "retained": False,
            "dropped": dict(dropped),
            "unresolved_samples": unresolved_samples,
            "seconds": round(time.monotonic() - t0, 2),
        }

    is_epoched = did in pre_ep_set
    # Split grouped pages into strictly contiguous physical segments!
    # Also split >60s segments into 60s chunks ONLY if dataset has <32 total raw segments (tiny datasets),
    # guaranteeing smooth 16-GPU distribution without breaking 30s windows.
    raw_segments: List[dict] = []
    for (rid, _orig_seg, lid), plist in grouped_pages.items():
        plist.sort(key=lambda x: (x[3], x[0]))  # sort by start_sample, then global_row_id
        if is_epoched:
            for item in plist:
                raw_segments.append({"rid": rid, "lid": lid, "pages": [item]})
            continue

        cur = [plist[0]]
        for item in plist[1:]:
            prev = cur[-1]
            # Strictly contiguous: next.start_sample == prev.stop_sample AND prev page is full (valid == stop - start)
            # AND prev page valid_samples == 2000 (standard 10s page grid for O(1) page indexing).
            prev_span = prev[4] - prev[3]
            if item[3] == prev[4] and prev[5] == prev_span and prev[5] == 2000:
                cur.append(item)
            else:
                raw_segments.append({"rid": rid, "lid": lid, "pages": cur})
                cur = [item]
        raw_segments.append({"rid": rid, "lid": lid, "pages": cur})

    if (not is_epoched) and len(raw_segments) < 32:
        chunked: List[dict] = []
        for seg in raw_segments:
            pages = seg["pages"]
            if len(pages) <= 6:
                chunked.append(seg)
            else:
                # 6 pages = 60 seconds (fits 30s epochs cleanly while distributing across 16 GPUs)
                for s_i in range(0, len(pages), 6):
                    chunked.append({"rid": seg["rid"], "lid": seg["lid"], "pages": pages[s_i : s_i + 6]})
        raw_segments = chunked

    # Sort segments deterministically by (first_frag_ord, first_global_row_id) for optimal sequential I/O!
    raw_segments.sort(key=lambda s: (s["pages"][0][1], s["pages"][0][0], s["rid"]))

    # Generate virtual views per segment using Tier 1 / 2 / 3 window_rules
    rng = np.random.default_rng(42 + sum(ord(c) * (i + 1) for i, c in enumerate(did)))
    tier_counts = Counter()
    h_counts = Counter()
    ev_view_count = 0
    cont_view_count = 0

    for seg in raw_segments:
        pages = seg["pages"]
        seg_start_abs = int(pages[0][3])
        total_samples = sum(int(p[5]) for p in pages)
        raw_events: List[dict] = []
        if read_events:
            for p in pages:
                ej = p[6]
                if ej is not None:
                    try:
                        parsed = json.loads(ej)
                        if isinstance(parsed, list):
                            raw_events.extend(parsed)
                    except Exception:
                        pass
        rec_raw_id = records[seg["rid"]]["raw_recording_id"]
        views, tier_tag = wr.extract_segment_views(
            did, rec_raw_id, seg_start_abs, total_samples, raw_events, rules_cfg, rng
        )
        seg["total_samples"] = total_samples
        seg["views"] = views
        tier_counts[tier_tag] += 1
        for _s, h_idx, is_ev in views:
            h_counts[wr.H_BUCKETS[h_idx]] += 1
            if is_ev:
                ev_view_count += 1
            else:
                cont_view_count += 1

    # Drop any segment with zero valid views
    raw_segments = [s for s in raw_segments if s["views"]]
    if not raw_segments:
        return {
            "dataset": did,
            "retained": False,
            "dropped": dict(dropped),
            "unresolved_samples": unresolved_samples,
            "seconds": round(time.monotonic() - t0, 2),
        }

    total_valid_samples = sum(s["total_samples"] for s in raw_segments)
    hours = float(total_valid_samples / wr.SFREQ / 3600.0)
    source_id = f"v2__{did}__{release_info['release_kind']}__{release_info['release_tag']}"

    return {
        "dataset": did,
        "retained": True,
        "source_id": source_id,
        "release_info": release_info,
        "schema_type": schema_type,
        "is_epoched": is_epoched,
        "frag_ids": frag_ids,
        "frag_counts": frag_counts,
        "total_source_rows": total_rows,
        "layouts": layouts,
        "layout_families": sorted(layout_families),
        "records": records,
        "segments": raw_segments,
        "hours": hours,
        "dropped": dict(dropped),
        "unresolved_samples": unresolved_samples,
        "tier_counts": dict(tier_counts),
        "h_counts": {str(k): int(v) for k, v in sorted(h_counts.items())},
        "ev_views": ev_view_count,
        "cont_views": cont_view_count,
        "tusz_stems": tusz_stems_found,
        "seconds": round(time.monotonic() - t0, 2),
    }


def materialize_split_source(
    dest_dir: Path,
    built: dict,
    allowed_subjects: set[str],
    split_role: str,
) -> Optional[dict]:
    """Filter one dataset's segments by allowed_subjects, compact IDs, and write json + 3 npy files."""
    records_all = built["records"]
    kept_segs = [s for s in built["segments"] if records_all[s["rid"]]["subject"] in allowed_subjects]
    if not kept_segs:
        return None

    # Compact record IDs and layout IDs used in this split
    used_rids = sorted({s["rid"] for s in kept_segs})
    rid_map = {old: new for new, old in enumerate(used_rids)}
    split_records = [records_all[old] for old in used_rids]

    used_lids = sorted({s["lid"] for s in kept_segs})
    lid_map = {old: new for new, old in enumerate(used_lids)}
    split_layouts = [built["layouts"][old] for old in used_lids]
    ch_counts_by_lid = [len(lay["channels"]) for lay in split_layouts]

    pages_rows: List[Tuple[int, int, int, int, int, int, int, int]] = []
    segs_rows: List[Tuple[int, int, int, int, int, int]] = []
    views_rows: List[Tuple[int, int, int, int]] = []

    fp16_bytes = 0
    total_valid_samples = 0
    h_counts = Counter()
    ev_views = 0
    cont_views = 0

    for new_seg_id, seg in enumerate(kept_segs):
        new_rid = rid_map[seg["rid"]]
        new_lid = lid_map[seg["lid"]]
        c_usable = ch_counts_by_lid[new_lid]
        page_start = len(pages_rows)
        offset_in_seg = 0
        for g_row, f_ord, in_f, _ss, _es, vs, _ej in seg["pages"]:
            pages_rows.append((g_row, f_ord, in_f, new_rid, new_lid, vs, new_seg_id, offset_in_seg))
            offset_in_seg += vs
            # Stored in dense [C, 2000] float16 page pool + 2*C float32 (mean_w, std_w)
            fp16_bytes += c_usable * (2000 * 2 + 8)
        num_pages = len(seg["pages"])
        first_frag_ord = int(seg["pages"][0][1])
        segs_rows.append((page_start, num_pages, offset_in_seg, new_rid, new_lid, first_frag_ord))
        total_valid_samples += offset_in_seg

        for start_s, h_idx, is_ev in seg["views"]:
            views_rows.append((new_seg_id, int(start_s), int(h_idx), int(is_ev)))
            h_counts[wr.H_BUCKETS[h_idx]] += 1
            if is_ev:
                ev_views += 1
            else:
                cont_views += 1

    pages_arr = np.asarray(pages_rows, dtype=np.int64)
    segs_arr = np.asarray(segs_rows, dtype=np.int64)
    views_arr = np.asarray(views_rows, dtype=np.int32)

    sid = built["source_id"]
    pages_file = f"{sid}_pages.npy"
    segs_file = f"{sid}_segs.npy"
    views_file = f"{sid}_views.npy"
    atomic_save_npy(dest_dir / pages_file, pages_arr)
    atomic_save_npy(dest_dir / segs_file, segs_arr)
    atomic_save_npy(dest_dir / views_file, views_arr)

    rel = built["release_info"]
    hours = float(total_valid_samples / wr.SFREQ / 3600.0)
    # Token count across virtual views (used by Plan-B weighting & reporting)
    view_c = np.asarray([ch_counts_by_lid[int(segs_arr[s, 4])] for s in views_arr[:, 0]], dtype=np.float64)
    view_h = np.asarray([wr.H_BUCKETS[int(hi)] for hi in views_arr[:, 2]], dtype=np.float64)
    total_view_tokens = float((view_c * view_h).sum())

    # Physical 10s-equivalent tokens (intrinsic dataset scale for power-law weighting, immune to event overlap)
    page_c = np.asarray([ch_counts_by_lid[int(lid)] for lid in pages_arr[:, 4]], dtype=np.float64)
    page_h = np.maximum(1.0, ((pages_arr[:, 5] - 200) // 180 + 1).astype(np.float64))
    intrinsic_tokens = float((page_c * page_h).sum())

    meta = {
        "id": sid,
        "format": "pretrain_v2_varlen",
        "split_role": split_role,
        "dataset": built["dataset"],
        "datasets": [built["dataset"]],
        "bucket": PROCESSED_BUCKET,
        "endpoint": PROCESSED_ENDPOINT,
        "uri": rel["uri"],
        "path": rel["path"],
        "release_kind": rel["release_kind"],
        "release_tag": rel["release_tag"],
        "version": int(rel["lance_version"]),
        "schema_type": built["schema_type"],
        "is_epoched": built["is_epoched"],
        "fragment_ids": built["frag_ids"],
        "fragment_row_counts": built["frag_counts"],
        "total_source_rows": int(built["total_source_rows"]),
        "layouts": split_layouts,
        "layout_families": built["layout_families"],
        "records": split_records,
        "pages_file": pages_file,
        "segs_file": segs_file,
        "views_file": views_file,
        "pages": int(len(pages_arr)),
        "segments": int(len(segs_arr)),
        "views": int(len(views_arr)),
        "ev_views": int(ev_views),
        "cont_views": int(cont_views),
        "rows": int(len(views_arr)),
        "hours": hours,
        "fp16_signal_bytes": int(fp16_bytes),
        "intrinsic_tokens": intrinsic_tokens,
        "view_tokens": total_view_tokens,
        "h_counts": {str(k): int(v) for k, v in sorted(h_counts.items())},
        "subjects": len(allowed_subjects & {r["subject"] for r in split_records}),
    }
    atomic_write_text(dest_dir / f"{sid}.json", json.dumps(meta, separators=(",", ":")) + "\n")
    return {
        k: meta[k]
        for k in (
            "id", "format", "dataset", "datasets", "uri", "path", "release_kind", "release_tag",
            "version", "schema_type", "is_epoched", "pages_file", "segs_file", "views_file",
            "pages", "segments", "views", "ev_views", "cont_views", "rows", "hours",
            "fp16_signal_bytes", "intrinsic_tokens", "view_tokens", "subjects",
        )
    }


def compute_subject_splits(
    built_map: Dict[str, dict],
    rules_cfg: dict,
    seed: int = 42,
) -> Tuple[Dict[str, set[str]], Dict[str, set[str]], dict]:
    """Compute strict subject-isolated train/val splits (large >=100h -> 5%, small <100h -> 10%).

    Ties shared subjects across configured sister_subject_groups (e.g., tueg+tusz, ds004816+4817).
    """
    sister_groups = rules_cfg.get("sister_subject_groups", {})
    ds_to_group: Dict[str, str] = {}
    for gname, members in sister_groups.items():
        for m in members:
            ds_to_group[m] = gname

    # Build atomic split units (either sister group or standalone dataset)
    group_members: Dict[str, List[str]] = defaultdict(list)
    for did in sorted(built_map):
        gkey = ds_to_group.get(did, f"solo::{did}")
        group_members[gkey].append(did)

    train_subjs: Dict[str, set[str]] = {}
    val_subjs: Dict[str, set[str]] = {}
    audit_groups = {}

    for gkey in sorted(group_members):
        members = sorted(group_members[gkey])
        all_subjs = sorted({r["subject"] for d in members for r in built_map[d]["records"]})
        tot_hours = sum(built_map[d]["hours"] for d in members)
        ratio = 0.05 if tot_hours >= 100.0 else 0.10
        n_subj = len(all_subjs)

        if n_subj <= 1:
            t_set = set(all_subjs)
            v_set = set()
        else:
            # Deterministic per-group RNG
            g_seed = seed + sum(ord(ch) * (i + 1) for i, ch in enumerate(gkey))
            rng = np.random.default_rng(g_seed)
            perm = rng.permutation(n_subj)
            n_val = max(1, min(n_subj - 1, int(round(ratio * n_subj))))
            v_set = {all_subjs[int(i)] for i in perm[:n_val]}
            t_set = {all_subjs[int(i)] for i in perm[n_val:]}

            # For sister groups, ensure each member with >=2 subjects gets at least 1 train and 1 val if possible
            for d in members:
                d_subjs = {r["subject"] for r in built_map[d]["records"]}
                if len(d_subjs) >= 2:
                    if not (d_subjs & v_set):
                        cand = sorted(d_subjs)[0]
                        t_set.discard(cand)
                        v_set.add(cand)
                    if not (d_subjs & t_set):
                        cand = sorted(d_subjs)[-1]
                        v_set.discard(cand)
                        t_set.add(cand)

        assert not (t_set & v_set), f"Subject overlap inside group {gkey}!"
        for d in members:
            d_subjs = {r["subject"] for r in built_map[d]["records"]}
            train_subjs[d] = d_subjs & t_set
            val_subjs[d] = d_subjs & v_set
            assert not (train_subjs[d] & val_subjs[d]), f"Subject overlap in dataset {d}!"

        audit_groups[gkey] = {
            "members": members,
            "total_hours": round(tot_hours, 2),
            "target_val_ratio": ratio,
            "total_subjects": n_subj,
            "train_subjects": len(t_set),
            "val_subjects": len(v_set),
        }

    # Final cross-sister-group zero-overlap hard check
    for gname, members in sister_groups.items():
        present = [m for m in members if m in built_map]
        if len(present) >= 2:
            tr_union = set().union(*(train_subjs[m] for m in present))
            va_union = set().union(*(val_subjs[m] for m in present))
            if tr_union & va_union:
                raise AssertionError(f"Cross-dataset subject leakage in sister group {gname}: {len(tr_union & va_union)}")

    return train_subjs, val_subjs, audit_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset IDs to index")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent datasets scanned in parallel")
    parser.add_argument("--chunk-workers", type=int, default=8, help="Parallel fragment-chunk workers for giant tables")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-symlink", action="store_true", help="Do not update top-level data_index_train/val symlinks")
    parser.add_argument("--tag", type=str, default=None, help="Optional generation tag suffix")
    args = parser.parse_args()

    t_global = time.monotonic()
    c3.prewarm_all_montages()
    rules_cfg = wr.load_rules_config()
    fs = make_s3_fs()
    options = v2_storage_options()

    if args.datasets:
        candidate_ids = list(dict.fromkeys(args.datasets))
    else:
        infos = fs.get_file_info(pafs.FileSelector(f"{PROCESSED_BUCKET}/datasets", recursive=False))
        candidate_ids = sorted(Path(i.path).name for i in infos if i.type == pafs.FileType.Directory)

    excluded_non_scalp = set(rules_cfg.get("excluded_non_scalp_datasets", []))
    dup_drops = dict(rules_cfg.get("duplicate_drop_datasets", {}))

    with ThreadPoolExecutor(max_workers=16) as pool:
        resolved_pairs = list(pool.map(lambda d: (d, resolve_published_v2_release(fs, d)), candidate_ids))

    releases = []
    unpublished = []
    skipped_policy = {}
    for did, rel in resolved_pairs:
        if rel is None:
            unpublished.append(did)
            continue
        if did in excluded_non_scalp:
            skipped_policy[did] = "excluded_non_scalp"
            continue
        if did in dup_drops:
            skipped_policy[did] = f"duplicate_drop: {dup_drops[did]}"
            continue
        releases.append(rel)

    print(
        json.dumps(
            {
                "event": "v2_discovery_done",
                "candidates": len(candidate_ids),
                "published_found": len(releases) + len(skipped_policy),
                "skipped_by_policy": len(skipped_policy),
                "to_scan": len(releases),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    # Phase 1: Scan `tusz` first (if present) so we obtain exact TUH stems to deduplicate from `tueg`!
    built_map: Dict[str, dict] = {}
    filtered_out: Dict[str, dict] = {}
    tusz_stems: set[str] = set()

    tusz_rel = next((r for r in releases if r["dataset_id"] == "tusz"), None)
    tueg_rel = next((r for r in releases if r["dataset_id"] == "tueg"), None)
    giant_ids = {"tueg", "tusz", "physionet-2018-sleep-arousal-(nm000225)", "ds005555", "omni-aveeg"}
    regular_rels = [r for r in releases if r["dataset_id"] not in giant_ids]
    giant_rels = [r for r in releases if r["dataset_id"] in (giant_ids - {"tusz", "tueg"})]

    def record_result(res: Optional[dict]) -> None:
        if res is None:
            return
        did = res["dataset"]
        if res.get("retained"):
            built_map[did] = res
            print(
                json.dumps(
                    {
                        "event": "dataset_indexed",
                        "dataset": did,
                        "hours": round(res["hours"], 2),
                        "segments": len(res["segments"]),
                        "ev_views": res["ev_views"],
                        "cont_views": res["cont_views"],
                        "dropped": res["dropped"],
                        "sec": res["seconds"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        else:
            filtered_out[did] = res

    if tusz_rel is not None:
        res_tusz = scan_single_dataset(tusz_rel, options, rules_cfg, chunk_workers=args.chunk_workers)
        record_result(res_tusz)
        if res_tusz and res_tusz.get("tusz_stems"):
            tusz_stems = set(res_tusz["tusz_stems"])
            print(json.dumps({"event": "tusz_stems_collected", "count": len(tusz_stems)}), flush=True)

    # Phase 2: Scan regular datasets in parallel
    if regular_rels:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for res in pool.map(lambda r: scan_single_dataset(r, options, rules_cfg, chunk_workers=2), regular_rels):
                record_result(res)

    # Phase 3: Scan giant tables sequentially with high internal chunk_workers to avoid RAM/FD spikes
    for grel in giant_rels:
        record_result(scan_single_dataset(grel, options, rules_cfg, chunk_workers=args.chunk_workers))
        gc.collect()

    if tueg_rel is not None:
        record_result(
            scan_single_dataset(
                tueg_rel, options, rules_cfg,
                tusz_exclude_stems=(tusz_stems if tusz_stems else None),
                chunk_workers=args.chunk_workers,
            )
        )
        gc.collect()

    if not built_map:
        raise RuntimeError("No datasets retained after scanning!")

    # Phase 4: Compute strict subject-isolated Train / Val splits
    train_subjs, val_subjs, split_groups = compute_subject_splits(built_map, rules_cfg, seed=args.seed)

    build_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.tag is not None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag) or ".." in args.tag:
            raise ValueError(f"Invalid --tag (must be a single safe filename component): {args.tag!r}")
    tag_suffix = f"-{args.tag}" if args.tag else ""
    build_id = f"v2-varlen-{build_ts}{tag_suffix}-pid{os.getpid()}"
    gen_root = _runtime_env.enforce_cfs_path(EXP_ROOT / "index_generations", label="index_generations", must_under_exp=True)
    gen_root.mkdir(parents=True, exist_ok=True)
    train_dir = _runtime_env.enforce_cfs_path(gen_root / f"data_index_train_{build_id}", label="train_dir", must_under_exp=True)
    val_dir = _runtime_env.enforce_cfs_path(gen_root / f"data_index_val_{build_id}", label="val_dir", must_under_exp=True)
    if train_dir.parent != gen_root or val_dir.parent != gen_root:
        raise ValueError(f"Refusing generation dirs outside {gen_root}: {train_dir}, {val_dir}")
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    train_sources = []
    val_sources = []
    coord_audit = {}
    window_audit_rows = []
    total_const_dropped = 0
    total_tusz_dedup_dropped = 0

    for did in sorted(built_map):
        b = built_map[did]
        tr_meta = materialize_split_source(train_dir, b, train_subjs[did], "train")
        va_meta = materialize_split_source(val_dir, b, val_subjs[did], "val")
        if tr_meta:
            train_sources.append(tr_meta)
        if va_meta:
            val_sources.append(va_meta)

        total_const_dropped += int(b["dropped"].get("constant_recording_qc", 0))
        total_tusz_dedup_dropped += int(b["dropped"].get("tusz_overlap_dedup", 0))
        ch_lens = [len(l["channels"]) for l in b["layouts"]]
        coord_audit[did] = {
            "release": f"{b['release_info']['release_kind']}/{b['release_info']['release_tag']}",
            "version": b["release_info"]["lance_version"],
            "schema_type": b["schema_type"],
            "families": b["layout_families"],
            "min_ch": min(ch_lens),
            "max_ch": max(ch_lens),
            "layouts": len(b["layouts"]),
            "unresolved_samples": b["unresolved_samples"],
            "dropped": b["dropped"],
        }
        window_audit_rows.append({
            "dataset": did,
            "hours_total": round(b["hours"], 3),
            "train_hours": round(tr_meta["hours"], 3) if tr_meta else 0.0,
            "val_hours": round(va_meta["hours"], 3) if va_meta else 0.0,
            "train_subjects": len(train_subjs[did]),
            "val_subjects": len(val_subjs[did]),
            "min_ch": min(ch_lens),
            "max_ch": max(ch_lens),
            "ev_views": b["ev_views"],
            "cont_views": b["cont_views"],
            "tiers": json.dumps(b["tier_counts"], ensure_ascii=False),
            "h_dist": json.dumps(b["h_counts"], ensure_ascii=False),
            "train_fp16_gib": round(tr_meta["fp16_signal_bytes"] / (2**30), 4) if tr_meta else 0.0,
        })

    def write_catalog(dest: Path, role: str, sources_list: List[dict]) -> dict:
        tot_fp16 = sum(s["fp16_signal_bytes"] for s in sources_list)
        cat = {
            "build_id": build_id,
            "schema": "pretrain_v2_varlen_v1",
            "split_role": role,
            "seed": int(args.seed),
            "h_buckets": list(wr.H_BUCKETS),
            "min_usable_channels": c3.MIN_USABLE_CHANNELS,
            "datasets_count": len(sources_list),
            "pages": sum(s["pages"] for s in sources_list),
            "segments": sum(s["segments"] for s in sources_list),
            "views": sum(s["views"] for s in sources_list),
            "rows": sum(s["rows"] for s in sources_list),
            "hours": round(sum(s["hours"] for s in sources_list), 4),
            "total_fp16_gib": round(tot_fp16 / (2**30), 4),
            "est_rank_fp16_gib_16gpu": round(tot_fp16 / 16.0 / (2**30), 4),
            "total_intrinsic_tokens_b": round(sum(s["intrinsic_tokens"] for s in sources_list) / 1e9, 4),
            "skipped_by_policy": skipped_policy,
            "filtered_out": {k: v.get("dropped") for k, v in filtered_out.items()},
            "constant_recording_rows_dropped": total_const_dropped,
            "tusz_overlap_tueg_rows_dropped": total_tusz_dedup_dropped,
            "build_seconds": round(time.monotonic() - t_global, 2),
            "sources": sources_list,
        }
        atomic_write_text(dest / "catalog.json", json.dumps(cat, ensure_ascii=False, indent=2) + "\n")
        return cat

    tr_cat = write_catalog(train_dir, "train", train_sources)
    va_cat = write_catalog(val_dir, "val", val_sources)

    split_audit = {
        "build_id": build_id,
        "seed": int(args.seed),
        "datasets_retained": len(built_map),
        "train_datasets": len(train_sources),
        "val_datasets": len(val_sources),
        "zero_subject_overlap_verified": True,
        "tusz_stems_deduplicated_from_tueg": len(tusz_stems),
        "tusz_overlap_tueg_rows_dropped": total_tusz_dedup_dropped,
        "constant_recording_rows_dropped": total_const_dropped,
        "groups": split_groups,
    }
    for d in (train_dir, val_dir):
        atomic_write_text(d / "split_audit.json", json.dumps(split_audit, ensure_ascii=False, indent=2) + "\n")
        atomic_write_text(d / "coordinate_audit.json", json.dumps(coord_audit, ensure_ascii=False, indent=2) + "\n")

    # Write human-readable window_plan_audit.csv
    csv_pending = train_dir / "window_plan_audit.pending.csv"
    with csv_pending.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(window_audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sorted(window_audit_rows, key=lambda r: -r["hours_total"]))
    os.replace(csv_pending, train_dir / "window_plan_audit.csv")

    if not args.no_symlink:
        for link_name, target_dir in (("data_index_train", train_dir), ("data_index_val", val_dir)):
            link_path = EXP_ROOT / link_name
            tmp_link = EXP_ROOT / f".{link_name}.pending.{os.getpid()}"
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink()
            os.symlink(os.path.relpath(target_dir, EXP_ROOT), tmp_link)
            os.replace(tmp_link, link_path)

    print(
        json.dumps(
            {
                "event": "v2_varlen_index_ready",
                "build_id": build_id,
                "train_dir": str(train_dir),
                "val_dir": str(val_dir),
                "train_datasets": tr_cat["datasets_count"],
                "val_datasets": va_cat["datasets_count"],
                "train_hours": tr_cat["hours"],
                "val_hours": va_cat["hours"],
                "train_views": tr_cat["views"],
                "val_views": va_cat["views"],
                "combined_16gpu_rank_gib": round(tr_cat["est_rank_fp16_gib_16gpu"] + va_cat["est_rank_fp16_gib_16gpu"], 3),
                "seconds": round(time.monotonic() - t_global, 2),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
