#!/usr/bin/env python3
"""
Download videos from Action100M preview and export annotations as VIA3 project JSONs.

Uses parquet files in dataset-preview/, downloads YouTube videos with yt-dlp,
and writes one VIA3-compatible JSON per video so you can load them in VIA (Video
Image Annotator) for viewing/editing temporal segments.

YouTube captions (manual or auto-generated) are downloaded when present, then
moved into transcripts/ only (videos/ is left with .mp4 files only; no caption
duplication).

Output layout:
  out_dir/
    annotations/
      1.json, 2.json, ... N.json
    videos/
      1.mp4, 2.mp4, ... N.mp4
    transcripts/
      1.srt, 2.srt, ... (when YT captions are available)
    raw_annotations/
      1.json, 2.json, ... N.json
    index.json

Requirements: pyarrow, yt-dlp (cli)
  pip install pyarrow
  pip install yt-dlp  # or: pip install yt-dlp
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


def load_samples_from_parquet(parquet_glob: str, num_samples: int, seed: int | None) -> list[dict]:
    """Load up to num_samples rows from parquet files. Each row = one video (video_uid, metadata, nodes)."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        sys.exit("Please install pyarrow: pip install pyarrow")

    files = sorted(glob.glob(parquet_glob))
    if not files:
        raise FileNotFoundError(f"No parquet files matched: {parquet_glob}")

    tables = []
    for f in files:
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=["video_uid", "metadata", "nodes"])
            tables.append(t)

    import pyarrow as pa
    full = pa.concat_tables(tables)
    total = full.num_rows

    if seed is not None:
        random.seed(seed)
    indices = random.sample(range(total), min(num_samples, total))
    indices.sort()

    rows = full.to_pylist()
    samples = []
    for i in indices:
        row = rows[i]
        # Parquet may give video_uid as scalar or list; normalize
        video_uid = row["video_uid"]
        if isinstance(video_uid, list):
            video_uid = video_uid[0] if video_uid else None
        metadata = row.get("metadata")
        if isinstance(metadata, list) and metadata:
            metadata = metadata[0]
        nodes = row.get("nodes")
        if isinstance(nodes, list) and len(nodes) == 1 and isinstance(nodes[0], list):
            nodes = nodes[0]
        elif not isinstance(nodes, list):
            nodes = []
        if not video_uid:
            continue
        samples.append({
            "video_uid": video_uid,
            "metadata": metadata or {},
            "nodes": nodes or [],
        })
    return samples


def build_via3_project(
    video_filename: str,
    video_path: Path,
    nodes: list[dict],
    video_uid: str,
) -> dict:
    """
    Build a VIA3 project dict for one video: temporal segments from Action100M nodes
    that have 'gpt' annotations. Segment attribute is free text (action brief).
    """
    # Only nodes with gpt (structured annotation)
    segments = []
    for n in nodes:
        gpt = n.get("gpt") if isinstance(n, dict) else None
        if not gpt or not isinstance(gpt, dict):
            continue
        action = gpt.get("action") if isinstance(gpt.get("action"), dict) else {}
        brief = action.get("brief")
        if not isinstance(brief, str):
            brief = (gpt.get("summary") or {}).get("brief") or ""
        start = float(n.get("start", 0))
        end = float(n.get("end", 0))
        if start >= end:
            continue
        segments.append((start, end, brief.strip() or "(no label)"))

    # VIA3 project structure (see VIA CodeDoc.md)
    import time as time_mod
    pid = f"action100m_{video_uid}_{int(time_mod.time() * 1000)}"
    metadata_entries = {}
    for i, (start, end, label) in enumerate(segments):
        mid = f"m{i}"
        metadata_entries[mid] = {
            "vid": "1",
            "flg": 0,
            "z": [start, end],
            "xy": [],
            "av": {"1": label},
        }

    project = {
        "project": {
            "pid": pid,
            "rev": "1",
            "rev_timestamp": int(time_mod.time() * 1000),
            "pname": f"Action100M — {video_uid}",
            "creator": "Action100M download script",
            "created": int(time_mod.time() * 1000),
            "vid_list": ["1"],
        },
        "config": {
            "file": {
                "loc_prefix": {"1": "", "2": "", "3": "", "4": ""},
            },
            "ui": {
                "file_content_align": "center",
                "file_metadata_editor_visible": True,
                "spatial_metadata_editor_visible": True,
                "spatial_region_label_attribute_id": "",
            },
        },
        "attribute": {
            "1": {
                "aname": "Action (Action100M brief)",
                "anchor_id": "FILE1_Z2_XY0",
                "type": 1,
                "desc": "Action100M gpt.action.brief",
                "options": {},
                "default_option_id": "",
            },
        },
        "file": {
            "1": {
                "fid": 1,
                "fname": video_filename,
                "type": 4,
                "loc": 3,
                # Absolute path for standard VIA v3 local file handling
                "src": str(video_path),
            },
        },
        "view": {
            "1": {"fid_list": [1]},
        },
        "metadata": metadata_entries,
    }
    return project


def download_youtube_video(video_uid: str, out_path: Path) -> bool:
    """Download a single YouTube video with yt-dlp, and captions when available. Returns True on success."""
    url = f"https://www.youtube.com/watch?v={video_uid}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Output template: exact path for video so subs get same stem (e.g. 1.mp4 -> 1.en.srt)
    out_tmpl = str(out_path.with_suffix("")) + ".%(ext)s"
    cmd = [
        "yt-dlp",
        "--no-check-certificate",
        "-f", "best[ext=mp4]/best",
        "--output", out_tmpl,
        "--no-overwrites",
        "--quiet",
        "--progress",
        # Download captions when present (manual or auto-generated)
        "--write-subs",
        "--write-auto-subs",
        "--convert-subs", "srt",
        "--sub-langs", "en,en-US,en-GB,en.*",
        url,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=1200, capture_output=True, text=True)
        return out_path.is_file()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  yt-dlp failed for {video_uid}: {e}", file=sys.stderr)
        return False


def collect_downloaded_captions(video_path: Path) -> Path | None:
    """Return path to the first caption file (SRT preferred, then VTT) next to the video (same stem)."""
    stem = video_path.stem
    parent = video_path.parent
    for ext in (".srt", ".vtt"):
        candidates = sorted(parent.glob(f"{stem}*{ext}"))
        if candidates:
            return candidates[0]
    return None


def remove_caption_files_from_dir(video_path: Path) -> None:
    """Remove all caption files (same stem) from the video directory so only the .mp4 remains."""
    stem = video_path.stem
    parent = video_path.parent
    for ext in ("srt", "vtt"):
        for p in parent.glob(f"{stem}*.{ext}"):
            p.unlink(missing_ok=True)


def download_youtube_captions_only(video_uid: str, out_path: Path) -> bool:
    """Download only captions for a YouTube video (e.g. when video already on disk). Returns True if any caption was written."""
    url = f"https://www.youtube.com/watch?v={video_uid}"
    out_tmpl = str(out_path.with_suffix("")) + ".%(ext)s"
    cmd = [
        "yt-dlp",
        "--no-check-certificate",
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--convert-subs", "srt",
        "--sub-langs", "en,en-US,en-GB,en.*",
        "--output", out_tmpl,
        "--no-overwrites",
        "--quiet",
        url,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=300, capture_output=True, text=True)
        return collect_downloaded_captions(out_path) is not None
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  yt-dlp captions failed for {video_uid}: {e}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download 10 Action100M videos and export VIA3 annotation JSONs.",
    )
    parser.add_argument(
        "--parquet-glob",
        default="dataset-preview/data/*.parquet",
        help="Glob for parquet files (default: dataset-preview/data/*.parquet)",
    )
    parser.add_argument(
        "-n", "--num",
        type=int,
        default=10,
        help="Number of video/annotation pairs (default: 10)",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="action100m_via",
        help="Output directory (default: action100m_via)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling videos",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only write annotations JSONs; do not download videos (e.g. if yt-dlp unavailable)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if not Path(args.parquet_glob).is_absolute():
        parquet_glob = str(repo_root / args.parquet_glob)
    else:
        parquet_glob = args.parquet_glob

    out_dir = (repo_root / args.output_dir).resolve()
    ann_dir = out_dir / "annotations"
    vid_dir = out_dir / "videos"
    # Optional per-video transcripts (if present in metadata)
    tx_dir = out_dir / "transcripts"
    ann_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(parents=True, exist_ok=True)
    # Root folder for original Action100M-style annotations (one folder per video)
    raw_root = out_dir / "raw_annotations"
    raw_root.mkdir(parents=True, exist_ok=True)

    print("Loading samples from parquet...")
    samples = load_samples_from_parquet(parquet_glob, args.num, args.seed)
    print(f"Loaded {len(samples)} samples.")

    index = []
    for i, s in enumerate(samples, start=1):
        video_uid = s["video_uid"]
        metadata = s.get("metadata") or {}
        nodes = s["nodes"]
        video_filename = f"{i}.mp4"
        video_path = vid_dir / video_filename
        ann_path = ann_dir / f"{i}.json"

        # Build and write VIA3 JSON (src is absolute path for standard VIA v3)
        via = build_via3_project(video_filename, video_path, nodes, video_uid)
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(via, f, indent=2, ensure_ascii=False)
        print(f"  Wrote {ann_path} ({len(via['metadata'])} segments)")
        # Save original Action100M-style annotation for this video (flat: 1.json, 2.json, ...)
        raw_path = raw_root / f"{i}.json"
        with open(raw_path, "w", encoding="utf-8") as f:
            # 's' already has: {"video_uid", "metadata", "nodes"}
            json.dump(s, f, indent=2, ensure_ascii=False)

        # If a transcript is present in metadata, write it to a sidecar text file.
        transcript_text = None
        if isinstance(metadata, dict):
            for key in ("transcript", "asr_transcript", "asr"):
                val = metadata.get(key)
                if isinstance(val, str) and val.strip():
                    transcript_text = val
                    break
        transcript_rel = None
        if transcript_text:
            tx_path = tx_dir / f"{i}.txt"
            with open(tx_path, "w", encoding="utf-8") as f:
                f.write(transcript_text)
            transcript_rel = f"transcripts/{i}.txt"

        if not args.skip_download:
            if video_path.exists():
                print(f"  Skip download (exists): {video_path}")
                ok = True
                # Still fetch captions from YT when video already on disk
                cap_path = collect_downloaded_captions(video_path)
                if cap_path is None:
                    download_youtube_captions_only(video_uid, video_path)
                    cap_path = collect_downloaded_captions(video_path)  # reassign after fetch
            else:
                print(f"  Downloading {video_uid} -> {video_path} ...")
                ok = download_youtube_video(video_uid, video_path)
                if not ok:
                    print(f"  Warning: download failed for {video_uid}; annotation saved anyway.")
                else:
                    print(f"  Saved {video_path}")
                cap_path = collect_downloaded_captions(video_path)
            # Move YouTube captions to transcripts/ only (remove from videos/ to avoid duplication)
            if ok and cap_path is not None:
                tx_ext = cap_path.suffix  # .srt or .vtt
                tx_path = tx_dir / f"{i}{tx_ext}"
                shutil.move(str(cap_path), str(tx_path))
                transcript_rel = transcript_rel or f"transcripts/{i}{tx_ext}"
                print(f"  Saved captions -> {tx_path}")
                remove_caption_files_from_dir(video_path)
            time.sleep(0.5)
        else:
            print(f"  (Skip download; would be {video_path})")

        index_entry = {
            "index": i,
            "video_uid": video_uid,
            "annotation_file": f"annotations/{i}.json",
            "video_file": f"videos/{video_filename}",
            "raw_annotation_file": f"raw_annotations/{i}.json",
        }
        if transcript_rel is not None:
            index_entry["transcript_file"] = transcript_rel
        index.append(index_entry)

    index_path = out_dir / "index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    print(f"Wrote {index_path}")

    print("\nDone. Output structure:")
    print(f"  {ann_dir.name}/    - VIA3 project JSONs (one per video)")
    print(f"  {vid_dir.name}/    - Downloaded videos")
    print(f"  {tx_dir.name}/    - Transcripts (one per video, when available in metadata)")
    print(f"  {raw_root.name}/ - Action100M raw annotations (one per video)")
    print(f"\nSee docs/VIA_ACTION100M_GUIDE.md for usage with VIA.")


if __name__ == "__main__":
    main()
