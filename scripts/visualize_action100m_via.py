#!/usr/bin/env python3
"""
Visualize Action100M annotations using the tree timeline from utils/visualize.py.

Supports:
  - action100m_via/ layout (after running download_action100m_for_via.py):
    raw_annotations/1.json, 2.json, ... N.json
  - Standalone Action100M-style JSON (e.g. data/hySSAAw4t24.json or any path to
    a JSON with "nodes" and optional "video_uid"/"metadata").

Usage:
  # From repo root; use first video in action100m_via (if present)
  python scripts/visualize_action100m_via.py

  # Specific video index (1-based) from action100m_via
  python scripts/visualize_action100m_via.py --action100m-via action100m_via --video 1

  # Direct path to annotation JSON (action100m raw or any nodes JSON)
  python scripts/visualize_action100m_via.py --annotation action100m_via/raw_annotations/1.json
  python scripts/visualize_action100m_via.py --annotation data/hySSAAw4t24.json

  # Save figure instead of showing
  python scripts/visualize_action100m_via.py --annotation data/hySSAAw4t24.json --output timeline.png

Requirements: pip install -r scripts/requirements-visualize.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _repo_root() -> Path:
    root = Path(__file__).resolve().parent.parent
    return root


def _normalize_nodes(nodes) -> list[dict]:
    """Handle nodes as list of dicts or single-element list wrapping the list (parquet style)."""
    if not nodes:
        return []
    if isinstance(nodes, list) and len(nodes) == 1 and isinstance(nodes[0], list):
        return list(nodes[0])
    return list(nodes)


def load_annotation(path: Path) -> tuple[list[dict], str]:
    """Load annotation JSON; return (nodes, title)."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    nodes = data.get("nodes")
    if nodes is None:
        raise ValueError(f"JSON has no 'nodes' key: {path}")

    nodes = _normalize_nodes(nodes)
    video_uid = data.get("video_uid")
    if isinstance(video_uid, list) and video_uid:
        video_uid = video_uid[0]
    title = str(video_uid or path.stem)
    return nodes, title


def find_raw_annotation(action100m_via_dir: Path, video_index: int) -> Path:
    """Resolve raw annotation path from action100m_via and 1-based video index."""
    action100m_via_dir = action100m_via_dir.resolve()
    index_path = action100m_via_dir / "index.json"
    if index_path.is_file():
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        for entry in index:
            if entry.get("index") == video_index:
                raw_file = action100m_via_dir / entry["raw_annotation_file"]
                if raw_file.is_file():
                    return raw_file
                raise FileNotFoundError(f"Raw annotation not found: {raw_file}")

    raw_root = action100m_via_dir / "raw_annotations"
    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"action100m_via dir has no raw_annotations/: {action100m_via_dir}"
        )
    # Prefer flat format: raw_annotations/N.json
    raw_file = raw_root / f"{video_index}.json"
    if raw_file.is_file():
        return raw_file
    # Fallback: legacy subdir format 000N_<video_uid>/action100m_raw.json
    for d in sorted(raw_root.iterdir()):
        if d.is_dir() and d.name.startswith(f"{video_index:04d}_"):
            legacy = d / "action100m_raw.json"
            if legacy.is_file():
                return legacy
            break
    raise FileNotFoundError(
        f"No raw annotation for video index {video_index} in {action100m_via_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize Action100M video annotations with tree timeline (utils/visualize.py)."
    )
    parser.add_argument(
        "--action100m-via",
        type=Path,
        default=None,
        help="Root of action100m_via output (default: repo root / action100m_via)",
    )
    parser.add_argument(
        "--video",
        type=int,
        default=1,
        metavar="N",
        help="1-based video index when using --action100m-via (default: 1)",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        default=None,
        help="Path to annotation JSON (nodes or action100m raw). Overrides --action100m-via/--video.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Save figure to path instead of showing interactively",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not call plt.show() (useful when only --output is set)",
    )
    args = parser.parse_args()

    root = _repo_root()
    sys.path.insert(0, str(root))
    from utils.visualize import plot_tree_timeline
    import matplotlib.pyplot as plt

    if args.annotation is not None:
        ann_path = Path(args.annotation)
        if not ann_path.is_absolute():
            ann_path = root / ann_path
        nodes, title = load_annotation(ann_path)
    else:
        via_dir = args.action100m_via or root / "action100m_via"
        if not via_dir.is_absolute():
            via_dir = root / via_dir
        ann_path = find_raw_annotation(via_dir, args.video)
        nodes, title = load_annotation(ann_path)

    if not nodes:
        print("No nodes in annotation; nothing to plot.")
        sys.exit(1)

    print(f"Plotting {len(nodes)} nodes from {ann_path} ({title})")
    fig = plot_tree_timeline(nodes)
    if fig is None:
        print("plot_tree_timeline returned None (no nodes to plot).")
        sys.exit(1)

    if args.output is not None:
        out = Path(args.output)
        if not out.is_absolute():
            out = root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")

    if not args.no_show and args.output is None:
        plt.show()
    elif args.no_show and args.output is None:
        plt.close(fig)


if __name__ == "__main__":
    main()
