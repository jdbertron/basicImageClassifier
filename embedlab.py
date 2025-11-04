#!/usr/bin/env python3
"""
EmbedLab CLI

Commands:
- embed:   Build embeddings from an images directory and write outputs
- search:  Query an index with items from a query directory
- analyze: Analyze an index for duplicates/anomalies

This module only defines argument parsing. Hook your implementation to the
parsed arguments in the main() function where indicated.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
import sys
from typing import List, Optional
import json

import numpy as np

try:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    import faiss
except Exception:
    torch = None  # type: ignore
    Image = None  # type: ignore
    CLIPModel = None  # type: ignore
    CLIPProcessor = None  # type: ignore
    faiss = None  # type: ignore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embedlab",
        description="CLI for embedding, searching, and analyzing image indexes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", metavar="{embed,search,analyze}")

    # embed command
    embed_parser = subparsers.add_parser(
        "embed",
        help="Embed images from a directory and write outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    embed_parser.add_argument(
        "--images-dir",
        type=str,
        required=True,
        help="Path to input images directory",
    )
    embed_parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Path to output directory for embeddings/index",
    )
    embed_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible embeddings",
    )

    # search command
    search_parser = subparsers.add_parser(
        "search",
        help="Search an existing index using a query directory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    search_parser.add_argument(
        "--index",
        type=str,
        required=True,
        help="Path to an existing index directory",
    )
    search_parser.add_argument(
        "--query-dir",
        type=str,
        required=True,
        help="Path to directory containing query items",
    )
    search_parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Top-K items to return",
    )
    search_parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in JSON format",
    )

    # analyze command
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze an index for duplicates and anomalies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    analyze_parser.add_argument(
        "--index",
        type=str,
        required=True,
        help="Path to an existing index directory",
    )
    analyze_parser.add_argument(
        "--dup-threshold",
        type=float,
        default=0.95,
        help="Duplicate similarity threshold",
    )
    analyze_parser.add_argument(
        "--anomaly-top",
        type=int,
        default=10,
        help="Number of top anomalies to report",
    )
    analyze_parser.add_argument(
        "--json",
        action="store_true",
        help="Output analysis in JSON format",
    )

    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        parser.exit(2)
    return args


def _set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import random as _random

        _random.seed(seed)
    except Exception:
        pass
    np.random.seed(seed)
    if torch is not None:
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def _list_image_files(images_dir: str) -> List[Path]:
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    root = Path(images_dir)
    files: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in img_exts:
            files.append(path)
    files.sort()
    return files


def _load_clip(model_name: str = "openai/clip-vit-base-patch32"):
    if torch is None or CLIPModel is None or CLIPProcessor is None:
        raise RuntimeError(
            "PyTorch and transformers are required. Install torch and transformers."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor, device


def _open_image(path: Path) -> "Image.Image":
    if Image is None:
        raise RuntimeError("Pillow is required to open images.")
    img = Image.open(path).convert("RGB")
    return img


def _cmd_embed(args: argparse.Namespace) -> int:
    start = time.time()
    images_dir = args.images_dir
    out_dir = Path(args.out)
    seed = int(args.seed)

    _set_seed(seed)
    print(f"Seed: {seed}")

    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = _list_image_files(images_dir)
    if not image_paths:
        print(f"No images found under: {images_dir}")
        return 1

    try:
        model, processor, device = _load_clip()
        print("Embedder: CLIP openai/clip-vit-base-patch32 (cosine/IP index)")
    except Exception as exc:
        print(f"Failed to initialize CLIP: {exc}")
        return 1

    embeddings: List[np.ndarray] = []
    kept_paths: List[str] = []

    batch_size = 32
    total = len(image_paths)
    for start_idx in range(0, total, batch_size):
        batch_paths = image_paths[start_idx:start_idx + batch_size]
        try:
            images = [_open_image(p) for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
            feats = feats.cpu().numpy().astype(np.float32)
            # Normalize to unit length for cosine similarity; use IP index
            norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
            feats = feats / norms
            embeddings.append(feats)
            kept_paths.extend([str(p) for p in batch_paths])
        except Exception as exc:
            for p in batch_paths:
                print(f"Warning: failed to embed {p}: {exc}")

        done = min(start_idx + batch_size, total)
        if done % 100 == 0 or done == total:
            print(f"Processed {done}/{total} images...")

    if not embeddings:
        print("No embeddings were produced.")
        return 1

    emb_array = np.vstack(embeddings)

    embeddings_path = out_dir / "embeddings.npy"
    filenames_path = out_dir / "filenames.txt"
    faiss_index_path = out_dir / "index.faiss"

    np.save(embeddings_path, emb_array)
    with filenames_path.open("w", encoding="utf-8") as f:
        for p in kept_paths:
            f.write(p + "\n")

    # Build and write FAISS IP index (cosine via normalized vectors)
    if faiss is None:
        print("faiss not available; skipping index build.")
    else:
        dim = emb_array.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb_array)
        faiss.write_index(index, str(faiss_index_path))

    elapsed = time.time() - start
    print(f"Images embedded: {emb_array.shape[0]}")
    print(f"Embedding dimension: {emb_array.shape[1]}")
    print(f"Output directory: {str(out_dir)}")
    if faiss is not None:
        print(f"FAISS index saved: {str(faiss_index_path)} (IndexFlatIP, cosine)")
    print(f"Total time (s): {elapsed:.2f}")

    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    index_dir = Path(args.index)
    query_dir = Path(args.query_dir)
    top_k = int(args.k)

    # Load FAISS index and filenames map
    if faiss is None:
        print("faiss is required for search. Install faiss.")
        return 1

    index_path = index_dir / "index.faiss"
    filenames_path = index_dir / "filenames.txt"
    if not index_path.exists() or not filenames_path.exists():
        print(f"Missing index files in {str(index_dir)} (need index.faiss and filenames.txt)")
        return 1

    try:
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        print(f"Failed to read FAISS index: {exc}")
        return 1

    with filenames_path.open("r", encoding="utf-8") as f:
        database_paths = [line.strip() for line in f if line.strip()]

    try:
        model, processor, device = _load_clip()
    except Exception as exc:
        print(f"Failed to initialize CLIP: {exc}")
        return 1

    image_paths = _list_image_files(str(query_dir))
    if not image_paths:
        print(f"No query images found under: {str(query_dir)}")
        return 1

    batch_size = 32
    total = len(image_paths)
    for start_idx in range(0, total, batch_size):
        batch_paths = image_paths[start_idx:start_idx + batch_size]
        try:
            images = [_open_image(p) for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
            feats = feats.cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
            feats = feats / norms

            D, I = index.search(feats, top_k)

            for q_idx, q_path in enumerate(batch_paths):
                result_indices = I[q_idx]
                result_paths = [database_paths[i] for i in result_indices if 0 <= i < len(database_paths)]
                obj = {
                    "query": str(q_path),
                    "results": [{"path": p} for p in result_paths],
                }
                print(json.dumps(obj))
        except Exception as exc:
            for p in batch_paths:
                obj = {"query": str(p), "results": []}
                print(json.dumps(obj))

    return 0


def _connected_components_from_threshold(similarity: np.ndarray, threshold: float) -> List[List[int]]:
    n = similarity.shape[0]
    visited = np.zeros(n, dtype=bool)
    components: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        # BFS over thresholded graph (excluding self)
        queue = [i]
        visited[i] = True
        comp = [i]
        while queue:
            u = queue.pop(0)
            neighbors = np.where((similarity[u] >= threshold) & (np.arange(n) != u))[0]
            for v in neighbors:
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
                    comp.append(v)
        components.append(comp)
    return components


def _cmd_analyze(args: argparse.Namespace) -> int:
    index_dir = Path(args.index)
    dup_threshold = float(args.dup_threshold)
    anomaly_top = int(args.anomaly_top)

    embeddings_path = index_dir / "embeddings.npy"
    filenames_path = index_dir / "filenames.txt"
    if not embeddings_path.exists() or not filenames_path.exists():
        print(f"Missing index files in {str(index_dir)} (need embeddings.npy and filenames.txt)")
        return 1

    emb = np.load(embeddings_path)
    with filenames_path.open("r", encoding="utf-8") as f:
        paths = [line.strip() for line in f if line.strip()]

    if emb.ndim != 2 or emb.shape[0] != len(paths):
        print("Embeddings shape does not match filenames list.")
        return 1

    # Assume embeddings are already L2-normalized; compute cosine similarity matrix
    sim = np.matmul(emb, emb.T)

    # Find duplicate groups via connected components over thresholded graph
    components = _connected_components_from_threshold(sim, dup_threshold)
    duplicate_groups: List[List[str]] = []
    for comp in components:
        if len(comp) >= 3:
            group_paths = [paths[i] for i in sorted(comp)]
            duplicate_groups.append(group_paths)

    # Compute anomaly scores: mean cosine distance to K nearest neighbors (exclude self)
    n = emb.shape[0]
    if n <= 1:
        anomalies = []
    else:
        k_neighbors = min(10, n - 1)
        # For each row, take top k+1 sims including self, skip self at position 0
        # argsort descending efficiently using argpartition
        indices = np.argpartition(-sim, kth=range(1, k_neighbors + 1), axis=1)[:, : (k_neighbors + 1)]
        # Ensure we exclude self and pick top-k neighbors by sorting subset
        anomalies_scores = []
        for i in range(n):
            cand = indices[i]
            # sort candidates by similarity desc
            cand_sorted = cand[np.argsort(-sim[i, cand])]
            # filter out self
            cand_sorted = cand_sorted[cand_sorted != i]
            topk = cand_sorted[:k_neighbors]
            if topk.size == 0:
                mean_dist = 1.0
            else:
                mean_sim = float(sim[i, topk].mean())
                mean_dist = float(1.0 - mean_sim)
            anomalies_scores.append((i, mean_dist))

        anomalies_scores.sort(key=lambda x: x[1], reverse=True)
        anomalies = [paths[i] for i, _ in anomalies_scores[:anomaly_top]]

    report = {"duplicate_groups": duplicate_groups, "anomalies": anomalies}

    print(json.dumps(report))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Placeholder dispatch; integrate your implementation here.
    # For now, we simply acknowledge the parsed arguments.
    if args.command == "embed":
        # expected: args.images_dir, args.out, args.seed
        return _cmd_embed(args)
    elif args.command == "search":
        # expected: args.index, args.query_dir, args.k, args.json
        return _cmd_search(args)
    elif args.command == "analyze":
        # expected: args.index, args.dup_threshold, args.anomaly_top, args.json
        return _cmd_analyze(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


