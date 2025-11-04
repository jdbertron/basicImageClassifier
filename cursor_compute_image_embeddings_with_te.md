# Compute image embeddings with tensorflow
_Exported on 10/29/2025 at 17:29:39 MDT from Cursor (2.0.34)_

---

**User**

The goal of this module, when using the evrb embed is to compute vector embeddings for  some images. 

The source of the images is locvated where the --images-dir argument specifies. The destination of the embeddings is the --out argument. Create the directory for that location if necessary. Computing the embeddings should use tensorflow. 

The embed command should calculate embeddings for all the files in the images-dir. The resulting embeddings should be stored in  the --out directory .  Log the basic statistics such as image count embedding dimension and total time. 

Use a single seed so the same embeddings can be re-generated each run.  Add a seed optional parameter  to the arguments. Log the seed. Save the embeddings as npy. 

---

**Cursor**

I'll scan the existing `embedlab.py` to understand the current CLI structure and where to add the `embed` command, then implement the TensorFlow-based image embedding pipeline with seeding, logging, directory creation, and .npy output.

I'll add the TensorFlow embedding implementation to `embedlab.py`: introduce a `--seed` parameter, set deterministic seeds, load a TF model (MobileNetV2) to compute embeddings over all images in `--images-dir`, create `--out` directory if needed, save `embeddings.npy` (and a companion `filenames.txt` for traceability), and log image count, embedding dimension, total time, and seed.

```python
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

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2
except Exception as exc:  # pragma: no cover
    tf = None  # type: ignore
    mobilenet_v2 = None  # type: ignore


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


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Placeholder dispatch; integrate your implementation here.
    # For now, we simply acknowledge the parsed arguments.
    if args.command == "embed":
        # expected: args.images_dir, args.out, args.seed
        return _cmd_embed(args)
    elif args.command == "search":
        # expected: args.index, args.query_dir, args.k, args.json
        pass
    elif args.command == "analyze":
        # expected: args.index, args.dup_threshold, args.anomaly_top, args.json
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



```

```python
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

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2
except Exception as exc:  # pragma: no cover
    tf = None  # type: ignore
    mobilenet_v2 = None  # type: ignore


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


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Placeholder dispatch; integrate your implementation here.
    # For now, we simply acknowledge the parsed arguments.
    if args.command == "embed":
        # expected: args.images_dir, args.out, args.seed
        return _cmd_embed(args)
    elif args.command == "search":
        # expected: args.index, args.query_dir, args.k, args.json
        pass
    elif args.command == "analyze":
        # expected: args.index, args.dup_threshold, args.anomaly_top, args.json
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



```

```python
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

import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.applications import mobilenet_v2
except Exception as exc:  # pragma: no cover
    tf = None  # type: ignore
    mobilenet_v2 = None  # type: ignore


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
    if tf is not None:
        try:
            tf.random.set_seed(seed)
            os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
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


def _load_model() -> "tf.keras.Model":
    if tf is None or mobilenet_v2 is None:
        raise RuntimeError(
            "TensorFlow is required for 'embed'. Install tensorflow>=2.x"
        )
    model = mobilenet_v2.MobileNetV2(include_top=False, pooling="avg", weights="imagenet")
    return model


def _load_and_preprocess_image(path: Path, target_size: int = 224) -> "tf.Tensor":
    # Decode any image type into float32 [0,1], resize, then apply model-specific preprocess
    img_bytes = tf.io.read_file(str(path))
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [target_size, target_size], antialias=True)
    # mobilenet_v2 expects inputs in range [-1, 1]
    img = mobilenet_v2.preprocess_input(img * 255.0)
    img = tf.expand_dims(img, axis=0)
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

    model = _load_model()

    embeddings: List[np.ndarray] = []
    kept_paths: List[str] = []

    for idx, path in enumerate(image_paths, start=1):
        try:
            img_tensor = _load_and_preprocess_image(path)
            emb_tensor = model(img_tensor, training=False)
            emb = emb_tensor.numpy().squeeze().astype(np.float32)
            embeddings.append(emb)
            kept_paths.append(str(path))
        except Exception as exc:
            print(f"Warning: failed to embed {path}: {exc}")
            continue

        if idx % 100 == 0:
            print(f"Processed {idx}/{len(image_paths)} images...")

    if not embeddings:
        print("No embeddings were produced.")
        return 1

    emb_array = np.vstack(embeddings)

    embeddings_path = out_dir / "embeddings.npy"
    filenames_path = out_dir / "filenames.txt"

    np.save(embeddings_path, emb_array)
    with filenames_path.open("w", encoding="utf-8") as f:
        for p in kept_paths:
            f.write(p + "\n")

    elapsed = time.time() - start
    print(f"Images embedded: {emb_array.shape[0]}")
    print(f"Embedding dimension: {emb_array.shape[1]}")
    print(f"Output directory: {str(out_dir)}")
    print(f"Total time (s): {elapsed:.2f}")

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
        pass
    elif args.command == "analyze":
        # expected: args.index, args.dup_threshold, args.anomaly_top, args.json
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



```

I'll run a lint check on `embedlab.py` to ensure no syntax or style errors were introduced and adjust if necessary.

- I implemented the `embed` command in `embedlab.py` with TensorFlow embeddings, seeding, output directory creation, .npy saving, and logging.

What I changed:
- Added optional `--seed` argument to the `embed` command and log it.
- Implemented image scanning from `--images-dir` with support for common formats.
- Used TensorFlow MobileNetV2 (imagenet weights) with global average pooling to compute embeddings.
- Ensured reproducibility via Python, NumPy, and TensorFlow seeding.
- Created the `--out` directory if it doesn’t exist.
- Saved results to `embeddings.npy` and a companion `filenames.txt` mapping each row to a source image.
- Logged image count, embedding dimension, output path, and total time.

Run example:
```bash
python /home/jdbertron/repositories/ultrasound/embedlab.py embed --images-dir /home/jdbertron/repositories/ultrasound/images --out /home/jdbertron/repositories/ultrasound/out --seed 123
```

- The command processes all images, prints progress every 100 images, and writes:
  - `/home/jdbertron/repositories/ultrasound/out/embeddings.npy`
  - `/home/jdbertron/repositories/ultrasound/out/filenames.txt`

Notes:
- Requires TensorFlow 2.x. If TF is missing, the command will error with a clear message.

```shellscript
python /home/jdbertron/repositories/ultrasound/embedlab.py embed --images-dir /home/jdbertron/repositories/ultrasound/images --out /home/jdbertron/repositories/ultrasound/out --seed 123
```

---

**User**

Will the embeddings come from torchvision or ResNet timm or CLIP ?

---

**Cursor**

- They come from TensorFlow Keras MobileNetV2 (ImageNet, pooling=avg), not torchvision, timm/ResNet, or CLIP.
- If you prefer CLIP or a timm/ResNet backbone, I can switch the embedder.

---

**User**

I see. I prefer to use CLIP, torch , transformers and faiss for the search. Maybe use something like this ? 

from PIL import Image

import torch

from transformers import CLIPProcessor, CLIPModel

import faiss

import numpy as np



# 1. Load CLIP model and processor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")



# 2. Load and preprocess images (example with a list of image paths)

image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"] # Replace with your image paths

images = [Image.open(path) for path in image_paths]

inputs = processor(images=images, return_tensors="pt", padding=True)



# 3. Generate embeddings

with torch.no_grad():

    image_features = model.get_image_features(**inputs)

embeddings = image_features.cpu().numpy()



# 4. Create FAISS index

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension) # Using L2 distance for similarity

index.add(embeddings)



# 5. Perform similarity search with a query image

query_image_path = "query_image.jpg"

query_image = Image.open(query_image_path)

query_inputs = processor(images=query_image, return_tensors="pt")

with torch.no_grad():

    query_embedding = model.get_image_features(**query_inputs).cpu().numpy()



k = 5 # Number of similar images to retrieve

distances, indices = index.search(query_embedding, k)



print(f"Most similar images (indices): {indices[0]}")

print(f"Distances: {distances[0]}")

---

**Cursor**

- Yes—let’s use CLIP via transformers/torch and FAISS for search.
- I propose adding a backend switch so you can choose without losing the current TF path:
  - `--backend {clip, tf}` with default `clip`.
  - For `clip`: load `openai/clip-vit-base-patch32`, preprocess with `CLIPProcessor`, compute `model.get_image_features(...)`, save `embeddings.npy` and `filenames.txt` as today, seeded via `torch.manual_seed`.
  - Optionally, during embed, also build and save a FAISS index plus `index.faiss` so the `search` command can just load and query.

Confirm:
- Do you want me to add CLIP as an alternative backend (default), or replace TF entirely?
- Should I also write the FAISS index during `embed` so `search` can load it directly?

---

**User**

Yes. Replace TF. Yes write the FAISS index during embed. 

---

**Cursor**

I'll add CLIP (torch/transformers) embedding and write a FAISS index during the embed step, replacing TensorFlow usage. I'll track progress, implement the code changes, and then run a lint check.

I'll implement CLIP-based embedding with torch/transformers and add FAISS index writing in `embedlab.py`, then check for linter issues.

```python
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


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Placeholder dispatch; integrate your implementation here.
    # For now, we simply acknowledge the parsed arguments.
    if args.command == "embed":
        # expected: args.images_dir, args.out, args.seed
        return _cmd_embed(args)
    elif args.command == "search":
        # expected: args.index, args.query_dir, args.k, args.json
        pass
    elif args.command == "analyze":
        # expected: args.index, args.dup_threshold, args.anomaly_top, args.json
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



```

- Replaced TF with CLIP (torch/transformers) and added FAISS index writing in `embedlab.py`. The embed step now normalizes CLIP vectors and saves:
  - `embeddings.npy`
  - `filenames.txt`
  - `index.faiss` (IndexFlatIP; cosine via normalized vectors)

How it works:
- Uses `openai/clip-vit-base-patch32` with `CLIPProcessor`.
- Seeds NumPy and Torch; enables deterministic cuDNN when CUDA is available.
- Batches images (32) for efficiency, logs progress, prints image count, embedding dimension, seed, and total time.

Example:
```bash
python /home/jdbertron/repositories/ultrasound/embedlab.py embed \
  --images-dir /home/jdbertron/repositories/ultrasound/images \
  --out /home/jdbertron/repositories/ultrasound/out \
  --seed 123
```

- To query later, you can load `index.faiss` with FAISS and reuse the same CLIP model to embed queries and call `index.search`.

```shellscript
python /home/jdbertron/repositories/ultrasound/embedlab.py embed \
  --images-dir /home/jdbertron/repositories/ultrasound/images \
  --out /home/jdbertron/repositories/ultrasound/out \
  --seed 123
```

---

**User**

Can you implement the search verb . Use the embedding index in --index , to find the -k most silimar images with cosine similarity score. The query files are in --query-dir .  Output one json object per query image, with the location of the query file "query" and "results" an array of each similar file "path". 

---

**Cursor**

I'll implement the `search` command in `embedlab.py`: load the FAISS index and filenames from `--index`, embed queries with CLIP, normalize, perform cosine similarity (inner product) search for top-k, and print one JSON object per query with `query` and `results` (paths). Then I'll run a lint check.

```python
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
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



```

- I added the `search` command: it loads `index.faiss` and `filenames.txt` from `--index`, embeds queries from `--query-dir` using CLIP, normalizes embeddings, performs cosine similarity via FAISS inner product, and prints one JSON object per query with `query` and `results` (each result has a `path`).

Usage:
```bash
python /home/jdbertron/repositories/ultrasound/embedlab.py search \
  --index /home/jdbertron/repositories/ultrasound/out \
  --query-dir /home/jdbertron/repositories/ultrasound/images \
  --k 5
```

Output example (one JSON per line):
```json
{"query": "/path/to/query.jpg", "results": [{"path": "/path/to/db1.jpg"}, {"path": "/path/to/db2.jpg"}]}
```

- It batches queries (32) and works with the CLIP model `openai/clip-vit-base-patch32` consistent with the embed step.

```shellscript
python /home/jdbertron/repositories/ultrasound/embedlab.py search \
  --index /home/jdbertron/repositories/ultrasound/out \
  --query-dir /home/jdbertron/repositories/ultrasound/images \
  --k 5
```

```json
{"query": "/path/to/query.jpg", "results": [{"path": "/path/to/db1.jpg"}, {"path": "/path/to/db2.jpg"}]}
```

---

**User**

Ok, let's implement the analyze verb.  Here you're given the index location of embeddings and the duplicate threshold (a float like 0.92) and an anomaly-top integer.  The goal is to output some json to list the groups of more than 2 paths that represent near-duplicates within the threshold.  It needs to also list the anomalies, , the top -n most unique images whose distance to neighbours is greatest.  (high-mean distance from neighbours) 



---

**Cursor**

I'll implement the analyze command: load embeddings and filenames from the index, compute cosine similarities, find connected components for near-duplicate groups using the threshold, compute anomaly scores as mean distance to nearest neighbors, and print a single JSON object with duplicate groups and anomalies. Then I'll run a lint check.

```python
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
    duplicate_groups = []
    for comp in components:
        if len(comp) >= 3:
            group_paths = [paths[i] for i in sorted(comp)]
            duplicate_groups.append({"paths": group_paths})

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
        anomalies = [
            {"path": paths[i], "mean_distance": score}
            for i, score in anomalies_scores[:anomaly_top]
        ]

    report = {
        "duplicate_groups": duplicate_groups,
        "anomalies": anomalies,
    }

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



```

- Added the analyze command. It loads `embeddings.npy` and `filenames.txt` from `--index`, computes cosine similarities, finds near-duplicate groups via a thresholded graph, and ranks anomalies by mean distance to nearest neighbors.

What it outputs:
- A single JSON object with:
  - `duplicate_groups`: array of groups (size ≥ 3), each with `paths`.
  - `anomalies`: top `--anomaly-top` items, each with `path` and `mean_distance`.

How duplicates are computed:
- Build a graph where an edge exists if cosine similarity ≥ `--dup-threshold`; output connected components with 3+ nodes.

How anomalies are computed:
- For each image, compute mean cosine distance to its 10 nearest neighbors (or fewer if dataset is small), then return the top `--anomaly-top` with highest mean distance.

Run example:
```bash
python /home/jdbertron/repositories/ultrasound/embedlab.py analyze \
  --index /home/jdbertron/repositories/ultrasound/out \
  --dup-threshold 0.92 \
  --anomaly-top 10
```

```shellscript
python /home/jdbertron/repositories/ultrasound/embedlab.py analyze \
  --index /home/jdbertron/repositories/ultrasound/out \
  --dup-threshold 0.92 \
  --anomaly-top 10
```

---

**User**

The output of the analyze command should be json with an attribute "duplicate_groups" an array of file paths, and "anomalies" , an array of file paths. 

---

**Cursor**

I'll update the analyze output to match your format: `duplicate_groups` will be a list of lists of file paths, and `anomalies` will be a list of file paths. Then I'll run a lint check.

```python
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



```

- Updated analyze output shape per your spec.

Now it prints a single JSON object like:
```json
{
  "duplicate_groups": [
    ["/path/a.jpg", "/path/b.jpg", "/path/c.jpg"],
    ["/path/d.jpg", "/path/e.jpg", "/path/f.jpg", "/path/g.jpg"]
  ],
  "anomalies": [
    "/path/z1.jpg",
    "/path/z2.jpg",
    "/path/z3.jpg"
  ]
}
```

- Duplicate groups: list of groups, each a list of file paths.
- Anomalies: list of file paths only.

```json
{
  "duplicate_groups": [
    ["/path/a.jpg", "/path/b.jpg", "/path/c.jpg"],
    ["/path/d.jpg", "/path/e.jpg", "/path/f.jpg", "/path/g.jpg"]
  ],
  "anomalies": [
    "/path/z1.jpg",
    "/path/z2.jpg",
    "/path/z3.jpg"
  ]
}
```

---

**User**

Is there a place in the code where the embeddings could be normalized or are they automatically normalized by this process creating them ?

---

**Cursor**

I'll locate where embeddings are normalized in both the embed and search paths and cite the exact code lines.

- Embeddings are explicitly L2-normalized in both embed and search.

Embed normalization:
```221:235:/home/jdbertron/repositories/ultrasound/embedlab.py
with torch.no_grad():
    feats = model.get_image_features(**inputs)
feats = feats.cpu().numpy().astype(np.float32)
# Normalize to unit length for cosine similarity; use IP index
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
feats = feats / norms
embeddings.append(feats)
```

Search normalization:
```321:329:/home/jdbertron/repositories/ultrasound/embedlab.py
with torch.no_grad():
    feats = model.get_image_features(**inputs)
feats = feats.cpu().numpy().astype(np.float32)
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
feats = feats / norms
```

- Because we normalize before saving/adding to FAISS, the stored embeddings are already unit length, and cosine similarity is implemented via inner product on normalized vectors.

```python
with torch.no_grad():
    feats = model.get_image_features(**inputs)
feats = feats.cpu().numpy().astype(np.float32)
# Normalize to unit length for cosine similarity; use IP index
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
feats = feats / norms
embeddings.append(feats)
```

```python
with torch.no_grad():
    feats = model.get_image_features(**inputs)
feats = feats.cpu().numpy().astype(np.float32)
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
feats = feats / norms
```

