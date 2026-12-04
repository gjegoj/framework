"""Generate a tiny synthetic 3-class image dataset under `data/mock/` for local smoke runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 40, 40),
    "green": (40, 200, 60),
    "blue": (40, 80, 220),
}


def generate_mock_dataset(output_dir: Path, *, samples_per_class: int = 20, size: int = 64, seed: int = 42) -> Path:
    """Create synthetic RGB images and a `data.csv` manifest under `output_dir`."""
    rng = np.random.default_rng(seed)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for label, base_rgb in _CLASS_COLORS.items():
        base = np.array(base_rgb, dtype=np.int16)
        for idx in range(samples_per_class):
            noise = rng.integers(-25, 26, size=(size, size, 3), dtype=np.int16)
            pixels = np.clip(base + noise, 0, 255).astype(np.uint8)
            rel_path = Path("images") / f"{label}_{idx:03d}.png"
            Image.fromarray(pixels).save(output_dir / rel_path)
            rows.append({"image_path": rel_path.as_posix(), "label": label})

    manifest = output_dir / "data.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic classification dataset for smoke runs.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mock"))
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = generate_mock_dataset(
        args.output_dir,
        samples_per_class=args.samples_per_class,
        size=args.size,
        seed=args.seed,
    )
    print(f"Wrote {args.samples_per_class * len(_CLASS_COLORS)} mock samples to {manifest}")


if __name__ == "__main__":
    main()
