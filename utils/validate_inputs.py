from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils.config import EMBEDDING_DIM, LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate training CSV and GloVe 100d inputs.")
    parser.add_argument("--train-csv", default="data/train.csv")
    parser.add_argument("--glove-path", default="data/glove.6B.100d.txt")
    return parser.parse_args()


def validate_train_csv(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Training CSV not found: {path}")

    sample = pd.read_csv(path, nrows=5)
    required = {"comment_text", *LABELS}
    missing = required - set(sample.columns)
    if missing:
        raise ValueError(f"Training CSV is missing columns: {sorted(missing)}")


def validate_glove(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline().strip().split()

    if len(first_line) != EMBEDDING_DIM + 1:
        raise ValueError(
            f"Expected GloVe {EMBEDDING_DIM}d vectors, but first row has {len(first_line) - 1} dimensions."
        )


def main() -> None:
    args = parse_args()
    train_csv = Path(args.train_csv)
    glove_path = Path(args.glove_path)

    validate_train_csv(train_csv)
    validate_glove(glove_path)
    print("Training inputs are valid.")


if __name__ == "__main__":
    main()
