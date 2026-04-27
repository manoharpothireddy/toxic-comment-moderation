from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.config import EMBEDDING_DIM, MAX_VOCAB_SIZE


def load_glove_vectors(glove_path: str | Path, embedding_dim: int = EMBEDDING_DIM) -> dict[str, np.ndarray]:
    glove_path = Path(glove_path)
    vectors: dict[str, np.ndarray] = {}

    with glove_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            word = parts[0]
            values = parts[1:]
            if len(values) != embedding_dim:
                continue
            vectors[word] = np.asarray(values, dtype="float32")

    return vectors


def build_embedding_matrix(
    word_index: dict[str, int],
    glove_vectors: dict[str, np.ndarray],
    max_words: int = MAX_VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    vocab_size = min(max_words, len(word_index) + 1)
    rng = np.random.default_rng(seed=42)
    matrix = rng.normal(0.0, 0.05, size=(vocab_size, embedding_dim)).astype("float32")
    matrix[0] = np.zeros(embedding_dim, dtype="float32")

    for word, index in word_index.items():
        if index >= vocab_size:
            continue
        vector = glove_vectors.get(word)
        if vector is not None:
            matrix[index] = vector

    return matrix
