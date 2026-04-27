from __future__ import annotations

import json
import pickle

import numpy as np

from model.architecture import build_lstm_attention_model
from utils.config import ARTIFACT_DIR, LABELS, METADATA_PATH, MODEL_PATH, TOKENIZER_PATH
from utils.text import build_tokenizer, vectorize_texts


DEMO_COMMENTS = [
    "thanks for your thoughtful explanation",
    "this is helpful and respectful",
    "i disagree but appreciate your work",
    "you are an idiot and nobody likes you",
    "shut up you disgusting fool",
    "i will hurt you if you post again",
    "that comment is obscene and insulting",
    "people like you do not belong here",
]

DEMO_TARGETS = np.asarray(
    [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 1, 0, 0],
        [1, 0, 1, 0, 1, 0],
        [1, 0, 0, 0, 0, 1],
    ],
    dtype="float32",
)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(DEMO_COMMENTS, max_words=2000)
    x_train = vectorize_texts(DEMO_COMMENTS, tokenizer, max_len=100)

    vocab_size = min(2000, len(tokenizer.word_index) + 1)
    rng = np.random.default_rng(seed=7)
    embedding_matrix = rng.normal(0.0, 0.05, size=(vocab_size, 100)).astype("float32")
    embedding_matrix[0] = 0.0

    model = build_lstm_attention_model(embedding_matrix, max_len=100, lstm_units=32)
    model.fit(x_train, DEMO_TARGETS, epochs=8, batch_size=4, verbose=0)
    model.save(MODEL_PATH)

    with TOKENIZER_PATH.open("wb") as handle:
        pickle.dump(tokenizer, handle)

    METADATA_PATH.write_text(
        json.dumps(
            {
                "labels": LABELS,
                "max_sequence_length": 100,
                "max_vocab_size": 2000,
                "model_type": "demo_lstm_attention",
                "warning": (
                    "Demo artifacts use random embeddings and a tiny synthetic dataset. "
                    "Use model/train.py with glove.6B.100d.txt for production/research results."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Demo artifacts written to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
