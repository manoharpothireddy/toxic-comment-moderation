from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from model.architecture import build_lstm_attention_model, build_lstm_model
from model.glove import build_embedding_matrix, load_glove_vectors
from utils.config import (
    ARTIFACT_DIR,
    BATCH_SIZE,
    EPOCHS,
    LABELS,
    MAX_SEQUENCE_LENGTH,
    MAX_VOCAB_SIZE,
    METADATA_PATH,
    MODEL_PATH,
    TOKENIZER_PATH,
)
from utils.text import build_tokenizer, vectorize_texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train toxic comment LSTM models.")
    parser.add_argument("--train-csv", required=True, help="CSV with comment_text and label columns.")
    parser.add_argument("--glove-path", required=True, help="Path to glove.6B.100d.txt.")
    parser.add_argument("--model-type", choices=["lstm", "attention"], default="attention")
    parser.add_argument("--max-len", type=int, default=MAX_SEQUENCE_LENGTH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output-model", default=str(MODEL_PATH))
    return parser.parse_args()


def find_best_thresholds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for index, label in enumerate(LABELS):
        best_threshold = 0.5
        best_f1 = 0.0
        for threshold in np.arange(0.1, 0.91, 0.05):
            score = f1_score(y_true[:, index], y_pred[:, index] >= threshold, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)
        thresholds[label] = round(best_threshold, 2)
    return thresholds


def main() -> None:
    args = parse_args()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.train_csv)
    missing = {"comment_text", *LABELS} - set(df.columns)
    if missing:
        raise ValueError(f"Training CSV is missing required columns: {sorted(missing)}")

    texts = df["comment_text"].fillna("").astype(str).tolist()
    targets = df[LABELS].astype("float32").values

    x_train_text, x_val_text, y_train, y_val = train_test_split(
        texts,
        targets,
        test_size=0.1,
        random_state=42,
        stratify=df["toxic"] if df["toxic"].nunique() > 1 else None,
    )

    tokenizer = build_tokenizer(x_train_text, max_words=MAX_VOCAB_SIZE)
    x_train = vectorize_texts(x_train_text, tokenizer, max_len=args.max_len)
    x_val = vectorize_texts(x_val_text, tokenizer, max_len=args.max_len)

    glove_vectors = load_glove_vectors(args.glove_path)
    embedding_matrix = build_embedding_matrix(tokenizer.word_index, glove_vectors)

    if args.model_type == "attention":
        model = build_lstm_attention_model(embedding_matrix, max_len=args.max_len)
    else:
        model = build_lstm_model(embedding_matrix, max_len=args.max_len)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-5,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    val_pred = model.predict(x_val, batch_size=args.batch_size, verbose=0)
    thresholds = find_best_thresholds(y_val, val_pred)
    macro_f1 = f1_score(y_val, val_pred >= 0.5, average="macro", zero_division=0)
    micro_f1 = f1_score(y_val, val_pred >= 0.5, average="micro", zero_division=0)

    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_model)

    with TOKENIZER_PATH.open("wb") as handle:
        pickle.dump(tokenizer, handle)

    metadata = {
        "labels": LABELS,
        "max_sequence_length": args.max_len,
        "max_vocab_size": MAX_VOCAB_SIZE,
        "model_type": args.model_type,
        "decision_thresholds": thresholds,
        "validation_macro_f1_at_0_5": float(macro_f1),
        "validation_micro_f1_at_0_5": float(micro_f1),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
