from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from model.architecture import build_lstm_attention_model, build_lstm_model
from model.glove import build_embedding_matrix, load_glove_vectors
from utils.config import BATCH_SIZE, LABELS, MAX_VOCAB_SIZE
from utils.text import build_tokenizer, vectorize_texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare LSTM variants and sequence lengths.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--glove-path", required=True)
    parser.add_argument("--sequence-lengths", nargs="+", type=int, default=[50, 75, 100])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--sample-size", type=int, default=30000)
    return parser.parse_args()


def timed_predict(model, x_val: np.ndarray, repeats: int = 5) -> tuple[np.ndarray, float, float]:
    model.predict(x_val[:1], verbose=0)
    started = time.perf_counter()
    predictions = None
    for _ in range(repeats):
        predictions = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0)
    elapsed = time.perf_counter() - started
    assert predictions is not None
    latency_ms_per_sample = elapsed * 1000 / (len(x_val) * repeats)
    throughput = (len(x_val) * repeats) / elapsed
    return predictions, latency_ms_per_sample, throughput


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.train_csv).dropna(subset=["comment_text"])
    if args.sample_size and len(df) > args.sample_size:
        df = df.sample(args.sample_size, random_state=42)

    texts = df["comment_text"].astype(str).tolist()
    y = df[LABELS].astype("float32").values
    x_train_text, x_val_text, y_train, y_val = train_test_split(
        texts,
        y,
        test_size=0.15,
        random_state=42,
    )

    tokenizer = build_tokenizer(x_train_text, max_words=MAX_VOCAB_SIZE)
    glove_vectors = load_glove_vectors(args.glove_path)
    embedding_matrix = build_embedding_matrix(tokenizer.word_index, glove_vectors)

    results = []
    for max_len in args.sequence_lengths:
        x_train = vectorize_texts(x_train_text, tokenizer, max_len=max_len)
        x_val = vectorize_texts(x_val_text, tokenizer, max_len=max_len)

        for model_type, builder in [
            ("lstm", build_lstm_model),
            ("lstm_attention", build_lstm_attention_model),
        ]:
            model = builder(embedding_matrix, max_len=max_len)
            model.fit(
                x_train,
                y_train,
                validation_split=0.1,
                epochs=args.epochs,
                batch_size=BATCH_SIZE,
                verbose=0,
            )
            predictions, latency_ms, throughput = timed_predict(model, x_val)
            result = {
                "model": model_type,
                "sequence_length": max_len,
                "macro_f1": round(float(f1_score(y_val, predictions >= 0.5, average="macro", zero_division=0)), 4),
                "micro_f1": round(float(f1_score(y_val, predictions >= 0.5, average="micro", zero_division=0)), 4),
                "latency_ms_per_sample": round(float(latency_ms), 4),
                "throughput_samples_per_sec": round(float(throughput), 2),
            }
            print(json.dumps(result))
            results.append(result)

    print(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main()
