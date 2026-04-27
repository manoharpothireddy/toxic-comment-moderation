from __future__ import annotations

import json
import pickle
import threading
from pathlib import Path

import numpy as np
import tensorflow as tf

from model.attention import AttentionLayer
from utils.config import LABELS, MAX_SEQUENCE_LENGTH, METADATA_PATH, MODEL_PATH, TOKENIZER_PATH
from utils.text import vectorize_texts, vectorize_with_tokens


class ToxicCommentModerationEngine:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        tokenizer_path: Path = TOKENIZER_PATH,
        metadata_path: Path = METADATA_PATH,
    ):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.metadata_path = metadata_path
        self.model: tf.keras.Model | None = None
        self.explain_model: tf.keras.Model | None = None
        self.attention_layer: AttentionLayer | None = None
        self._compiled_predict = None
        self._compiled_explain = None
        self.tokenizer = None
        self.labels = LABELS
        self.max_len = MAX_SEQUENCE_LENGTH
        self._predict_lock = threading.Lock()

    def load(self) -> None:
        if not self.model_path.exists() or not self.tokenizer_path.exists():
            raise FileNotFoundError(
                "Missing model artifacts. Train first with model/train.py or provide artifacts/ files."
            )

        if self.metadata_path.exists():
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.labels = metadata.get("labels", LABELS)
            self.max_len = int(metadata.get("max_sequence_length", MAX_SEQUENCE_LENGTH))

        with self.tokenizer_path.open("rb") as handle:
            self.tokenizer = pickle.load(handle)

        self.model = tf.keras.models.load_model(
            self.model_path,
            custom_objects={"AttentionLayer": AttentionLayer},
            compile=False,
        )
        self._configure_explainability()
        self._configure_compiled_inference()

    def _configure_explainability(self) -> None:
        if self.model is None:
            return

        try:
            lstm_output = self.model.get_layer("lstm").output
            self.attention_layer = self.model.get_layer("attention")
            self.explain_model = tf.keras.Model(self.model.input, [self.model.output, lstm_output])
        except ValueError:
            self.attention_layer = None
            self.explain_model = None

    def _configure_compiled_inference(self) -> None:
        if self.model is None:
            return

        @tf.function(reduce_retracing=True)
        def compiled_predict(features):
            return self.model(features, training=False)

        self._compiled_predict = compiled_predict

        if self.explain_model is None or self.attention_layer is None:
            return

        @tf.function(reduce_retracing=True)
        def compiled_explain(features):
            scores, lstm_outputs = self.explain_model(features, training=False)
            logits = self.attention_layer.score(lstm_outputs)
            mask = tf.cast(tf.not_equal(features, 0), logits.dtype)
            logits += (1.0 - tf.expand_dims(mask, axis=-1)) * -1e9
            weights = tf.nn.softmax(logits, axis=1)
            return scores, weights

        self._compiled_explain = compiled_explain

    def warm_up(self) -> None:
        self.predict("warm up moderation request")

    def predict(self, text: str) -> dict[str, float]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Moderation engine has not been loaded.")

        features = vectorize_texts([text], self.tokenizer, max_len=self.max_len)
        # Keras predict is generally thread-safe for inference, but the lock avoids
        # graph/session edge cases across constrained free-tier workers.
        with self._predict_lock:
            if self._compiled_predict is not None:
                scores = self._compiled_predict(tf.convert_to_tensor(features)).numpy()[0]
            else:
                scores = self.model(features, training=False).numpy()[0]

        scores = np.clip(scores, 0.0, 1.0)
        return {
            label: round(float(score), 6)
            for label, score in zip(self.labels, scores, strict=True)
        }

    def predict_with_explanation(self, text: str, top_k: int = 8) -> dict[str, object]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Moderation engine has not been loaded.")

        features, tokens = vectorize_with_tokens(text, self.tokenizer, max_len=self.max_len)

        with self._predict_lock:
            if self._compiled_explain is not None:
                scores, weights_tensor = self._compiled_explain(tf.convert_to_tensor(features))
                weights = weights_tensor.numpy()[0, :, 0]
            else:
                scores = self.model(features, training=False)
                weights = np.zeros(self.max_len, dtype="float32")

        clipped_scores = np.clip(scores.numpy()[0], 0.0, 1.0)
        labels = {
            label: round(float(score), 6)
            for label, score in zip(self.labels, clipped_scores, strict=True)
        }

        return {
            "labels": labels,
            "important_tokens": self._top_attention_tokens(tokens, weights, top_k=top_k),
        }

    def _attention_weights(self, features: np.ndarray, lstm_outputs) -> np.ndarray:
        assert self.attention_layer is not None

        logits = self.attention_layer.score(lstm_outputs)
        mask = tf.cast(tf.not_equal(features, 0), logits.dtype)
        logits += (1.0 - tf.expand_dims(mask, axis=-1)) * -1e9
        weights = tf.nn.softmax(logits, axis=1).numpy()[0, :, 0]
        return weights

    def _top_attention_tokens(
        self,
        tokens: list[str],
        weights: np.ndarray,
        top_k: int,
    ) -> list[dict[str, float | str]]:
        token_weights = [
            {"word": token, "weight": round(float(weights[index]), 6)}
            for index, token in enumerate(tokens[: self.max_len])
            if index < len(weights)
        ]
        token_weights.sort(key=lambda item: item["weight"], reverse=True)
        return token_weights[:top_k]
