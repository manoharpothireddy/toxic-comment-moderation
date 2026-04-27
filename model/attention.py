from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="toxic_moderation")
class AttentionLayer(layers.Layer):
    """Single-vector additive attention over LSTM hidden states."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score = layers.Dense(1, use_bias=False)

    def call(self, inputs, mask=None):
        logits = self.score(inputs)

        if mask is not None:
            mask = tf.cast(mask, logits.dtype)
            logits += (1.0 - tf.expand_dims(mask, axis=-1)) * -1e9

        weights = tf.nn.softmax(logits, axis=1)
        return tf.reduce_sum(inputs * weights, axis=1)

    def compute_mask(self, inputs, mask=None):
        return None
