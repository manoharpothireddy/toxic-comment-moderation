from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from model.attention import AttentionLayer
from utils.config import EMBEDDING_DIM, LABELS, LSTM_UNITS, MAX_SEQUENCE_LENGTH


def build_lstm_model(
    embedding_matrix,
    max_len: int = MAX_SEQUENCE_LENGTH,
    lstm_units: int = LSTM_UNITS,
    trainable_embeddings: bool = False,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(max_len,), name="tokens")
    x = layers.Embedding(
        input_dim=embedding_matrix.shape[0],
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        mask_zero=True,
        trainable=trainable_embeddings,
        name="glove_embedding",
    )(inputs)
    x = layers.SpatialDropout1D(0.15)(x)
    x = layers.LSTM(lstm_units, dropout=0.15, recurrent_dropout=0.0, name="lstm")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(LABELS), activation="sigmoid", name="labels")(x)

    model = tf.keras.Model(inputs, outputs, name="lstm_baseline")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", multi_label=True, name="pr_auc")],
    )
    return model


def build_lstm_attention_model(
    embedding_matrix,
    max_len: int = MAX_SEQUENCE_LENGTH,
    lstm_units: int = LSTM_UNITS,
    trainable_embeddings: bool = False,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(max_len,), name="tokens")
    x = layers.Embedding(
        input_dim=embedding_matrix.shape[0],
        output_dim=EMBEDDING_DIM,
        weights=[embedding_matrix],
        mask_zero=True,
        trainable=trainable_embeddings,
        name="glove_embedding",
    )(inputs)
    x = layers.SpatialDropout1D(0.15)(x)
    x = layers.LSTM(
        lstm_units,
        return_sequences=True,
        dropout=0.15,
        recurrent_dropout=0.0,
        name="lstm",
    )(x)
    x = AttentionLayer(name="attention")(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(LABELS), activation="sigmoid", name="labels")(x)

    model = tf.keras.Model(inputs, outputs, name="lstm_attention")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", multi_label=True, name="pr_auc")],
    )
    return model
