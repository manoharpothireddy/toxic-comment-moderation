from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100
MAX_VOCAB_SIZE = 80_000
LSTM_UNITS = 96
BATCH_SIZE = 128
EPOCHS = 5

MODEL_PATH = ARTIFACT_DIR / "toxic_lstm_attention.keras"
TOKENIZER_PATH = ARTIFACT_DIR / "tokenizer.pkl"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"
MODERATION_LOG_PATH = LOG_DIR / "moderation_decisions.jsonl"
