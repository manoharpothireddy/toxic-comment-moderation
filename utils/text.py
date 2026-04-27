from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from utils.config import MAX_SEQUENCE_LENGTH, MAX_VOCAB_SIZE


_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_USER_RE = re.compile(r"@\w+")
_NON_TEXT_RE = re.compile(r"[^a-z0-9!?'\s]")
_REPEATED_CHAR_RE = re.compile(r"([a-z])\1{2,}")
_SPACE_RE = re.compile(r"\s+")

_SLANG_MAP = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "ya": "you",
    "stfu": "shut up",
    "wtf": "what the fuck",
    "fkn": "fucking",
    "fk": "fuck",
    "fck": "fuck",
    "idiottt": "idiot",
}


def clean_text(text: str) -> str:
    """Fast deterministic cleaning shared by training and inference."""
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" url ", text)
    text = _USER_RE.sub(" user ", text)
    text = _NON_TEXT_RE.sub(" ", text)
    text = _REPEATED_CHAR_RE.sub(r"\1\1", text)
    tokens = [_SLANG_MAP.get(token, token) for token in _SPACE_RE.sub(" ", text).strip().split()]
    return " ".join(tokens)


def clean_texts(texts: Iterable[str]) -> list[str]:
    return [clean_text(str(text)) for text in texts]


def tokenize_text(text: str) -> list[str]:
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []


def build_tokenizer(texts: Iterable[str], max_words: int = MAX_VOCAB_SIZE) -> Tokenizer:
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>", filters="")
    tokenizer.fit_on_texts(clean_texts(texts))
    return tokenizer


def vectorize_texts(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    max_len: int = MAX_SEQUENCE_LENGTH,
) -> np.ndarray:
    cleaned = clean_texts(texts)
    sequences = tokenizer.texts_to_sequences(cleaned)
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")


def vectorize_with_tokens(
    text: str,
    tokenizer: Tokenizer,
    max_len: int = MAX_SEQUENCE_LENGTH,
) -> tuple[np.ndarray, list[str]]:
    tokens = tokenize_text(text)[:max_len]
    sequence = tokenizer.texts_to_sequences([" ".join(tokens)])[0]
    features = pad_sequences([sequence], maxlen=max_len, padding="post", truncating="post")
    return features, tokens
