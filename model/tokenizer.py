"""Tokenizers (encoding only — no knowledge retrieval).

CharTokenizer: byte-level alphabet fitted on the TRAINING PREFIX only.
Held-out bytes outside the alphabet map to UNK (id 0). Frozen WU4 policy
(recomputed from the actual split; vocabulary leakage is tested in tests).

WordTokenizer: whitespace/punctuation word tokenizer for the Part VIII
output-head study at V = 4096. Vocabulary = top (V-1) frequent words of the
training prefix + UNK. Deterministic given the prefix.

_SmallTokenizer: fixed 33-symbol fallback alphabet for offline smoke tests.
"""
from __future__ import annotations

import re
import numpy as np


class CharTokenizer:
    def __init__(self):
        self.vocab = 0
        self.id_of = {}
        self.alphabet = []

    def fit(self, prefix: bytes):
        alphabet = sorted(set(prefix))
        # id 0 = UNK (for held-out bytes outside the train alphabet)
        self.id_of = {b: i + 1 for i, b in enumerate(alphabet)}
        self.vocab = len(alphabet) + 1
        self.alphabet = alphabet
        return self

    def encode(self, data: bytes) -> np.ndarray:
        unk = 0
        return np.array([self.id_of.get(b, unk) for b in data], dtype=np.int32)

    def decode(self, ids) -> bytes:
        inv = {v: k for k, v in self.id_of.items()}
        inv[0] = ord("?")
        return bytes(inv[int(i)] for i in ids)


class WordTokenizer:
    _pat = re.compile(rb"[A-Za-z']+|[.,!?;:]")

    def __init__(self, vocab_size: int):
        self.target_vocab = vocab_size
        self.vocab = 0
        self.id_of = {}

    def fit(self, prefix: bytes):
        words = self._pat.findall(prefix)
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: self.target_vocab - 1]
        self.id_of = {w: i + 1 for i, (w, _) in enumerate(top)}
        self.vocab = len(top) + 1
        self.kept = counts
        self.total_words = len(words)
        return self

    def encode(self, data: bytes) -> np.ndarray:
        unk = 0
        return np.array([self.id_of.get(w, unk) for w in self._pat.findall(data)],
                        dtype=np.int32)

    def unk_rate(self, data: bytes) -> float:
        words = self._pat.findall(data)
        if not words:
            return 0.0
        n_unk = sum(1 for w in words if w not in self.id_of)
        return n_unk / len(words)


class _SmallTokenizer:
    """Fixed 33-symbol alphabet for offline smoke tests (no corpus needed)."""

    def __init__(self):
        self.id_of = {bytes([c]): i + 1 for i, c in enumerate(
            b"abcdefghijklmnopqrstuvwxyz .!,'?")}
        self.vocab = len(self.id_of) + 1

    def encode(self, data: bytes) -> np.ndarray:
        return np.array([self.id_of.get(bytes([b]), 0) for b in data], dtype=np.int32)

    def decode(self, ids) -> bytes:
        inv = {v: k for k, v in self.id_of.items()}
        inv[0] = b"?"
        return b"".join(inv[int(i)] for i in ids)
