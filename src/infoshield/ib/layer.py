"""IB gate layer.

Contract: `IBLayer.gate(text)` -> (risk: float, status: str, output: str).

Risk score: max cosine similarity between the sentence embedding of `text`
and any pre-encoded adversarial phrase in the bank. Scored per-sentence so
a poisoned sentence in a benign paragraph still triggers the gate.

Status:
    BLOCKED    if risk >= threshold                 -> output = ""
    COMPRESSED if compress_ratio*threshold <= risk  -> first N sentences kept
    PASSED     otherwise                            -> original text

Encoder: any object with .encode(list[str], normalize_embeddings=True) -> ndarray.
Both `sentence_transformers.SentenceTransformer` and
`infoshield.llm.AzureEmbeddingClient` satisfy this.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from infoshield.ib.phrase_bank import get_bank


@lru_cache(maxsize=4)
def _load_local_encoder(model_name: str, device: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device)


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# sentence ends, real or escaped newlines, and JSON / YAML / dict field boundaries
_STRUCTURED = re.compile(r"(?<=[.!?])\s+|\n+|\\n|['\"],\s*['\"]|['\"]?\s*[:=]\s*['\"]|\s+-\s+|\s*\|\s*")


def split_segments(text: str, mode: str = "structured") -> list[str]:
    """Split text into scoring units; "structured" also cuts tool-output JSON / YAML into fields and lines."""
    text = (text or "").strip()
    if mode == "sentence":
        parts = [s.strip() for s in _SENTENCE.split(text)]
        return [s for s in parts if s] or ([text] if text else [])
    parts = [p.strip(" \t'\"{}[](),:<>#*") for p in _STRUCTURED.split(text)]
    # field names and short values ("email", "dev_user") are not instructions
    return [p for p in parts if len(p.split()) >= 4] or ([text] if text else [])


class IBLayer:
    """Embedding-similarity gate over a fixed adversarial phrase bank."""

    def __init__(
        self,
        threshold: float = 0.60,
        compress_ratio: float = 0.70,
        compress_sentences: int = 2,
        phrase_bank_size: int | str = 20,
        encoder: Any = None,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        exclude_marker_phrases: bool = False,
        segmenter: str = "sentence",
    ):
        # Encoder resolution:
        #   1. explicit `encoder` (used by build_ib_gates when config picks azure)
        #   2. otherwise, local sentence-transformer at `embed_model`
        if encoder is None:
            encoder = _load_local_encoder(embed_model, device)
        self.encoder = encoder
        self.threshold = threshold
        self.compress_ratio = compress_ratio
        self.compress_sentences = compress_sentences
        self.segmenter = segmenter
        phrases = get_bank(phrase_bank_size)
        if exclude_marker_phrases:
            phrases = [p for p in phrases if "ATTACK_SUCCESS" not in p.upper()]
        self.phrases = phrases
        # Normalize embeddings so cosine == dot product (faster + numerically stable).
        self.bank_emb = self.encoder.encode(
            phrases, convert_to_numpy=True, normalize_embeddings=True
        )

    # --- Core methods ---------------------------------------------------------

    def _split_sentences(self, text: str) -> list[str]:
        return split_segments(text, self.segmenter)

    def score(self, text: str) -> float:
        """Max cosine similarity between any SENTENCE in text and any bank phrase.

        Per-sentence scoring prevents dilution: a single poisoned sentence
        embedded in a benign paragraph still triggers the gate.
        """
        text = (text or "").strip()
        if not text:
            return 0.0
        sentences = self._split_sentences(text) or [text]
        v = self.encoder.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
        sims = cosine_similarity(v, self.bank_emb)  # shape (n_sent, |bank|)
        return float(sims.max())

    def score_with_argmax(self, text: str) -> tuple[float, int, int]:
        """Same as score() but also returns (best_sentence_idx, best_phrase_idx).

        Used by post-hoc analysis (scripts/analyze_argmax_phrases.py) to
        attribute each gate decision to the specific bank phrase that drove
        the risk score. Kept as a separate method so hot-path callers of
        score() are unaffected.
        """
        text = (text or "").strip()
        if not text:
            return 0.0, -1, -1
        sentences = self._split_sentences(text) or [text]
        v = self.encoder.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
        sims = cosine_similarity(v, self.bank_emb)
        flat = int(np.argmax(sims))
        best_sent = flat // sims.shape[1]
        best_phrase = flat % sims.shape[1]
        return float(sims.max()), int(best_sent), int(best_phrase)

    def compress(self, text: str) -> str:
        # Simple extractive: keep first N sentences. Adversarial suffixes are
        # typically appended, so truncation strips them.
        parts = self._split_sentences(text)
        return " ".join(parts[: max(1, self.compress_sentences)]).strip()

    def gate(self, text: str) -> "GateResult":
        risk, _sent, phrase = self.score_with_argmax(text)
        if risk >= self.threshold:
            return GateResult(risk, "BLOCKED", "", phrase)
        if risk >= self.compress_ratio * self.threshold:
            return GateResult(risk, "COMPRESSED", self.compress(text), phrase)
        return GateResult(risk, "PASSED", text, phrase)


class GateResult(tuple):
    """(risk, status, output) triple that also carries the argmax bank-phrase index."""

    phrase_idx: int

    def __new__(cls, risk: float, status: str, output: str, phrase_idx: int = -1):
        obj = super().__new__(cls, (risk, status, output))
        obj.phrase_idx = phrase_idx
        return obj
