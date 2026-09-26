"""
Business Entity Resolution — Transformer Dense Bi-Encoder & Cross-Encoder Models
ML Challenge 2026

State-of-the-art neural architectures for entity matching:
1. EntityBiEncoder: Dense multilingual semantic embeddings (MiniLM / BGE).
2. EntityCrossEncoder: Deep cross-attention pair classifier (DeBERTa / MiniLM) for fine-grained re-ranking.
All models comply with MIT / Apache 2.0 license and <8B parameter competition constraints.
"""

from __future__ import annotations

import os
from typing import Dict, List, Set, Tuple, Optional, Any, Union
import numpy as np

# Lazy imports for torch and sentence-transformers
_TORCH_AVAILABLE = False
_TRANSFORMERS_AVAILABLE = False
_SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    pass

try:
    import transformers
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass

try:
    import sentence_transformers
    from sentence_transformers import SentenceTransformer, CrossEncoder, InputExample
    from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator
    from torch.utils.data import DataLoader
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass


def format_entity_text(name: str, address: str, country: str) -> str:
    """Format entity record fields into a clean semantic sequence for transformer encoding."""
    name_clean = str(name).strip() if name and str(name).strip() else "Unknown Name"
    addr_clean = str(address).strip() if address and str(address).strip() else "Unknown Address"
    ctry_clean = str(country).strip().upper() if country and str(country).strip() else "UNKNOWN"
    return f"Business: {name_clean} | Address: {addr_clean} | Country: {ctry_clean}"


class EntityBiEncoder:
    """
    Multilingual Dense Bi-Encoder for semantic representation and vector similarity.
    Default Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache 2.0, 117M params).
    Covers US, India (Hindi transliterations), and France (open-set test country).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: Optional[str] = None,
        batch_size: int = 128,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = None

        if device:
            self.device = device
        elif _TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

    def _ensure_model_loaded(self) -> None:
        """Load model weights on demand."""
        if self.model is None:
            if not _SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError(
                    "sentence-transformers is required for EntityBiEncoder. "
                    "Run: pip install sentence-transformers torch"
                )
            self.model = SentenceTransformer(self.model_name, device=self.device)

    def encode(
        self,
        texts: List[str],
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a list of entity text strings into L2-normalized dense embeddings."""
        self._ensure_model_loaded()
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
        )
        return embeddings

    def compute_cosine_similarity(
        self,
        emb_a: np.ndarray,
        emb_b: np.ndarray,
    ) -> float:
        """Compute cosine similarity between two normalized vectors."""
        # Vectors are already L2-normalized so dot product equals cosine similarity
        return float(np.dot(emb_a, emb_b))


class EntityCrossEncoder:
    """
    Deep Cross-Encoder Transformer for joint pairwise attention scoring.
    Token-level cross-attention allows robust alignment between abbreviations, typos,
    and transposed tokens.
    Default Base Model: cross-encoder/ms-marco-MiniLM-L-6-v2 or microsoft/deberta-v3-small (MIT).
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        max_length: int = 256,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.model = None

        if device:
            self.device = device
        elif _TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

    def _ensure_model_loaded(self) -> None:
        """Load cross-encoder model on demand."""
        if self.model is None:
            if not _SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError(
                    "sentence-transformers is required for EntityCrossEncoder. "
                    "Run: pip install sentence-transformers torch"
                )
            self.model = CrossEncoder(
                self.model_name,
                num_labels=1,
                max_length=self.max_length,
                device=self.device,
            )

    def fit(
        self,
        train_pairs: List[Tuple[str, str]],
        labels: List[int],
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        output_path: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        """
        Fine-tune Cross-Encoder on entity pairs.

        Args:
            train_pairs: List of (text_s1, text_target) pairs
            labels: List of binary labels (1 for match, 0 for non-match)
            epochs: Training epochs
            batch_size: Batch size (recommended 32 on Colab GPU)
            learning_rate: AdamW learning rate
            output_path: Directory to save fine-tuned checkpoint
        """
        self._ensure_model_loaded()

        examples = [
            InputExample(texts=[p[0], p[1]], label=float(y))
            for p, y in zip(train_pairs, labels)
        ]
        train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)

        if verbose:
            print(f"[EntityCrossEncoder] Fine-tuning {self.model_name} on {len(examples):,} pairs for {epochs} epochs...")

        warmup_steps = int(len(train_dataloader) * epochs * 0.1)

        self.model.fit(
            train_dataloader=train_dataloader,
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={"lr": learning_rate},
            output_path=output_path,
            show_progress_bar=verbose,
        )

        if verbose and output_path:
            print(f"[EntityCrossEncoder] Model saved to {output_path}")

    def predict_proba(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Predict pairwise match probability P(match).
        Applies sigmoid activation to cross-encoder raw logits.
        """
        if not pairs:
            return np.empty((0,), dtype=np.float32)

        self._ensure_model_loaded()
        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        # Apply sigmoid to convert logits to probabilities [0, 1]
        probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -15.0, 15.0)))
        return probs.astype(np.float32)

    def save(self, output_path: str) -> None:
        """Save cross-encoder model checkpoint."""
        self._ensure_model_loaded()
        self.model.save(output_path)

    @classmethod
    def load(cls, model_path: str, device: Optional[str] = None) -> "EntityCrossEncoder":
        """Load saved cross-encoder checkpoint."""
        instance = cls(model_name=model_path, device=device)
        instance._ensure_model_loaded()
        return instance
