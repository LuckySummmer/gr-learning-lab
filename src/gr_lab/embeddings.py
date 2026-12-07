"""Item text embedding extraction (BGE-small) and Text+Collaborative fusion (RedGR Innovation 1)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def encode_items_bge(
    item_meta_path: str | Path,
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 128,
    device: str | None = None,
) -> np.ndarray:
    """Encode item_meta.jsonl text descriptions with BGE-small into L2-normalized float32 embeddings."""
    rows = [
        json.loads(line)
        for line in Path(item_meta_path).open("r", encoding="utf-8")
        if line.strip()
    ]
    rows.sort(key=lambda r: int(r["item_id"]))
    texts = [r["text"] for r in rows]

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "需要安装 sentence-transformers: pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return emb.astype(np.float32)


def fuse_text_and_collab_embeddings(
    text_emb: np.ndarray,
    collab_emb: np.ndarray,
    text_weight: float = 0.5,
) -> np.ndarray:
    """Fuse L2-normalized text and collaborative embeddings via weighted concatenation.

    Using [sqrt(w) * norm(text), sqrt(1-w) * norm(collab)] keeps unit L2 norm while
    controlling the relative Euclidean distance contribution of semantic vs collaborative signals.
    """
    if not (0.0 <= text_weight <= 1.0):
        raise ValueError(f"text_weight 必须在 [0, 1] 之间，实际为 {text_weight}")
    t = l2_normalize(text_emb)
    c = l2_normalize(collab_emb)
    if t.shape[0] != c.shape[0]:
        raise ValueError(f"商品数不一致: text={t.shape[0]}, collab={c.shape[0]}")

    fused = np.concatenate(
        [np.sqrt(text_weight) * t, np.sqrt(1.0 - text_weight) * c],
        axis=1,
    ).astype(np.float32)
    return l2_normalize(fused)
