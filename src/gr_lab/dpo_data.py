"""Phase 2-W2: Hard-negative selection (same-prefix high-scoring errors) & Random-DPO control pairing."""

from __future__ import annotations

import random
import re
from typing import Sequence

_SID_TOKEN_RE = re.compile(r"<[a-z]+_\d+>")


def split_sid_tokens(sid_str: str) -> list[str]:
    """Split '<a_12><b_34><c_56><d_0>' into ['<a_12>', '<b_34>', '<c_56>', '<d_0>']."""
    return _SID_TOKEN_RE.findall(sid_str)


def shared_prefix_len(sid_a: str, sid_b: str) -> int:
    """Count leading matching Semantic ID tokens between two items."""
    toks_a = split_sid_tokens(sid_a)
    toks_b = split_sid_tokens(sid_b)
    matched = 0
    for a, b in zip(toks_a, toks_b):
        if a == b:
            matched += 1
        else:
            break
    return matched


def select_hard_negative(
    beam_candidates: Sequence[str],
    target_sid: str,
    valid_sids: set[str] | None = None,
) -> tuple[str | None, int]:
    """Pick the highest-scoring wrong Beam candidate, preferring 1-2 shared leading prefix tokens.

    `beam_candidates` must be ordered from highest to lowest Beam Search score.
    Returns (selected_rejected_sid, shared_prefix_length).
    """
    wrong_candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()

    for rank, cand in enumerate(beam_candidates):
        if cand == target_sid or cand in seen:
            continue
        if valid_sids is not None and cand not in valid_sids:
            continue
        seen.add(cand)
        prefix_len = shared_prefix_len(cand, target_sid)
        # Priority: prefer sharing >=1 leading prefix token (1-2 levels), then highest beam score (lowest rank)
        has_shared_prefix = 1 if prefix_len >= 1 else 0
        wrong_candidates.append((has_shared_prefix, prefix_len, -rank, cand))

    if not wrong_candidates:
        return None, 0

    # Sort descending by (has_shared_prefix, prefix_len, -rank)
    wrong_candidates.sort(reverse=True)
    _, best_prefix_len, _, best_cand = wrong_candidates[0]
    return best_cand, best_prefix_len


def sample_random_negative(
    all_sids: Sequence[str],
    target_sid: str,
    rng: random.Random,
) -> str:
    """Sample a random valid Semantic ID different from target_sid for Random-DPO control."""
    if len(all_sids) < 2:
        raise ValueError("商品词表数量不足，无法采样随机负样本")
    while True:
        cand = all_sids[rng.randrange(len(all_sids))]
        if cand != target_sid:
            return cand
