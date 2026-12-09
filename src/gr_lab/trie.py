"""Reusable Prefix Trie for 100% valid Semantic ID constrained Beam Search on Decoder-only LLMs."""

from __future__ import annotations

from typing import Any, Callable, Sequence


class SemanticIDTrie:
    """Prefix tree of valid tokenized Semantic IDs (each ending with eos_token_id)."""

    def __init__(self, token_sequences: Sequence[Sequence[int]], eos_token_id: int) -> None:
        self.eos_token_id = int(eos_token_id)
        self.root: dict[int, Any] = {}
        for seq in token_sequences:
            node = self.root
            for tok in seq:
                node = node.setdefault(int(tok), {})
            node.setdefault(self.eos_token_id, {})

    def allowed_next_tokens(self, generated_prefix: Sequence[int]) -> list[int]:
        """Return valid next token IDs given ONLY the newly generated tokens after the prompt."""
        node = self.root
        for tok in generated_prefix:
            tok_int = int(tok)
            if tok_int not in node:
                return [self.eos_token_id]
            node = node[tok_int]
        allowed = list(node.keys())
        return allowed if allowed else [self.eos_token_id]

    def make_prefix_allowed_tokens_fn(self, prompt_length: int) -> Callable[[int, Any], list[int]]:
        """Build HuggingFace `prefix_allowed_tokens_fn(batch_id, input_ids)` for decoder-only generation."""

        def _fn(_batch_id: int, input_ids: Any) -> list[int]:
            seq = input_ids.tolist() if hasattr(input_ids, "tolist") else list(input_ids)
            generated = seq[prompt_length:]
            return self.allowed_next_tokens(generated)

        return _fn
