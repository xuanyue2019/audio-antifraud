import hashlib
import re
from typing import Tuple

import torch


class HashedTokenizer:
    """Whitespace tokenizer with deterministic hashing to a fixed vocab size."""

    def __init__(self, vocab_size: int, max_tokens: int):
        if vocab_size <= 0 or max_tokens <= 0:
            raise ValueError("vocab_size and max_tokens must be positive.")
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens

    def _normalize(self, text: str) -> str:
        return text.lower()

    def _split(self, text: str):
        return re.findall(r"[\\w']+", text)

    def _hash_token(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.vocab_size

    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns padded token ids and mask tensors."""
        tokens = self._split(self._normalize(text))
        token_ids = torch.zeros(self.max_tokens, dtype=torch.long)
        mask = torch.zeros(self.max_tokens, dtype=torch.bool)
        for idx, token in enumerate(tokens[: self.max_tokens]):
            token_ids[idx] = self._hash_token(token)
            mask[idx] = True
        return token_ids, mask

