from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


@dataclass(frozen=True)
class Vocab:
    token_to_id: Dict[str, int]
    id_to_token: List[str]
    pad_id: int
    unk_id: int
    mask_id: int


class CodeTokenizer:
    """Vocabulary + encode/decode for medical codes (codes-only sequences)."""

    def __init__(self, vocab: Vocab) -> None:
        self.vocab = vocab

    @classmethod
    def build_from_tokens(
        cls,
        tokens: Iterable[str],
        min_freq: int = 1,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        mask_token: str = "[MASK]",
    ) -> "CodeTokenizer":
        # TODO: implement vocab building with frequency cutoff.
        raise NotImplementedError

    def encode(self, tokens: Sequence[str]) -> List[int]:
        # TODO: implement (use unk_id fallback).
        raise NotImplementedError

    def decode(self, ids: Sequence[int]) -> List[str]:
        # TODO: implement.
        raise NotImplementedError

    @property
    def pad_id(self) -> int:
        return self.vocab.pad_id

    @property
    def mask_id(self) -> int:
        return self.vocab.mask_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab.id_to_token)


