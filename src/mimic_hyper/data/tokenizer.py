from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

from collections import Counter


@dataclass(frozen=True)
class Vocab:
    token_to_id: Dict[str, int]
    id_to_token: List[str]
    pad_id: int
    unk_id: int
    mask_id: int


class CodeTokenizer:
    """Vocabulary + encode/decode for medical code tokens."""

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
        reserved_tokens: Sequence[str] = (),
    ) -> "CodeTokenizer":
        ctr = Counter(tokens)

        # Reserve special tokens at the front for stable ids.
        id_to_token: List[str] = [pad_token, unk_token, mask_token, *list(reserved_tokens)]
        token_to_id: Dict[str, int] = {t: i for i, t in enumerate(id_to_token)}

        # Add all remaining tokens meeting min_freq, in frequency order for stability.
        for tok, freq in ctr.most_common():
            if tok in token_to_id:
                continue
            if freq < min_freq:
                continue
            token_to_id[tok] = len(id_to_token)
            id_to_token.append(tok)

        vocab = Vocab(
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            pad_id=token_to_id[pad_token],
            unk_id=token_to_id[unk_token],
            mask_id=token_to_id[mask_token],
        )
        return cls(vocab=vocab)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        t2i = self.vocab.token_to_id
        unk = self.vocab.unk_id
        return [t2i.get(t, unk) for t in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        out: List[str] = []
        for i in ids:
            if 0 <= int(i) < len(self.vocab.id_to_token):
                out.append(self.vocab.id_to_token[int(i)])
            else:
                out.append(self.vocab.id_to_token[self.vocab.unk_id])
        return out

    @property
    def pad_id(self) -> int:
        return self.vocab.pad_id

    @property
    def mask_id(self) -> int:
        return self.vocab.mask_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab.id_to_token)


