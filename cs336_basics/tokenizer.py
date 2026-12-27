from cs336_basics.bpe import Pair, Pretoken, PAT
from typing import Iterable
import regex as re
from itertools import pairwise
import math


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[Pair], special_tokens: list[str] | None = None) -> None:
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.special_tokens = sorted(self.special_tokens, key=len, reverse=True)  # sort by length to match longest first

        # if special token is not in vocab, add it to vocab
        for special_token in self.special_tokens:
            special_token_bytes = special_token.encode("utf-8")
            if special_token_bytes not in vocab.values():
                self.vocab[len(self.vocab)] = special_token_bytes

        self._reverse_vocab = {v: k for k, v in self.vocab.items()}
        self._merge_lookup = {pair: i for i, pair in enumerate(self.merges)}

    def _encode_pretoken(self, pretoken: Pretoken) -> list[int]:
        merged_pretoken = list(pretoken)
        while True:
            chosen_rank = math.inf
            chosen_index = -1
            for i in range(len(merged_pretoken) - 1):
                pair = (merged_pretoken[i], merged_pretoken[i + 1])
                pair_rank = self._merge_lookup.get(pair, None)
                if pair_rank is not None and pair_rank < chosen_rank:
                    chosen_rank = pair_rank
                    chosen_index = i
            if chosen_rank == math.inf:
                break
            else:
                merged_pretoken[chosen_index] = merged_pretoken[chosen_index] + merged_pretoken[chosen_index + 1]
                merged_pretoken.pop(chosen_index + 1)

        return [self._reverse_vocab[x] for x in merged_pretoken]

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        special_token_pat = "|".join(re.escape(s) for s in self.special_tokens)
        special_token_pat = (
            f"({special_token_pat})" if special_token_pat else ""
        )  # wrap in parentheses to capture the special tokens
        segments = re.split(pattern=special_token_pat, string=text) if special_token_pat else [text]
        for seg in segments:
            if seg in self.special_tokens:
                tokens.append(self._reverse_vocab[seg.encode("utf-8")])
                continue
            for match in re.finditer(PAT, seg):
                pretoken = tuple(bytes([x]) for x in match.group().encode("utf-8"))
                tokens.extend(self._encode_pretoken(pretoken))

        return tokens

    def decode(self, tokens: list[int]) -> str:
        return b"".join([self.vocab[token] for token in tokens]).decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        raise NotImplementedError("encode_iterable is not implemented yet")

    @classmethod
    def from_files(cls, vocab_path: str, merges_path: str, special_tokens: list[str] | None = None) -> "Tokenizer":
        raise NotImplementedError("from_file is not implemented yet")
