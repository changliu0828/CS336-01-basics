import math
import pickle
from collections.abc import Iterable, Iterator
from typing import Self

import regex as re

from cs336_basics.bpe import PAT, Pair, Pretoken


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[Pair], special_tokens: list[str] | None = None) -> None:
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.special_tokens = sorted(
            self.special_tokens, key=len, reverse=True
        )  # sort by length to match longest first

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

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer: str = ""
        special_token_pat = "|".join(re.escape(s) for s in self.special_tokens)
        special_token_pat = (
            f"({special_token_pat})" if special_token_pat else ""
        )  # wrap in parentheses to capture the special tokens

        for text in iterable:
            buffer += text
            segments = re.split(pattern=special_token_pat, string=buffer) if special_token_pat else [buffer]

            last_segment = segments[-1]
            matches = list(re.finditer(PAT, last_segment))

            if matches:
                last_match = matches[-1]
                cut_index = len(buffer) - len(last_segment) + last_match.start()
                if cut_index > 0:
                    to_encode = buffer[:cut_index]
                    buffer = buffer[cut_index:]
                    yield from self.encode(to_encode)

        if buffer:
            yield from self.encode(buffer)

    @classmethod
    def from_files(cls, vocab_path: str, merges_path: str, special_tokens: list[str] | None = None) -> Self:
        with open(vocab_path, "rb") as vocab_file:
            vocab = pickle.load(vocab_file)
        with open(merges_path, "rb") as merges_file:
            merges = pickle.load(merges_file)
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)
