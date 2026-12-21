import os
import regex as re
from itertools import pairwise

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
BYTE_VOCAB_SIZE = 256


def _add_vocab(vocab: dict[int, bytes], token: bytes) -> None:
    vocab[len(vocab)] = token


def _init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}
    for i in range(BYTE_VOCAB_SIZE):  # initialize all bytes
        _add_vocab(vocab, bytes([i]))
    for special_token in special_tokens:  # initialize all special_tokens
        _add_vocab(vocab, special_token.encode("utf-8"))
    return vocab


def _pretokenize(text: str, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:
    pretoken_counts: dict[tuple[bytes, ...], int] = {}
    special_token_pat = "|".join(re.escape(s) for s in special_tokens)
    segments = re.split(pattern=special_token_pat, string=text) if special_token_pat else [text]
    for seg in segments:
        for match in re.finditer(PAT, seg):
            pretoken = tuple(bytes([x]) for x in match.group().encode("utf-8"))
            pretoken_counts[pretoken] = pretoken_counts.get(pretoken, 0) + 1
    return pretoken_counts


def _count_pairs(pretoken_counts: dict[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    pair_counts: dict[tuple[bytes, bytes], int] = {}
    for pretoken, count in pretoken_counts.items():
        for pair in pairwise(pretoken):
            pair_counts[pair] = pair_counts.get(pair, 0) + count
    return pair_counts


def _merge(
    vocab: dict[int, bytes], vocab_size: int, pretoken_counts: dict[tuple[bytes, ...], int]
) -> list[tuple[bytes, bytes]]:
    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size:
        pair_counts = _count_pairs(pretoken_counts)
        if len(pair_counts) == 0:
            break

        # compare by count, then lexicographically
        selected_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

        new_pretoken_counts: dict[tuple[bytes, ...], int] = {}
        for pretoken, count in pretoken_counts.items():
            new_pretoken: list[bytes] = []
            i = 0
            while i < len(pretoken):
                if i < len(pretoken) - 1 and selected_pair == (pretoken[i], pretoken[i + 1]):
                    new_pretoken.append(pretoken[i] + pretoken[i + 1])
                    i += 2  # skip next one
                else:
                    new_pretoken.append(pretoken[i])
                    i += 1
            new_pretoken_counts[tuple(new_pretoken)] = count
        pretoken_counts = new_pretoken_counts
        _add_vocab(vocab, selected_pair[0] + selected_pair[1])

        merges.append(selected_pair)
    return merges


def run_train_bpe(
    input_path: str | os.PathLike[str], vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # validate ipput parameters
    if len(special_tokens) != len(set(special_tokens)):
        raise ValueError(f"special_tokens must be unique, but got {special_tokens}")
    if vocab_size < BYTE_VOCAB_SIZE + len(special_tokens):
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least BYTE_VOCAB_SIZE + len(special_tokens) ({BYTE_VOCAB_SIZE + len(special_tokens)})"
        )

    vocab = _init_vocab(special_tokens)

    with open(input_path, encoding="utf-8") as f:
        text = f.read()
    pretoken_counts = _pretokenize(text, special_tokens)
    merges = _merge(vocab, vocab_size, pretoken_counts)
    return (vocab, merges)
