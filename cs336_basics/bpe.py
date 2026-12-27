import logging
import os
import time
from itertools import pairwise
from multiprocessing import Pool

import regex as re

logger = logging.getLogger(__name__)
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
BYTE_VOCAB_SIZE = 256
Pretoken = tuple[bytes, ...]
Pair = tuple[bytes, bytes]


def _find_chunk_boundaries(input_path: str | os.PathLike[str], special_tokens: list[str]) -> list[int]:
    with open(input_path, "rb") as file:
        file_size = os.path.getsize(input_path)
        num_chunks = os.cpu_count() or 1
        chunk_size = file_size // num_chunks
        pre_boundaries = [i * chunk_size for i in range(num_chunks + 1)]
        pre_boundaries.append(file_size)
        mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
        chunk_boundaries = [0]

        for i in range(1, len(pre_boundaries) - 1):
            position = pre_boundaries[i]
            file.seek(position)
            while position < pre_boundaries[i + 1]:
                chunk = file.read(mini_chunk_size)
                found_at = -1
                for st in special_tokens:
                    split_special_token = st.encode("utf-8")
                    found_at = chunk.find(split_special_token)
                    if found_at != -1:
                        chunk_boundaries.append(position + found_at)
                        break
                if found_at != -1:
                    break
                position += mini_chunk_size
        chunk_boundaries.append(file_size)

    return sorted(set(chunk_boundaries))


def _add_vocab(vocab: dict[int, bytes], token: bytes) -> None:
    vocab[len(vocab)] = token


def _init_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    vocab: dict[int, bytes] = {}
    for i in range(BYTE_VOCAB_SIZE):  # initialize all bytes
        _add_vocab(vocab, bytes([i]))
    for special_token in special_tokens:  # initialize all special_tokens
        _add_vocab(vocab, special_token.encode("utf-8"))
    return vocab


def _pretokenize_chunk(
    input_path: str | os.PathLike[str], special_tokens: list[str], start: int, end: int
) -> dict[Pretoken, int]:
    pretoken_counts: dict[Pretoken, int] = {}
    with open(input_path, "rb") as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8")
    special_token_pat = "|".join(re.escape(s) for s in special_tokens)
    segments = re.split(pattern=special_token_pat, string=text) if special_token_pat else [text]
    for seg in segments:
        for match in re.finditer(PAT, seg):
            pretoken = tuple(bytes([x]) for x in match.group().encode("utf-8"))
            pretoken_counts[pretoken] = pretoken_counts.get(pretoken, 0) + 1
    return pretoken_counts


def _pretokenize(input_path: str | os.PathLike[str], special_tokens: list[str]) -> dict[Pretoken, int]:
    pretoken_counts: dict[Pretoken, int] = {}
    chunk_boundaries = _find_chunk_boundaries(input_path, special_tokens)
    with Pool(processes=os.cpu_count()) as pool:
        pretoken_counts_chunks = pool.starmap(
            _pretokenize_chunk,
            [
                (input_path, special_tokens, boundary_start, boundary_end)
                for boundary_start, boundary_end in pairwise(chunk_boundaries)
            ],
        )

    for pretoken_counts_chunk in pretoken_counts_chunks:
        for pretoken, count in pretoken_counts_chunk.items():
            pretoken_counts[pretoken] = pretoken_counts.get(pretoken, 0) + count
    return pretoken_counts


def _count_pairs(pretoken_counts: dict[Pretoken, int]) -> tuple[dict[Pair, int], dict[Pair, set[Pretoken]]]:
    pair_counts: dict[Pair, int] = {}
    pair_to_pretokens: dict[Pair, set[Pretoken]] = {}
    for pretoken, count in pretoken_counts.items():
        for pair in pairwise(pretoken):
            pair_counts[pair] = pair_counts.get(pair, 0) + count
            pair_to_pretokens.setdefault(pair, set()).add(pretoken)
    return pair_counts, pair_to_pretokens


def _merge_pretoken(pretoken: Pretoken, merge: Pair) -> Pretoken:
    i = 0
    merged_pretoken = []
    while i < len(pretoken):
        if i + 1 < len(pretoken) and merge == (pretoken[i], pretoken[i + 1]):
            merged_pretoken.append(pretoken[i] + pretoken[i + 1])
            i += 1
        else:
            merged_pretoken.append(pretoken[i])
        i += 1

    return tuple(merged_pretoken)


def _learn_merge(pretoken_counts: dict[Pretoken, int], max_merges: int) -> list[Pair]:
    merges: list[Pair] = []
    cur_pretoken_counts = pretoken_counts.copy()
    pair_counts, pair_to_pretokens = _count_pairs(cur_pretoken_counts)

    while len(merges) < max_merges and len(pair_counts) > 0:
        # compare by count, then lexicographically
        selected_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(selected_pair)

        for pretoken in pair_to_pretokens[selected_pair].copy():
            count = cur_pretoken_counts[pretoken]
            merged_pretoken = _merge_pretoken(pretoken, selected_pair)
            for pair in pairwise(pretoken):
                pair_counts[pair] -= count
                pair_to_pretokens[pair].discard(pretoken)
            for pair in pairwise(merged_pretoken):
                pair_counts[pair] = pair_counts.get(pair, 0) + count
                pair_to_pretokens.setdefault(pair, set()).add(merged_pretoken)
            for pair in pairwise(pretoken):
                if pair in pair_counts and pair_counts[pair] == 0:
                    pair_counts.pop(pair)
                    pair_to_pretokens.pop(pair)
            cur_pretoken_counts[merged_pretoken] = count
            cur_pretoken_counts.pop(pretoken)

    return merges


def train_bpe(
    input_path: str | os.PathLike[str], vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[Pair]]:
    # validate input parameters
    if len(special_tokens) != len(set(special_tokens)):
        raise ValueError(f"special_tokens must be unique, but got {special_tokens}")
    if vocab_size < BYTE_VOCAB_SIZE + len(special_tokens):
        raise ValueError(
            f"vocab_size ({vocab_size}) must be at least BYTE_VOCAB_SIZE + len(special_tokens) ({BYTE_VOCAB_SIZE + len(special_tokens)})"
        )
    start_time = time.perf_counter()
    vocab = _init_vocab(special_tokens)
    logger.info(f"Step1: finished after {time.perf_counter() - start_time:.1f}s. initialized vocab size:{len(vocab)}")
    pretoken_counts = _pretokenize(input_path, special_tokens)
    logger.info(
        f"Step2: finished after {time.perf_counter() - start_time:.1f}s. Pre-tokenized input file and counted {len(pretoken_counts)} unique pre-tokens."
    )
    merges = _learn_merge(pretoken_counts, vocab_size - len(vocab))
    logger.info(
        f"Step3: finished after {time.perf_counter() - start_time:.1f}s. Learned {len(merges)} merges to reach the desired vocab size of {vocab_size}."
    )
    for merge in merges:
        _add_vocab(vocab, merge[0] + merge[1])

    return vocab, merges
