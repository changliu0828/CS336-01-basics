import argparse
import logging
import pickle

from cs336_basics import bpe


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("vocab_output_path", type=str)
    parser.add_argument("merges_output_path", type=str)
    parser.add_argument("vocab_size", type=int)
    parser.add_argument("special_tokens", type=str, nargs="+")
    args = parser.parse_args()
    vocab, merges = bpe.train_bpe(args.input_path, args.vocab_size, args.special_tokens)
    with open(args.vocab_output_path, "wb") as vocab_file:
        pickle.dump(vocab, vocab_file)
    with open(args.merges_output_path, "wb") as merges_file:
        pickle.dump(merges, merges_file)


if __name__ == "__main__":
    main()
