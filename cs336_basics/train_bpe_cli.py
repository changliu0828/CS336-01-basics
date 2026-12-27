import argparse
import pickle
import logging
from cs336_basics import bpe


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str)
    parser.add_argument("output_path", type=str)
    parser.add_argument("vocab_size", type=int)
    parser.add_argument("special_tokens", type=str, nargs="+")
    args = parser.parse_args()
    vocab, merges = bpe.train_bpe(args.input_path, args.vocab_size, args.special_tokens)
    pickle.dump((vocab, merges), open(args.output_path, "wb"))


if __name__ == "__main__":
    main()
