#!/usr/bin/env python3
"""Compare matching little-endian float32 GigaChat4 logit rows."""

import argparse
from array import array
import math
from pathlib import Path
import sys


def load(path):
    values = array('f')
    values.frombytes(path.read_bytes())
    if sys.byteorder != 'little':
        values.byteswap()
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError(f'{path}: missing or nonfinite logits')
    return values


def compare(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError(f'Vocabulary size differs: {len(reference)} vs {len(candidate)}')
    top_ref = max(range(len(reference)), key=reference.__getitem__)
    top_got = max(range(len(candidate)), key=candidate.__getitem__)
    max_ref, max_got = reference[top_ref], candidate[top_got]
    exp_ref = [math.exp(value - max_ref) for value in reference]
    norm_ref = math.fsum(exp_ref)
    norm_got = math.fsum(math.exp(value - max_got) for value in candidate)
    shift = max_got - max_ref + math.log(norm_got / norm_ref)
    kl = math.fsum(weight * (a - b + shift) for weight, a, b in zip(exp_ref, reference, candidate)) / norm_ref
    max_delta = max(abs(a - b) for a, b in zip(reference, candidate))
    rms_delta = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(reference, candidate)) / len(reference))
    return top_ref, top_got, max(0.0, kl), max_delta, rms_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--max-kl', type=float)
    args = parser.parse_args()
    a, b, kl, max_delta, rms_delta = compare(load(args.reference), load(args.candidate))
    print(f'top1={a}/{b} KL(reference||candidate)={kl:.8g} max_abs={max_delta:.8g} rms_abs={rms_delta:.8g}')
    if args.max_kl is not None and (a != b or kl > args.max_kl):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
