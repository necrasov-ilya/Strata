#!/usr/bin/env python3
"""Run deterministic held-out GSM8K and test paired accuracy noninferiority."""

import argparse
from decimal import Decimal
import json
from math import exp, fsum, lgamma, log, log1p
from pathlib import Path
import random
import re
from shutil import copyfile
import socket

from gigachat4_context import post, process, wait_for_server


FINAL = re.compile(r'(?m)^\s*####[ \t]+\$?(-?\d[\d,]*(?:\.\d+)?)\.?[ \t]*$')


def number(text):
    values = FINAL.findall(text)
    return Decimal(values[-1].replace(',', '')) if values else None


def jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def measure(args):
    rows = jsonl(args.dataset)
    excluded = set(json.loads(args.exclude.read_text())['gsm8k_test_rows']) if args.exclude else set()
    eligible = [i for i, row in enumerate(rows) if i not in excluded and number(row['answer']) is not None]
    ids = sorted(random.Random(args.seed).sample(eligible, args.count))
    sample = {'dataset': str(args.dataset.resolve()), 'seed': args.seed, 'gsm8k_test_rows': ids}
    reference_source = None
    models = [('reference', args.reference), ('candidate', args.candidate)]
    if args.reuse_reference:
        reference_source = args.reuse_reference.resolve()
        if json.loads((reference_source / 'sample.json').read_text()) != sample:
            raise ValueError(f'{reference_source}: reference sample differs')
        with (reference_source / 'reference.log').open() as log:
            if f"loading model '{args.reference.resolve()}'" not in log.read(4096):
                raise ValueError(f'{reference_source}: reference model differs')
        baseline = jsonl(reference_source / 'reference.jsonl')
        if [row['id'] for row in baseline] != ids or any(
            row['expected'] != str(number(rows[row['id']]['answer'])) or type(row['pass']) is not bool
            for row in baseline
        ):
            raise ValueError(f'{reference_source}: incomplete or invalid reference results')
        models.pop(0)

    args.output.mkdir(parents=True)
    (args.output / 'sample.json').write_text(json.dumps(sample, indent=2) + '\n')
    if reference_source:
        copyfile(reference_source / 'reference.jsonl', args.output / 'reference.jsonl')
        copyfile(reference_source / 'reference.log', args.output / 'reference.log')
        (args.output / 'reference-source.txt').write_text(str(reference_source) + '\n')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    url = f'http://127.0.0.1:{port}'
    for label, model in models:
        log_path = args.output / f'{label}.log'
        command = [str(args.server.resolve()), '-m', str(model.resolve()), '--host', '127.0.0.1', '--port', port,
                   '-c', '4096', '--fit', 'on', '--fit-ctx', '4096', '--fit-target', '1024', '--load-mode', 'none',
                   '-b', '1024', '-ub', '256', '-t', '12', '-tb', '12', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16',
                   '-np', '1', '--jinja', '--spec-type', 'none', '-lv', '4']
        print(f'{label}: {model.name}', flush=True)
        with process(command, log_path) as server, (args.output / f'{label}.jsonl').open('w') as results:
            wait_for_server(url, server, log_path)
            passed = 0
            for tested, index in enumerate(ids, 1):
                row = rows[index]
                reference = number(row['answer'])
                prompt = row['question'] + '\nSolve the problem and write the final number on its own line as #### <number>.'
                reply = post(url, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': prompt}],
                            'temperature': 0, 'seed': 902, 'cache_prompt': False, 'max_tokens': 1024,
                            'chat_template_kwargs': {'reasoning': False}})
                choice = reply['choices'][0]
                text = choice['message'].get('content') or ''
                complete = choice['finish_reason'] != 'length'
                correct = complete and number(text) == reference
                passed += correct
                results.write(json.dumps({'id': index, 'pass': correct, 'expected': str(reference), 'text': text,
                                          'finish': choice['finish_reason']}, ensure_ascii=False) + '\n')
                results.flush()
                if tested % 20 == 0 or tested == len(ids):
                    print(f'{label}: {passed}/{tested}', flush=True)
    return compare(args.output / 'reference.jsonl', args.output / 'candidate.jsonl', args.margin)


def binomial_upper(k, n, tail):
    if k == n:
        return 1.0
    coeff = [(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1)) for i in range(k + 1)]
    lo, hi = k / n, 1.0
    for _ in range(45):
        p = (lo + hi) / 2
        a, b = log(p), log1p(-p)
        cdf = fsum(exp(c + i * a + (n - i) * b) for i, c in enumerate(coeff))
        if cdf > tail:
            lo = p
        else:
            hi = p
    return hi


def compare(reference, candidate, margin):
    def keyed(path):
        rows = jsonl(path)
        result = {row['id']: row['pass'] for row in rows}
        if not result or len(rows) != len(result) or any(type(x) is not bool for x in result.values()):
            raise ValueError(f'{path}: expected uniquely keyed boolean results')
        return result

    a, b = keyed(reference), keyed(candidate)
    if a.keys() != b.keys():
        raise ValueError('reference and candidate IDs differ')
    n = len(a)
    losses = sum(a[i] and not b[i] for i in a)
    gains = sum(b[i] and not a[i] for i in a)
    # Simultaneous Clopper–Pearson bounds on the two discordant outcomes via Bonferroni.
    upper = binomial_upper(losses, n, .025) - (1 - binomial_upper(n - gains, n, .025))
    report = {'pairs': n, 'reference_correct': sum(a.values()), 'candidate_correct': sum(b.values()),
              'losses': losses, 'gains': gains, 'observed_loss_pp': 100 * (losses - gains) / n,
              'upper_95pct_loss_pp': 100 * upper, 'margin_pp': margin, 'pass': upper <= margin / 100}
    print(json.dumps(report, indent=2))
    return int(not report['pass'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--margin', type=float, default=2.0, help='maximum loss in percentage points')
    modes = parser.add_subparsers(dest='mode', required=True)
    run = modes.add_parser('run')
    for name in ('server', 'dataset', 'reference', 'candidate', 'output'):
        run.add_argument(name, type=Path)
    run.add_argument('--exclude', type=Path, help='prior GSM8K sample manifest')
    run.add_argument('--reuse-reference', type=Path, help='reuse a completed reference run with the same sample and model')
    run.add_argument('--count', type=int, default=240)
    run.add_argument('--seed', type=int, default=71123)
    summary = modes.add_parser('compare')
    summary.add_argument('reference', type=Path)
    summary.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if not 0 < args.margin < 100 or (args.mode == 'run' and args.count <= 0):
        parser.error('require a margin in (0, 100) and a positive count')
    return measure(args) if args.mode == 'run' else compare(args.reference, args.candidate, args.margin)


if __name__ == '__main__':
    raise SystemExit(main())
