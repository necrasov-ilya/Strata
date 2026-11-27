#!/usr/bin/env python3
"""Build and score a deterministic Russian long-context retrieval fixture."""

import argparse
import json
from pathlib import Path
import random
import re
import struct


MARKER = '<<GIGACHAT4_RECORDS>>'
NEEDLES = ('Кедр', 'Гранит', 'Маяк')
DEPTHS = (10, 50, 90)


def build(args, tokenizer, config):
    from jinja2 import Environment

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    rng = random.Random(args.seed)
    codes = rng.sample(range(100000, 1000000), len(NEEDLES))
    needle_tokens = [encode(f'\nКонтрольная запись: объект «{name}», проверочный код {code}.\n')
                     for name, code in zip(NEEDLES, codes)]
    user = (f'Ниже журнал склада.\n{MARKER}\n'
            'Назови проверочные коды объектов «Кедр», «Гранит» и «Маяк» именно в этом порядке. '
            'Ответь только тремя числами через пробел, без пояснений.')
    env = Environment(extensions=['jinja2.ext.loopcontrols'])
    template = env.from_string((args.tokenizer_dir / 'chat_template.jinja').read_text())
    prompt = template.render(messages=[{'role': 'user', 'content': user}], bos_token=config['bos_token'],
                             eos_token=config['eos_token'], add_generation_prompt=True, reasoning=False, tools=None)
    before, after = (encode(part) for part in prompt.split(MARKER))
    filler = encode(''.join(f'Запись {i}: партия {rng.randrange(100000, 1000000)} принята, '
                            f'упаковок {rng.randrange(17, 87)}. Склад и транспорт проверены.\n'
                            for i in range(max(128, max(args.contexts) // 14))))
    args.output.mkdir(parents=True, exist_ok=True)
    for cap in args.contexts:
        length = cap - 512
        ids = before.copy()
        pos = 0
        needles = []
        for depth, name, code, tokens in zip(DEPTHS, NEEDLES, codes, needle_tokens):
            target = length * depth // 100
            count = target - len(ids)
            ids.extend(filler[pos:pos + count])
            pos += count
            needles.append({'name': name, 'code': code, 'offset_tokens': len(ids)})
            ids.extend(tokens)
        ids.extend(filler[pos:pos + length - len(ids) - len(after)])
        ids.extend(after)
        if len(ids) != length:
            raise ValueError(f'filler cannot produce {length} tokens')
        base = args.output / str(cap)
        base.with_suffix('.i32').write_bytes(struct.pack(f'<{length}i', *ids))
        manifest = {'context': cap, 'prompt_tokens': length, 'seed': args.seed, 'needles': needles}
        base.with_suffix('.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        print(f'{cap}: {length} prompt tokens; depths {tuple(n["offset_tokens"] for n in needles)}')


def score(args, tokenizer, config):
    manifest = json.loads(args.manifest.read_text())
    ids = [int(value) for value in args.generated.read_text().strip().split(',')]
    eos = tokenizer.token_to_id(config['eos_token'])
    if eos in ids:
        ids = ids[:ids.index(eos)]
    answer = tokenizer.decode(ids, skip_special_tokens=True)
    expected = [str(n['code']) for n in manifest['needles']]
    actual = re.findall(r'\d+', answer)
    print(json.dumps({'prompt_tokens': manifest['prompt_tokens'], 'expected': expected, 'actual': actual,
                      'pass': actual == expected, 'text': answer}, ensure_ascii=False))
    return int(actual != expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer_dir', type=Path, help='official directory with tokenizer and chat template')
    modes = parser.add_subparsers(dest='mode', required=True)
    create = modes.add_parser('build')
    create.add_argument('output', type=Path)
    create.add_argument('contexts', nargs='+', type=int)
    create.add_argument('--seed', type=int, default=61502)
    check = modes.add_parser('score')
    check.add_argument('manifest', type=Path)
    check.add_argument('generated', type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer_dir / 'tokenizer.json'))
    config = json.loads((args.tokenizer_dir / 'tokenizer_config.json').read_text())
    if args.mode == 'score':
        return score(args, tokenizer, config)
    if min(args.contexts) < 2048:
        parser.error('contexts must be at least 2048 tokens')
    build(args, tokenizer, config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
