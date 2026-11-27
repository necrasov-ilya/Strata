#!/usr/bin/env python3
"""Record cold-context llama.cpp timings and raw-token fixtures for GigaChat4."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import random
import re
import socket
import struct
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


def request(url, path, data=None, timeout=300):
    body = None if data is None else json.dumps(data).encode()
    return urlopen(Request(url + path, data=body, headers={'Content-Type': 'application/json'}), timeout=timeout)


def post(url, path, data):
    with request(url, path, data) as response:
        return json.load(response)


def prompts(url, length, repeats):
    suffix = '\n\nСоставь подробный отчёт по работе склада, укажи типичные действия и возможные улучшения.\nОтчёт:'
    ending = post(url, '/tokenize', {'content': suffix})['tokens']
    for seed in range(204, 205 + repeats):
        rng = random.Random(seed)
        body = '\n'.join(f'Запись {i:03d}: смена приняла контейнер {rng.randrange(100000, 1000000)}. '
                         f'На складе {rng.randrange(17, 87)} упаковок. Проверка завершена, связь с диспетчером установлена.'
                         for i in range(max(900, length // 23)))
        ids = post(url, '/tokenize', {'content': body, 'add_special': True})['tokens']
        prefix_length = length - len(ending)
        if len(ids) < prefix_length or prefix_length <= 0:
            raise ValueError(f'Context fixture cannot produce {length} prompt tokens')
        yield seed, ids[:prefix_length] + ending


def stream(url, tokens, count):
    start = monotonic()
    first = None
    completion = []
    timings = None
    with request(url, '/completion', {'prompt': tokens, 'stream': True, 'cache_prompt': False,
                                      'ignore_eos': True, 'return_tokens': True, 'n_predict': count,
                                      'temperature': 0, 'seed': 902}) as response:
        for line in response:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                continue
            chunk = json.loads(line[6:])
            if chunk.get('content') and first is None:
                first = monotonic() - start
            completion.extend(chunk.get('tokens') or [])
            if chunk.get('stop'):
                timings = chunk['timings']
    if not (first is not None and timings and len(completion) == count
            and (timings['prompt_n'], timings['cache_n'], timings['predicted_n']) == (len(tokens), 0, count)):
        raise ValueError(f'Invalid completion: first={first}, timings={timings}, output_tokens={len(completion)}')
    return {'first_text_s': first, 'generated_ids': completion, **timings}


@contextmanager
def process(command, output):
    with output.open('w') as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def wait_for_server(url, server, log):
    deadline = monotonic() + 600
    while server.poll() is None and monotonic() < deadline:
        try:
            with request(url, '/health', timeout=2) as response:
                if json.load(response)['status'] == 'ok':
                    return
        except (TimeoutError, URLError):
            sleep(1)
    raise RuntimeError(f'Server failed to become ready: {log}')


def read_memory(log, samples, context):
    text = log.read_text()
    if not re.search(rf'\bn_ctx_slot = {context}\b', text):
        raise ValueError(f'{log}: context did not match request')
    weights = re.findall(r'\bload_tensors:\s+(\S+) model buffer size =\s+([\d.]+) MiB', text)
    if not any(device == 'CUDA0' for device, _ in weights):
        raise ValueError(f'{log}: no GPU model buffer')
    with samples.open() as file:
        peak = max(int(row[1]) for row in csv.reader(file))
    return {'gpu_weights_mib': sum(float(size) for device, size in weights if device == 'CUDA0'),
            'host_weights_mib': sum(float(size) for device, size in weights if device != 'CUDA0'),
            'peak_vram_mib': peak}


def run(args, model, context, cache):
    root = args.output / f'{model.stem}-{context}-{cache}'
    root.mkdir()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = str(sock.getsockname()[1])
    url = 'http://127.0.0.1:' + port
    log = root / 'server.log'
    samples = root / 'vram.csv'
    command = [str(args.server), '-m', str(model), '--load-mode', 'none', '--host', '127.0.0.1', '--port', port,
               '--fit', 'on', '--fit-target', '1024', '--fit-ctx', str(context), '-c', str(context),
               '-b', '1024', '-ub', '256', '-t', '12', '-tb', '12', '-fa', 'on', '-ctk', cache, '-ctv', cache,
               '-np', '1', '--spec-type', 'none', '-lv', '4']
    monitor = ['nvidia-smi', '-i', '0', '--query-gpu=timestamp,memory.used', '--format=csv,noheader,nounits', '-lms', '250']
    rows = []
    with process(monitor, samples), process(command, log) as server:
        wait_for_server(url, server, log)
        print(f'{root.name}: ready', flush=True)
        for seed, tokens in prompts(url, context - 512, args.repeats):
            row = stream(url, tokens, args.generated)
            if seed == 204:
                continue
            (root / f'prompt-{seed}.i32').write_bytes(struct.pack(f'<{len(tokens)}i', *tokens))
            rows.append({'seed': seed, **row})
            print(f'{root.name}: seed {seed}, {row["first_text_s"]:.2f}s first text, '
                  f'{row["predicted_per_second"]:.2f} tok/s decode', flush=True)
    memory = read_memory(log, samples, context)
    result = {'model': str(model), 'model_bytes': model.stat().st_size, 'context': context,
              'cache_requested': cache, 'command': command, **memory, 'requests': rows}
    (root / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('server', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('models', type=Path, nargs='+')
    p.add_argument('--contexts', type=int, nargs='+', default=[16384, 32768, 65536])
    p.add_argument('--cache', nargs='+', choices=('f16', 'q8_0', 'q4_0'), default=['q8_0'])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--generated', type=int, default=128)
    args = p.parse_args()
    if args.repeats < 1 or not 1 <= args.generated <= 512 or min(args.contexts) < 1024:
        p.error('require repeats >= 1, 1–512 generated tokens and contexts >= 1024')
    args.output.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        for model in args.models:
            for cache in args.cache:
                run(args, model, context, cache)


if __name__ == '__main__':
    main()
