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


def stream(url, tokens, count, timeout=300):
    start = monotonic()
    first = None
    completion = []
    timings = None
    with request(url, '/completion', {'prompt': tokens, 'stream': True, 'cache_prompt': False,
                                      'ignore_eos': True, 'return_tokens': True, 'n_predict': count,
                                      'temperature': 0, 'seed': 902}, timeout=timeout) as response:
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
    arm = f'-mtp{args.mtp}' if args.mtp else ''
    root = args.output / f'{model.stem}-{context}-{cache}{arm}'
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
               '-np', '1', '--spec-type', 'draft-mtp' if args.mtp else 'none', '-lv', '4']
    if args.mtp:
        command += ['--spec-draft-n-max', str(args.mtp)]
    monitor = ['nvidia-smi', '-i', '0', '--query-gpu=timestamp,memory.used', '--format=csv,noheader,nounits', '-lms', '250']
    rows = []
    with process(monitor, samples), process(command, log) as server:
        wait_for_server(url, server, log)
        print(f'{root.name}: ready', flush=True)
        if args.fixtures:
            raw = (args.fixtures / f'{context}.i32').read_bytes()
            if len(raw) != 4 * (context - 512):
                raise ValueError(f'{context}: expected exactly {context - 512} input tokens')
            tokens = struct.unpack(f'<{len(raw) // 4}i', raw)
            stream(url, tokens[:256], min(args.generated, 16))
            inputs = [(205, tokens)]
        else:
            inputs = prompts(url, context - 512, args.repeats)
        for seed, tokens in inputs:
            row = stream(url, tokens, args.generated, args.request_timeout)
            if seed == 204:
                continue
            (root / f'prompt-{seed}.i32').write_bytes(struct.pack(f'<{len(tokens)}i', *tokens))
            rows.append({'seed': seed, **row})
            print(f'{root.name}: seed {seed}, {row["first_text_s"]:.2f}s first text, '
                  f'{row["predicted_per_second"]:.2f} tok/s decode', flush=True)
    memory = read_memory(log, samples, context)
    if args.mtp:
        drafts = re.findall(r'draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)',
                            log.read_text())
        if len(drafts) not in (len(rows), len(rows) + 1):
            raise ValueError(f'{log}: missing speculative acceptance measurements')
        for row, (accepted, drafted, mean_length) in zip(rows, drafts[-len(rows):]):
            row.update(draft_accepted=int(accepted), draft_generated=int(drafted), draft_mean_length=float(mean_length))
            print(f'{root.name}: seed {row["seed"]}, accepted {accepted}/{drafted}, mean block {mean_length}', flush=True)
    result = {'model': str(model), 'model_bytes': model.stat().st_size, 'context': context,
              'cache_requested': cache, 'mtp': args.mtp, 'command': command, **memory, 'requests': rows}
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
    p.add_argument('--mtp', type=int, default=0, help='benchmark bundled NextN with up to N proposed tokens (0 disables)')
    p.add_argument('--fixtures', type=Path, help='replay one exact <context>.i32 fixture per context')
    p.add_argument('--request-timeout', type=float, default=300, help='request read timeout in seconds')
    args = p.parse_args()
    if args.repeats < 1 or not 1 <= args.generated <= 512 or min(args.contexts) < 1024 or args.request_timeout <= 0:
        p.error('require repeats >= 1, 1–512 generated tokens, contexts >= 1024 and positive request timeout')
    if args.fixtures and args.repeats != 1:
        p.error('--fixtures is a single exact request per variant; use --repeats 1')
    if not 0 <= args.mtp <= 7:
        p.error('--mtp must be between 0 and 7')
    args.output.mkdir(parents=True, exist_ok=True)
    for context in args.contexts:
        for model in args.models:
            for cache in args.cache:
                run(args, model, context, cache)


if __name__ == '__main__':
    main()
