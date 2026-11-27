#!/usr/bin/env python3
"""Replay archived GigaChat4 llama.cpp prompts with the native Strata runner."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
from time import monotonic

from gigachat4_context import process


MONITOR = ['nvidia-smi', '-i', '0', '--query-gpu=timestamp,memory.used',
           '--format=csv,noheader,nounits', '-lms', '250']
TIMING_NOTES = {
    'native_prefill': 'prompt_s spans prompt evaluations, excluding model load, optional warmup and first token selection.',
    'native_decode': 'decode_s starts just before first token selection and ends after the final selection '
                     'and token ID formatting. decode_tok_s counts the N−1 emitted tokens after prompt logits, '
                     'including all drafting, verification and commit time when MTP is enabled.',
    'reference_prefill': 'llama.cpp /completion prompt_ms spans server prompt processing start through '
                         'the first sampled token. first_text_s includes request and streaming overhead '
                         'and is not used in the throughput comparison.',
    'reference_decode': 'llama.cpp /completion predicted_ms spans the first to final sampled tokens; '
                        'predicted_per_second counts the N−1 tokens after the first sample.',
    'throughput': 'Rates are paired by archived seed and use each engine’s reported timing boundaries. '
                  'Native starts a fresh process per seed and can warm up on an untimed prompt prefix, then '
                  'resets inference state before measurement. The reference warmed up on a separate request; '
                  'its measured prompts were uncached.',
    'memory': 'Peaks are sampled absolute memory.used for GPU 0, not process-only allocations. '
              'The reference peak spans its full archived variant, even when replaying a subset.',
}


def archive_int(command, flag):
    try:
        return int(command[command.index(flag) + 1])
    except (IndexError, ValueError) as error:
        raise ValueError(f'archived server command must contain {flag} followed by an integer') from error


def rate(value):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f'invalid throughput: {value}')
    return value


def read_native(stdout, stderr, prompt_n, output_n):
    generated = [int(value) for value in stdout.read_text(encoding='ascii').strip().split(',')]
    log = stderr.read_text(encoding='utf-8', errors='replace').splitlines()
    lines = [line for line in log if line.startswith('prompt_tokens=')]
    if len(lines) != 1 or len(generated) != output_n or any(token < 0 for token in generated):
        raise ValueError(f'{stdout}, {stderr}: missing timing line or invalid generated token IDs')
    fields = dict(field.split('=', 1) for field in lines[0].split())
    if (int(fields['prompt_tokens']), int(fields['decode_tokens'])) != (prompt_n, output_n):
        raise ValueError(f'{stderr}: reported token counts do not match the archived request')
    prompt_s, decode_s = float(fields['prompt_s']), float(fields['decode_s'])
    if not (isfinite(prompt_s) and prompt_s > 0 and isfinite(decode_s) and decode_s >= 0):
        raise ValueError(f'{stderr}: invalid elapsed times')
    details = {key: float(value) for line in log
               if line.startswith(('weights_gpu_mib=', 'graph_gpu_mib=', 'mtp_draft_generated=', 'dflash2_draft_generated='))
               for key, value in (field.split('=', 1) for field in line.split())}
    return {'prompt_tokens': prompt_n, 'prompt_s': prompt_s, 'prompt_tok_s': rate(fields['prompt_tok_s']),
            'decode_tokens': output_n, 'decode_tokens_after_prompt': output_n - 1, 'decode_s': decode_s,
            'decode_tok_s': rate(fields['decode_tok_s']) if output_n > 1 else None, 'generated_ids': generated,
            **details}


def peak_vram(path):
    try:
        with path.open(newline='', encoding='utf-8') as stream:
            return max(int(used) for _, used in csv.reader(stream))
    except ValueError as error:
        raise ValueError(f'{path}: missing or invalid nvidia-smi samples') from error


def paired_rates(rows, native_field, reference_field):
    pairs = [(row['native'][native_field], rate(row['reference'][reference_field]))
             for row in rows if row['native'][native_field] is not None]
    return {'pairs': len(pairs),
            'native_median_tok_s': median(native for native, _ in pairs) if pairs else None,
            'reference_median_tok_s': median(reference for _, reference in pairs) if pairs else None,
            'median_native_over_reference': median(native / reference for native, reference in pairs) if pairs else None}


def run_request(root, source, request, base_command, context):
    seed = request['seed']
    prompt_n, output_n = request['prompt_n'], request['predicted_n']
    reference_ids = request['generated_ids']
    archived_prompt = source / f'prompt-{seed}.i32'
    prompt = root / archived_prompt.name
    raw_prompt = archived_prompt.read_bytes()
    if (prompt_n <= 0 or output_n <= 0 or prompt_n + output_n > context or request['cache_n'] != 0
            or len(raw_prompt) != 4 * prompt_n or len(reference_ids) != output_n):
        raise ValueError(f'{archived_prompt}: inconsistent prompt, context or generation counts')
    prompt.write_bytes(raw_prompt)
    command = [*base_command, '--tokens', str(prompt), '--generate', str(output_n)]
    stdout, stderr, samples = (root / f'{seed}.{ext}' for ext in ('tokens', 'log', 'vram.csv'))
    print(f'{root.name}: replaying seed {seed} ({prompt_n} + {output_n} tokens)', flush=True)
    with process(MONITOR, samples) as monitor, stdout.open('wb') as out, stderr.open('wb') as log:
        start = monotonic()
        result = subprocess.run(command, stdout=out, stderr=log)
        wall_s = monotonic() - start
        if result.returncode:
            raise RuntimeError(f'native runner exited with status {result.returncode}: {stderr}')
        if monitor.poll() is not None:
            raise RuntimeError(f'nvidia-smi stopped before the runner completed: {samples}')
    native = read_native(stdout, stderr, prompt_n, output_n)
    prefix = next((i for i, (actual, expected) in enumerate(zip(native['generated_ids'], reference_ids))
                   if actual != expected), output_n)
    print(f'{root.name}: seed {seed} matches {prefix}/{output_n} output IDs from the start', flush=True)
    return {'seed': seed, 'prompt_archive_path': str(archived_prompt), 'prompt_file': prompt.name,
            'prompt_sha256': sha256(raw_prompt).hexdigest(), 'command': command,
            'stdout': stdout.name, 'stderr': stderr.name, 'vram_samples': samples.name,
            'peak_vram_mib': peak_vram(samples), 'process_wall_s': wall_s, 'reference': request, 'native': native,
            'matching_prefix_tokens': prefix, 'exact_match': prefix == output_n}


def run_variant(args, source):
    archive_path = source / 'metrics.json'
    raw_archive = archive_path.read_bytes()
    archive = json.loads(raw_archive)
    context, requests = archive['context'], archive['requests']
    if not requests or len({row['seed'] for row in requests}) != len(requests):
        raise ValueError(f'{archive_path}: expected nonempty requests with unique seeds')
    if args.repeats is not None:
        if args.repeats > len(requests):
            raise ValueError(f'{archive_path}: only {len(requests)} archived repeats')
        requests = requests[:args.repeats]
    model = (args.candidate_model or args.model or Path(archive['model'])).resolve()
    model_bytes = model.stat().st_size
    if args.candidate_model is None and model_bytes != archive['model_bytes']:
        raise ValueError(f'{model}: size {model_bytes} differs from archived model size {archive["model_bytes"]}')

    server = archive['command']
    batch, threads = archive_int(server, '-ub'), archive_int(server, '-t')
    if threads != archive_int(server, '-tb'):
        raise ValueError(f'{archive_path}: reference batch and decode thread counts must match')
    archived_reserve = archive_int(server, '--fit-target')
    reserve = archived_reserve if args.reserve_mib is None else args.reserve_mib
    kv = args.kv or archive['cache_requested']
    if kv == 'f16' and args.kv_rotation != 'off':
        raise ValueError(f'{archive_path}: KV rotation requires a quantized native cache')
    if not (0 < batch <= min(context, 512) and threads > 0 and reserve >= 0):
        raise ValueError(f'{archive_path}: reference batch, threads or headroom incompatible with the native CLI')
    base_command = [str(args.native), '--model', str(model), '--context', str(context), '--gpu', '0',
                    '--batch', str(batch), '--threads', str(threads), '--reserve-mib', str(reserve),
                    '--kv', kv, '--kv-rotation', args.kv_rotation]
    if args.expert_cache_mib is not None:
        base_command += ['--expert-cache-mib', str(args.expert_cache_mib)]
    if args.warmup is not None:
        base_command += ['--warmup', str(args.warmup)]
    if args.mtp:
        base_command += ['--mtp', str(args.mtp)]
    if args.dflash2:
        base_command += ['--dflash2', str(args.dflash2.resolve())]
        base_command += ['--dflash2-type', args.dflash2_type, '--dflash2-depth', str(args.dflash2_depth)]

    root = args.output / source.name
    root.mkdir()
    (root / 'reference-metrics.json').write_bytes(raw_archive)
    rows = [run_request(root, source, request, base_command, context) for request in requests]
    prefill = paired_rates(rows, 'prompt_tok_s', 'prompt_per_second')
    decode = paired_rates(rows, 'decode_tok_s', 'predicted_per_second')
    result = {
        'reference_metrics': {'source': str(archive_path), 'copy': 'reference-metrics.json',
                              'sha256': sha256(raw_archive).hexdigest()},
        'model': str(model), 'model_bytes': model_bytes, 'model_path_override': args.model is not None,
        'candidate_model': args.candidate_model is not None, 'reference_model': archive['model'],
        'context': context, 'native_settings': {'batch': batch, 'threads': threads, 'reserve_mib': reserve,
                                               'kv': kv, 'kv_rotation': args.kv_rotation,
                                               'expert_cache_mib_override': args.expert_cache_mib,
                                               'warmup_tokens_override': args.warmup, 'mtp': args.mtp,
                                               'dflash2': str(args.dflash2.resolve()) if args.dflash2 else None,
                                               'dflash2_type': args.dflash2_type if args.dflash2 else None,
                                               'dflash2_depth': args.dflash2_depth if args.dflash2 else None},
        'reference_settings': {'logical_batch': archive_int(server, '-b'), 'physical_batch': batch,
                               'threads': threads, 'fit_target_mib': archived_reserve, 'kv': archive['cache_requested'],
                               'mtp': archive.get('mtp', 0)},
        'timing_notes': TIMING_NOTES, 'nvidia_smi_command': MONITOR,
        'summary': {'prefill': prefill, 'decode': decode, 'exact_matches': sum(row['exact_match'] for row in rows),
                    'native_peak_vram_mib': max(row['peak_vram_mib'] for row in rows),
                    'reference_peak_vram_mib': archive['peak_vram_mib']},
        'requests': rows,
    }
    (root / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for name, stats in (('prefill', prefill), ('decode', decode)):
        if stats['pairs']:
            print(f'{root.name}: {name} median {stats["native_median_tok_s"]:.2f} native / '
                  f'{stats["reference_median_tok_s"]:.2f} reference tok/s '
                  f'({stats["median_native_over_reference"]:.3f}× median paired ratio)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path, help='path to strata-gigachat4')
    parser.add_argument('output', type=Path, help='output root (each variant gets its own new subdirectory)')
    parser.add_argument('reference', type=Path, nargs='+', help='archived variant directories with distinct names')
    parser.add_argument('--kv', choices=('f16', 'q8_0', 'q4_0'), help='override the archived cache mode')
    parser.add_argument('--kv-rotation', choices=('off', 'index', 'all'), default='off')
    parser.add_argument('--reserve-mib', type=int, help='override the archived headroom target')
    parser.add_argument('--expert-cache-mib', type=int, help='override the native binary’s expert cache budget')
    parser.add_argument('--warmup', type=int, metavar='N', help='warm the native runner on N untimed prompt tokens')
    spec = parser.add_mutually_exclusive_group()
    spec.add_argument('--mtp', type=int, choices=range(8), default=0, help='native NextN draft depth')
    spec.add_argument('--dflash2', type=Path, help='official GigaChat4 DFlash2 safetensors')
    parser.add_argument('--dflash2-type', choices=('bf16', 'q8_0'), default='bf16',
                        help='weight type for the large DFlash2 projections')
    parser.add_argument('--dflash2-depth', type=int, choices=range(1, 8), default=7,
                        help='maximum DFlash2 proposals verified per round')
    parser.add_argument('--repeats', type=int, help='replay only the first N archived requests per variant')
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model', type=Path, help='relocated copy of the same archived GGUF (checked by byte size)')
    models.add_argument('--candidate-model', type=Path, help='explicitly compare a different GGUF on the same prompt IDs')
    args = parser.parse_args()
    if args.dflash2 is None and (args.dflash2_type != 'bf16' or args.dflash2_depth != 7):
        parser.error('draft precision and depth require --dflash2')
    if args.repeats is not None and args.repeats < 1:
        parser.error('--repeats must be positive')
    if any(value is not None and value < 0 for value in (args.reserve_mib, args.expert_cache_mib)):
        parser.error('memory overrides must be nonnegative')
    if args.warmup is not None and args.warmup < 0:
        parser.error('--warmup must be nonnegative')
    args.native, args.output = args.native.resolve(), args.output.resolve()
    sources = [path.resolve() for path in args.reference]
    if len({path.name for path in sources}) != len(sources):
        parser.error('reference variant directory names must be distinct')
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        for source in sources:
            run_variant(args, source)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
