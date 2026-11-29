"""E4: shared test workload, separate model processes, repeated judge.score timing.

Run from repository root. No model/GPU import until the `run` command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from posbias import core, metrics
from posbias.data import to_presentations


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    # Metrics with undefined denominators are represented as JSON null.
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return None if isinstance(x, float) and not math.isfinite(x) else x
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    for key in ('n_pairs', 'warmup_pairs', 'repeats', 'max_model_len'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['repeats'] < 3:
        raise ValueError('E4 requires at least three timing repetitions')
    if not math.isfinite(cfg['hourly_rate_usd']) or cfg['hourly_rate_usd'] <= 0:
        raise ValueError('hourly_rate_usd must be positive and finite')
    if cfg['engine'].get('enable_prefix_caching') is not False:
        raise ValueError('Disable prefix caching to avoid repeated-input cache speedups')
    if cfg['engine'].get('tensor_parallel_size') != 1:
        raise ValueError('This E4 protocol measures one GPU; tensor_parallel_size must be 1')
    if set(cfg['engine']) & {'model', 'max_model_len', 'lora_path', 'tokenizer_id'}:
        raise ValueError('Model-specific settings cannot appear in shared engine config')
    for name in cfg['models']:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError(f'Unsafe model name: {name}')
    return cfg


def model_spec(cfg, name):
    spec = cfg['models'][name]
    if not spec.get('enabled'):
        raise ValueError(f'{name} is disabled/pending; fill its selection before enabling')
    if not spec.get('model') or not spec.get('selection') or type(spec.get('seed')) is not int:
        raise ValueError(f'{name}: model, seed and selection rationale are required')
    if name not in ('teacher', 'base') and (not spec.get('adapter') or not spec.get('condition')):
        raise ValueError(f'{name}: trained student needs condition and adapter path')
    if spec.get('adapter'):
        path = Path(spec['adapter'])
        if not (path / 'adapter_config.json').is_file():
            raise ValueError(f'Adapter config missing: {path}')
        if not any((path / f).is_file() for f in ('adapter_model.safetensors', 'adapter_model.bin')):
            raise ValueError(f'Adapter weights missing: {path}')
        ac = json.loads((path / 'adapter_config.json').read_text())
        if ac.get('base_model_name_or_path') != spec['model']:
            raise ValueError(f'{name}: adapter base checkpoint does not match model')
    return spec


def prepare(cfg):
    root = Path(cfg['output']) / 'workload'
    if root.exists():
        raise ValueError(f'Workload already exists: {root}; use a new output for a new suite')
    pairs = pd.read_parquet(cfg['pairs'])
    required = {'pair_id', 'prompt_id', 'split', 'prompt', 'response_x', 'response_y', 'human_label'}
    if not required.issubset(pairs.columns) or pairs['pair_id'].duplicated().any():
        raise ValueError('Frozen pair schema missing or duplicate pair IDs')
    test = pairs.loc[pairs['split'].eq('test')].sort_values('pair_id')
    n = cfg['n_pairs'] + cfg['warmup_pairs']
    if len(test) < n:
        raise ValueError(f'Need {n} disjoint test pairs; found {len(test)}')
    sampled = test.sample(n=n, random_state=cfg['sample_seed'])
    measured = sampled.iloc[:cfg['n_pairs']].sort_values('pair_id')
    warmup = sampled.iloc[cfg['n_pairs']:].sort_values('pair_id')
    root.mkdir(parents=True)
    for name, frame in [('test', measured), ('warmup', warmup)]:
        to_presentations(frame).to_parquet(root / f'{name}.parquet', index=False)
    write_json(root / 'config.json', {
        'pairs_sha256': digest(cfg['pairs']), 'sample_seed': cfg['sample_seed'],
        'n_pairs': cfg['n_pairs'], 'warmup_pairs': cfg['warmup_pairs'],
        'prompt_version': core.PROMPT_VERSION,
        'test_sha256': digest(root / 'test.parquet'),
        'warmup_sha256': digest(root / 'warmup.parquet'),
    })
    print(f'Frozen {2 * cfg["n_pairs"]} test presentations and disjoint warmup: {root}')


def read_workload(cfg):
    root = Path(cfg['output']) / 'workload'
    saved = json.loads((root / 'config.json').read_text())
    for k in ('sample_seed', 'n_pairs', 'warmup_pairs'):
        if saved[k] != cfg[k]:
            raise ValueError(f'Workload configuration changed: {k}')
    if saved['prompt_version'] != core.PROMPT_VERSION:
        raise ValueError('Workload prompt version mismatch')
    for name in ('test', 'warmup'):
        if digest(root / f'{name}.parquet') != saved[f'{name}_sha256']:
            raise ValueError(f'Workload checksum mismatch: {name}')
    return saved, pd.read_parquet(root / 'test.parquet'), pd.read_parquet(root / 'warmup.parquet')


def timed_score(judge, pres, synchronize, clock=time.perf_counter):
    synchronize()
    start = clock()
    scored = judge.score(pres)
    synchronize()
    return scored, clock() - start


def check_scored(pres, scored):
    keys = ['pair_id', 'order', 'prompt_id', 'human_label']
    if len(pres) != len(scored) or scored.duplicated(['pair_id', 'order']).any():
        raise ValueError('Scorer dropped or duplicated presentations')
    if not pres[keys].reset_index(drop=True).equals(scored[keys].reset_index(drop=True)):
        raise ValueError('Scorer changed presentation order or metadata')
    if not np.isfinite(scored[['lp_a', 'lp_b', 'lp_c']].to_numpy()).all():
        raise ValueError('Non-finite verdict log-probabilities')
    if not scored['greedy_slot'].isin(['FIRST', 'SECOND', 'TIE', 'INVALID']).all():
        raise ValueError('Unknown verdict')


def performance(seconds, n_valid, rate):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid timing measurement')
    return {
        'seconds': seconds, 'n_valid': n_valid,
        'valid_judgments_per_second': n_valid / seconds,
        'usd_per_1k_valid': rate * seconds / 3600 / n_valid * 1000 if n_valid else None,
    }


def run(cfg, name):
    spec = model_spec(cfg, name)
    workload, pres, warmup = read_workload(cfg)
    output = Path(cfg['output']) / f'{name}__s{spec["seed"]}' / 'eval' / 'test'
    if output.exists():
        raise ValueError(f'Refusing to overwrite existing result: {output}')
    # CUDA checks in this process may initialize CUDA before vLLM launches workers.
    # fork cannot safely inherit that context; configure spawn before importing vLLM.
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    import torch
    from posbias.judge import VLLMJudge

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one CUDA GPU (set CUDA_VISIBLE_DEVICES)')
    output.mkdir(parents=True)
    sync = torch.cuda.synchronize
    start = time.perf_counter()
    judge = VLLMJudge.from_pretrained(
        spec['model'], max_model_len=cfg['max_model_len'],
        lora_path=spec.get('adapter'), **cfg['engine'],
    )
    sync()
    load_seconds = time.perf_counter() - start
    # Token count diagnostics and rejection happen outside the timed calls.
    lengths = [len(judge.prompt_ids(r.prompt, r.response_x, r.response_y, r.order))
               for r in pd.concat([pres, warmup]).itertuples(index=False)]
    if max(lengths) > judge.max_tokens:
        raise ValueError('Workload exceeds model input limit; do not filter per model')
    _, warmup_seconds = timed_score(judge, warmup, sync)
    versions = {}
    for package in ('torch', 'transformers', 'vllm', 'peft', 'pandas', 'pyarrow'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    adapter_hashes = {p.name: digest(p) for p in sorted(Path(spec['adapter']).iterdir())
                      if p.is_file()} if spec.get('adapter') else {}
    config = {
        'model_name': name, 'model_spec': spec, 'workload': workload,
        'engine': cfg['engine'], 'max_model_len': cfg['max_model_len'],
        'prompt_version': core.PROMPT_VERSION, 'repeats': cfg['repeats'],
        'hourly_rate_usd': cfg['hourly_rate_usd'],
        'gpu': torch.cuda.get_device_name(0),
        'gpu_total_memory': torch.cuda.get_device_properties(0).total_memory,
        'versions': versions, 'platform': platform.platform(),
        'cuda': torch.version.cuda, 'entry_sha256': digest(__file__),
        'worker_multiproc_method': os.environ['VLLM_WORKER_MULTIPROC_METHOD'],
        'judge_sha256': digest(Path(sys.modules['posbias.judge'].__file__)),
        'adapter_sha256': adapter_hashes, 'load_seconds': load_seconds,
        'warmup_seconds': warmup_seconds,
        'timing_scope': 'judge.score including tokenization, generation and exact-logprob fallback; excludes validation, metrics and I/O',
        'test_input_tokens_mean': float(np.mean(lengths[:len(pres)])),
        'test_input_tokens_p95': float(np.percentile(lengths[:len(pres)], 95)),
        'test_input_tokens_total': int(sum(lengths[:len(pres)])),
        'one_time_labeling_gpu_hours': None, 'one_time_training_gpu_hours': None,
    }
    write_json(output / 'config.json', config)
    records = []
    for repeat in range(cfg['repeats']):
        scored, seconds = timed_score(judge, pres, sync)
        check_scored(pres, scored)
        quality = metrics.compute_metrics(scored)
        constrained = metrics.compute_metrics(scored, 'constrained_slot')
        n_valid = int(scored['greedy_slot'].ne('INVALID').sum())
        ab_top = scored.lp_a.eq(scored.lp_b) & scored.lp_a.ge(scored.lp_c)
        record = {
            'repeat': repeat, 'n_presentations': len(pres),
            **performance(seconds, n_valid, cfg['hourly_rate_usd']),
            'greedy': quality, 'constrained': constrained,
            'ab_equal_top_count': int(ab_top.sum()),
            'fallback_rate': float(scored.scoring_method.eq('exact').mean()),
        }
        records.append(record)
        # Each repetition is saved: numerical/scheduling changes remain auditable.
        scored.to_parquet(output / f'presentations_r{repeat}.parquet', index=False)
        write_json(output / 'metrics.json', {'repetitions': records})
        print(f'{name} r{repeat}: {seconds:.3f}s, '
              f'{record["valid_judgments_per_second"]:.3f} valid/s', flush=True)
    # Canonical contract path references the first repetition; all repetitions kept.
    (output / 'presentations.parquet').hardlink_to(output / 'presentations_r0.parquet')
    write_json(output / 'complete.json', {
        'outputs': {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    })


def summarize(cfg):
    rows, identity = [], None
    for name, spec in cfg['models'].items():
        if not spec.get('enabled'):
            continue
        root = Path(cfg['output']) / f'{name}__s{spec["seed"]}' / 'eval' / 'test'
        marker = root / 'complete.json'
        if not marker.exists():
            raise ValueError(f'Missing completed result: {name}')
        for file, checksum in json.loads(marker.read_text())['outputs'].items():
            if digest(root / file) != checksum:
                raise ValueError(f'Result checksum mismatch: {root / file}')
        saved = json.loads((root / 'config.json').read_text())
        if saved['model_spec'] != spec:
            raise ValueError(f'Model selection changed since measurement: {name}')
        for key in ('engine', 'max_model_len', 'repeats', 'hourly_rate_usd'):
            if saved[key] != cfg[key]:
                raise ValueError(f'Benchmark configuration changed since measurement: {key}')
        same = {k: saved[k] for k in (
            'workload', 'engine', 'max_model_len', 'prompt_version', 'repeats',
            'hourly_rate_usd', 'gpu', 'gpu_total_memory', 'versions', 'cuda',
            'entry_sha256', 'judge_sha256', 'worker_multiproc_method')}
        if identity is not None and same != identity:
            raise ValueError('Incomparable runs: workload, GPU, code or runtime settings differ')
        identity = same
        records = json.loads((root / 'metrics.json').read_text())['repetitions']
        if len(records) != cfg['repeats']:
            raise ValueError('Incomplete timing repetitions')
        row = {'model': name, 'checkpoint': spec['model'], 'seed': spec['seed']}
        for key in ('seconds', 'valid_judgments_per_second', 'usd_per_1k_valid'):
            values = [r[key] for r in records]
            row[key + '_mean'] = statistics.mean(values) if None not in values else None
            row[key + '_sd'] = statistics.stdev(values) if None not in values else None
        for key in ('A', 'B_pos', 'F_flip', 'tie_rate', 'invalid_rate', 'decisive_pair_coverage'):
            values = [r['greedy'][key] for r in records]
            row[key] = statistics.mean(values) if None not in values else None
        row['ab_equal_top_count_mean'] = statistics.mean(r['ab_equal_top_count'] for r in records)
        row['load_seconds'] = saved['load_seconds']
        row['warmup_seconds'] = saved['warmup_seconds']
        rows.append(row)
    teacher = next((r for r in rows if r['model'] == 'teacher'), None)
    if teacher is None:
        raise ValueError('Completed teacher measurement required for speedup comparison')
    for row in rows:
        row['speedup_vs_teacher'] = teacher['seconds_mean'] / row['seconds_mean']
        row['time_reduction_fraction'] = 1 - row['seconds_mean'] / teacher['seconds_mean']
    root = Path(cfg['output'])
    pd.DataFrame(rows).to_csv(root / 'summary.csv', index=False)
    write_json(root / 'summary.json', {
        'comparison_identity': identity, 'models': rows,
        'limitations': [
            'SD describes timing repetitions of one checkpoint, not training-seed uncertainty.',
            'Batch makespan and throughput are not single-request latency.',
            'Rate is a configured estimate, not a verified cloud bill.',
            'Labeling/training GPU-hours require separate source logs; not inferred from this benchmark.',
            'Quality on this subset is diagnostic; use full E1/E3 evaluation for claims.',
        ],
    })
    print(f'Saved {root / "summary.csv"} and summary.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('experiments/xf-e4-efficiency/models.json'))
    parser.add_argument('command', choices=['check', 'prepare', 'run', 'run-ready', 'summarize'])
    parser.add_argument('--model', help='Configured model key, required for run')
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == 'check':
            for name, spec in cfg['models'].items():
                if spec.get('enabled'):
                    model_spec(cfg, name)
                print(f'{name}: {"READY" if spec.get("enabled") else "PENDING (disabled)"}')
            print(f'Workload: {2 * cfg["n_pairs"]} presentations; repeats: {cfg["repeats"]}')
        elif args.command == 'prepare':
            prepare(cfg)
        elif args.command == 'run':
            if not args.model:
                raise ValueError('run requires --model')
            run(cfg, args.model)
        elif args.command == 'run-ready':
            names = [n for n, s in cfg['models'].items() if s.get('enabled')]
            for name in names:
                model_spec(cfg, name)
            read_workload(cfg)
            for name in names:
                subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                '--config', str(args.config.resolve()), 'run', '--model', name],
                               check=True)
        else:
            summarize(cfg)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.exit(2, f'E4: {exc}\n')


if __name__ == '__main__':
    main()
