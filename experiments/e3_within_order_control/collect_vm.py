"""Verify existing runs and export small prediction columns, never answer text/weights.

Runs on the training VM (adapters present) or on any machine with the runs pulled from the bucket
(adapters not uploaded): then each new-control prediction file must match the SHA-256 recorded in
reports/e3_within_confidence_verification.json, which was produced with the adapter check.

  PYTHONPATH=src uv run python experiments/e3_within_order_control/collect_vm.py [--dest DIR]
"""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from posbias import metrics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest', type=Path, default=Path('/tmp/e3-within-results-20261129'))
    dest = ap.parse_args().dest
    root = Path.cwd()
    dest.mkdir(parents=True, exist_ok=True)
    recorded = {(r['condition'], r['seed'], r['split']): r['original_prediction_sha256']
                for r in json.loads((root / 'reports/e3_within_confidence_verification.json').read_text())}
    manifest = []
    for condition in ['strat-within-swapsize', 'swapfilter', 'rand-swapsize', 'strat-swapsize']:
        for seed in range(3):
            run = root / 'runs' / ('e1' if condition == 'text' else 'e3') / f'{condition}__s{seed}'
            cfg = json.loads((run / 'train_config.json').read_text())
            assert cfg['seed'] == seed and cfg['steps'] == 500
            if condition == 'strat-within-swapsize':
                assert cfg['n_pairs'] == 4717 and cfg['confidence_method'] == 'mean_per_order_max_t1'
                log = [json.loads(x) for x in (run / 'train_log.jsonl').read_text().splitlines() if x.strip()]
                assert max(r.get('step', r.get('global_step', -1)) for r in log) == 500
            for split, count in [('val', 3251), ('test', 6781), ('ood', 910)]:
                src = run / 'eval' / split
                out = dest / condition / f's{seed}' / split
                out.mkdir(parents=True, exist_ok=True)
                marker = src / 'complete.json'
                verified = False
                if marker.exists():
                    complete = json.loads(marker.read_text())
                    for name, sha in complete['outputs'].items():
                        assert digest(src / name) == sha, str(src / name)
                    identity = complete['identity']
                    assert identity['condition'] == condition and identity['seed'] == seed and identity['split'] == split
                    if condition == 'strat-within-swapsize':
                        assert identity['backend'] == 'vllm' and identity['limit_pairs'] is None
                        adapter = run / 'adapter'
                        if adapter.is_dir():
                            ah = hashlib.sha256('\n'.join(f'{p.name}:{digest(p)}' for p in sorted(adapter.iterdir()) if p.is_file()).encode()).hexdigest()
                            assert ah == identity['adapter_sha256']
                        else:  # adapter not uploaded: tie the predictions to the adapter-verified manifest
                            assert digest(src / 'presentations.parquet') == recorded[condition, seed, split], str(src)
                        assert digest(root / 'data/pairs_v1.parquet') == identity['pairs_sha256']
                    shutil.copy2(marker, out / marker.name)
                    verified = True
                assert verified or condition != 'strat-within-swapsize'
                frame = pd.read_parquet(src / 'presentations.parquet', columns=['pair_id', 'prompt_id', 'order', 'human_label', 'greedy_slot'])
                assert len(frame) == count * 2 and not frame.duplicated(['pair_id', 'order']).any()
                point = metrics.compute_metrics(frame)
                saved = json.loads((src / 'metrics.json').read_text())['greedy']
                for name, value in saved.items():
                    if name in point:
                        assert np.isclose(value, point[name], rtol=0, atol=1e-12, equal_nan=True), (src, name, value, point[name])
                frame.to_parquet(out / 'predictions.parquet', index=False)
                for name in ['metrics.json', 'config.json']:
                    if (src / name).exists():
                        shutil.copy2(src / name, out / name)
                shutil.copy2(run / 'train_config.json', out.parent / 'train_config.json')
                manifest.append(dict(condition=condition, seed=seed, split=split, source=str(src),
                    complete_hashes_verified=verified, original_prediction_sha256=digest(src / 'presentations.parquet'),
                    reduced_prediction_sha256=digest(out / 'predictions.parquet'), metrics_recomputed=True))
    for name in ['metrics.py', 'core.py', '__init__.py']:
        (dest / 'source').mkdir(exist_ok=True)
        shutil.copy2(root / 'src/posbias' / name, dest / 'source' / name)
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = dest.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(dest, arcname=dest.name)
    print(json.dumps(dict(units=len(manifest), new_control_units_verified=sum(x['condition']=='strat-within-swapsize' and x['complete_hashes_verified'] for x in manifest), archive=str(archive), bytes=archive.stat().st_size, sha256=digest(archive))))


if __name__ == '__main__':
    main()
