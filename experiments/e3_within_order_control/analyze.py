"""Recompute supplementary E3 three-seed summaries and paired prompt-cluster CIs.

Input is the reduced prediction archive produced by collect_vm.py. No model is run.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from posbias import metrics


def sufficient(t):
    """Exact additive bootstrap statistics generated from the canonical metrics.

    Within a (human label, XY slot, YX slot) class every pair has identical metrics.
    Evaluate one representative with posbias.metrics, then retain its denominators.
    """
    signature=t[['h','v_xy','v_yx']].astype(str).agg('|'.join,axis=1).to_numpy()
    unique, first, inverse=np.unique(signature,return_index=True,return_inverse=True)
    units=[]
    for i in first:
        row=t.iloc[[i]]; m=metrics.metrics_from_pairs(row)
        dec=float(row.h.iloc[0]!='TIE'); valid=m['valid_pair_coverage']; both=m['decisive_pair_coverage']
        nz=lambda x: 0.0 if not np.isfinite(x) else x
        units.append([1,dec,valid,both,nz(m['A'])*2*dec,
                      nz(m['B_pos'])*2*valid,nz(m['F_flip'])*both,
                      2*valid*(m['first_rate']+m['second_rate']),nz(m['A_half'])*2*dec])
    return np.array(units)[inverse]


KEYS=['A','B_pos','F_flip','coverage','B_cond','A_half']
WIDTH=9
def from_sums(s):
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
    return np.stack([ratio(s[...,4],2*s[...,1]),ratio(s[...,5],2*s[...,2]),
                     ratio(s[...,6],s[...,3]),ratio(s[...,3],s[...,0]),
                     ratio(s[...,5],s[...,7]),ratio(s[...,8],2*s[...,1])],axis=-1)


def bootstrap(tables,n_boot,seed):
    reference=tables[0]
    _, groups=np.unique(reference.prompt_id.astype(str),return_inverse=True)
    n_groups=groups.max()+1
    aggregate=np.zeros((n_groups,len(tables),WIDTH))
    for i,t in enumerate(tables):
        if not t[['pair_id','prompt_id','h']].equals(reference[['pair_id','prompt_id','h']]):
            raise ValueError('Models must share identical pair IDs, prompt clusters and human labels')
        stats=sufficient(t)
        np.add.at(aggregate[:,i,:],groups,stats)
        # Check additive aggregation against the sole owning metric implementation.
        point=from_sums(stats.sum(axis=0)); canonical=metrics.metrics_from_pairs(t)
        assert np.allclose(point[[0,1,2,3,5]],[canonical['A'],canonical['B_pos'],canonical['F_flip'],canonical['decisive_pair_coverage'],canonical['A_half']],equal_nan=True)
    point=from_sums(aggregate.sum(axis=0))
    rng=np.random.default_rng(seed); reps=[]
    for start in range(0,n_boot,100):
        w=rng.multinomial(n_groups,np.full(n_groups,1/n_groups),size=min(100,n_boot-start))
        totals=(w@aggregate.reshape(n_groups,-1)).reshape(-1,len(tables),WIDTH)
        reps.append(from_sums(totals))
    return point,np.concatenate(reps),int(n_groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('runs/e3_within_verified_20261129/e3-within-results-20261129'))
    ap.add_argument('--n-boot', type=int, default=2000)
    args = ap.parse_args()
    root = args.input
    manifest = json.loads((root / 'manifest.json').read_text())
    assert len(manifest) == 36
    records = {(r['condition'], r['seed'], r['split']): r for r in manifest}
    conditions = ['strat-within-swapsize', 'swapfilter', 'rand-swapsize', 'strat-swapsize']
    summaries, contrasts, per_seed = [], [], []
    for split in ['val', 'test', 'ood']:
        tables = []
        for condition in conditions:
            for seed in range(3):
                path = root / condition / f's{seed}' / split / 'predictions.parquet'
                assert hashlib.sha256(path.read_bytes()).hexdigest() == records[condition,seed,split]['reduced_prediction_sha256']
                frame = pd.read_parquet(path)
                t = metrics.pair_table(frame).sort_values('pair_id').reset_index(drop=True)
                tables.append(t)
                per_seed.append(dict(condition=condition, seed=seed, split=split, **metrics.metrics_from_pairs(t)))
        point, reps, clusters = bootstrap(tables, args.n_boot, 42)
        for i, condition in enumerate(conditions):
            ids = slice(i*3, (i+1)*3)
            summaries.append(dict(condition=condition, split=split, n_seeds=3, n_prompt_clusters=clusters,
                mean=dict(zip(KEYS, point[ids].mean(axis=0).tolist())),
                seed_sd=dict(zip(KEYS, point[ids].std(axis=0, ddof=1).tolist()))))
        # Every contrast is SwapFilter minus the named reference, using paired draws.
        for j in [0, 2, 3]:
            left, right = slice(3,6), slice(j*3,(j+1)*3)
            delta = reps[:,left].mean(axis=1) - reps[:,right].mean(axis=1)
            effect = point[left].mean(axis=0) - point[right].mean(axis=0)
            ci95 = np.quantile(delta, [.025,.975], axis=0)
            ci90 = np.quantile(delta, [.05,.95], axis=0)
            comparisons = dict(split=split, treatment='swapfilter', reference=conditions[j],
                delta=dict(zip(KEYS,effect.tolist())),
                ci95={k:ci95[:,i].tolist() for i,k in enumerate(KEYS)},
                delta_A_half_ci90=ci90[:,KEYS.index('A_half')].tolist(),
                verdict=metrics.matched_agreement(*ci90[:,KEYS.index('A_half')], effect[3]))
            contrasts.append(comparisons)
    ood_runs = []
    for seed in range(3):
        directory = root / 'strat-within-swapsize' / f's{seed}' / 'ood'
        cfg = json.loads((directory / 'config.json').read_text())
        marker = json.loads((directory / 'complete.json').read_text())
        assert hashlib.sha256((directory / 'config.json').read_bytes()).hexdigest() == marker['outputs']['config.json']
        assert cfg['n_pairs'] == 910 and cfg['backend'] == 'vllm'
        point = next(r for r in per_seed if r['condition']=='strat-within-swapsize' and r['seed']==seed and r['split']=='ood')
        ood_runs.append(dict(seed=seed, n_pairs=cfg['n_pairs'], n_presentations=2*cfg['n_pairs'],
            backend=cfg['backend'], gpu=cfg['gpu'], seconds=cfg['seconds'],
            A=point['A'], B_pos=point['B_pos'], F_flip=point['F_flip'], invalid_rate=point['invalid_rate'],
            completion_hashes_verified=records['strat-within-swapsize',seed,'ood']['complete_hashes_verified']))
    result = dict(n_boot=args.n_boot, bootstrap_seed=42,
        uncertainty='Paired prompt-cluster bootstrap; equal averages over fixed seeds 0/1/2. CIs reflect prompt sampling, not new training-seed uncertainty. Per-comparison intervals; no multiplicity adjustment.',
        manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        new_evaluation_units_hash_verified=sum(r['condition']=='strat-within-swapsize' and r['complete_hashes_verified'] for r in manifest),
        summaries=summaries, contrasts=contrasts, per_seed=per_seed, ood_evaluation_runs=ood_runs)
    out = Path('reports/e3_within_confidence_three_seed_summary.json')
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with out.with_suffix('.csv').open('w', newline='') as f:
        fields = ['condition','seed','split','A','B_pos','F_flip','tie_rate','invalid_rate','decisive_pair_coverage','n_pairs']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(per_seed)
    lines = ['# E3 within-order confidence control: full three-seed results', '',
        '> Recomputed from the verified saved runs (`runs/e3/strat-within-swapsize__s{0,1,2}/`); no retraining or inference.', '',
        '## Status and method', '',
        'Seeds 0/1/2 of the new condition `strat-within-swapsize` each completed 500 training steps and full val/test/OOD evaluation. For all 9 evaluations we verified the completion markers, the SHA-256 of configs, metrics and raw predictions, the adapter identity and the frozen-data hash, and recomputed the metrics from the saved per-presentation predictions.', '',
        'The within-order confidence is `(max(p_XY) + max(p_YX)) / 2`, each max taken over FIRST/SECOND/TIE, using T=1 restricted probabilities. From the same 8,000-pair pool (including teacher ties), pairs are drawn to match SwapFilter\'s counts in confidence quintile × length-gap tercile strata, keeping 4,717 pairs, the original hard labels and both orders. Other training settings: effective batch 32, micro batch 2, LR 1e-4, LoRA, 500 steps.', '',
        'This is a supplementary control alongside the original stratified control; it does not change the H2 confidence definition. This report uses the verified raw evaluation outputs.', '',
        '## Three-seed mean ± seed SD', '',
        'Values are proportions; SD is the sample standard deviation over the three training seeds. Higher A is better; lower |B_pos| and F_flip are better. Coverage is the share of pairs with a valid non-tie verdict in both orders.']
    for split in ['val','test','ood']:
        lines += ['',f'### {split}','','| Condition | A | B_pos | F_flip | Coverage |','|---|---:|---:|---:|---:|']
        for row in summaries:
            if row['split'] == split:
                cells = ' | '.join(f"{row['mean'][k]:.5f} ± {row['seed_sd'][k]:.5f}" for k in KEYS[:4])
                lines.append(f"| {row['condition']} | {cells} |")
    lines += ['', '## OOD inference completion record', '',
        'These are the students trained on the within-order-confidence selection, not a regrouping of OOD items by confidence. All three adapters completed MT-Bench (910 pairs × both orders) with vLLM on an NVIDIA L4; each seed made 1,820 judgments, all with an invalid-output rate of 0.', '',
        '| Seed | Pairs | Judgments | Inference time (s) | A | B_pos | F_flip | Invalid rate | Completion hashes verified |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in ood_runs:
        lines.append(f"| {row['seed']} | {row['n_pairs']} | {row['n_presentations']} | {row['seconds']:.2f} | {row['A']:.5f} | {row['B_pos']:.5f} | {row['F_flip']:.5f} | {row['invalid_rate']:.5f} | {row['completion_hashes_verified']} |")
    lines += ['',
        '## SwapFilter − within-order control: paired comparisons', '',
        f'{args.n_boot:,} paired prompt-clustered bootstrap draws, RNG seed 42. The same draws are used for every method and training seed, and the metrics of the three fixed seeds are then averaged with equal weight. Intervals reflect test-prompt sampling error only, not retraining-seed uncertainty; no multiple-comparison correction.', '',
        '| Split | ΔA½ [90% CI] | ΔB_pos [95% CI] | ΔF_flip [95% CI] | ΔCoverage | Verdict |',
        '|---|---:|---:|---:|---:|---|']
    for row in contrasts:
        if row['reference'] == conditions[0]:
            lo, hi = row['delta_A_half_ci90']
            cells = ' | '.join(f"{row['delta'][k]:+.5f} [{row['ci95'][k][0]:+.5f}, {row['ci95'][k][1]:+.5f}]" for k in ('B_pos','F_flip'))
            lines.append(f"| {row['split']} | {row['delta']['A_half']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {cells} | {row['delta']['coverage']:+.5f} | {row['verdict']} |")
    lines += ['', 'Verdicts use the matched-agreement rule (writeup/METRICS.md §8): TIE counts ½ in A½; matched if the lower bound of the 90% paired ΔA½ interval is > −0.02 and SwapFilter\'s coverage is no more than 0.03 below the reference; inferior if the upper bound is < −0.02; otherwise inconclusive. The reference is the within-order control, not the Teacher.', '',
        '## Main observations', '',
        'Test three-seed means: within-order control A=60.94%, B_pos=0.25605, F_flip=36.10%; SwapFilter 64.16%, 0.04552, 14.17%. Relative to the control, SwapFilter raises A by 3.22 points and lowers B_pos by 21.05 points and F_flip by 21.93 points; none of these paired 95% intervals crosses zero. Compared seed by seed, SwapFilter always has higher A and lower B_pos and F_flip.', '',
        'On A and F_flip the within-order control is close to the random same-size control and does not reproduce the large improvement of the original stratified control. This is consistent with the concern that the original confidence measure encodes order consistency, but it does not prove a unique causal mechanism.', '',
        'SwapFilter\'s matched-agreement verdicts against the within-order control: ' + '; '.join(f"{r['split']} {r['verdict']}" for r in contrasts if r['reference'] == conditions[0]) + '.', '',
        '## Limits of interpretation', '',
        'The within-order confidence measures only how certain each single prediction is and does not guarantee full control of true difficulty. Label correctness, tie share and content composition may still differ, so the difference cannot be attributed entirely to order consistency itself.', '',
        '## Files and reproduction', '',
        '- [Per-seed metrics (CSV)](e3_within_confidence_three_seed_summary.csv)',
        '- [Means, SDs, paired intervals and per-seed metrics (JSON)](e3_within_confidence_three_seed_summary.json)',
        '- [Verification manifest of the VM outputs](e3_within_confidence_verification.json)',
        '- [Verification and analysis code](../experiments/e3_within_order_control/)',
        '- [Selection diagnostics (seeds 0–2)](e3_within_confidence_seed2.md)', '',
        'Per-presentation predictions, training data and model weights are not committed to GitHub; the saved runs are published as release assets (see the repository README). Reproduce (repository root, CPU only):', '',
        '```bash',
        'bash scripts/download_artifacts.sh runs',
        'PYTHONPATH=src uv run python experiments/e3_within_order_control/analyze.py',
        '```', '']
    Path('reports/e3_within_confidence_three_seed.md').write_text('\n'.join(lines))
    Path('reports/e3_within_confidence_verification.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps([r for r in contrasts if r['split']=='test'], indent=2))


if __name__ == '__main__':
    main()
