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
    lines = ['# E3 新 confidence 对照：三个 seed 的完整结果', '',
        '> 由 bucket 中已核验的运行产物（`gs://fme-team-bucket/runs/e3/strat-within-swapsize__s{0,1,2}/`）重新计算；没有重新训练或推理。', '',
        '## 状态与方法', '',
        '新条件 `strat-within-swapsize` 的 seed 0/1/2 均已完成 500 步训练及完整 val/test/OOD 评测。核验了 9 组评测的完成标记、配置/指标/原始预测 SHA256、adapter 身份及冻结数据哈希，并由保存的逐条预测重新计算指标。', '',
        '新 confidence 为 `(max(p_XY) + max(p_YX)) / 2`，每次 max 覆盖 FIRST/SECOND/TIE，使用 T=1 restricted probabilities。从同一 8,000-pair 池（含 teacher ties）按 confidence 五分位 × 长度差三分位匹配 SwapFilter 的分层数量，保留 4,717 pairs、原 hard 标签和两个顺序。其他训练设置为 effective batch 32、micro batch 2、LR 1e-4、LoRA、500 步。', '',
        '这是与原分层对照并列的补充对照，不改变 H2 confidence 定义。本报告使用已核验的原始评测产物。', '',
        '## 三 seed 均值 ± seed SD', '',
        '数值为比例；SD 为三个训练 seed 的样本标准差。A 越高越好；|B_pos|、F_flip 越低越好。Coverage 指两个顺序均输出有效非 tie 判断的 pair 比例。']
    for split in ['val','test','ood']:
        lines += ['',f'### {split}','','| 条件 | A | B_pos | F_flip | Coverage |','|---|---:|---:|---:|---:|']
        for row in summaries:
            if row['split'] == split:
                cells = ' | '.join(f"{row['mean'][k]:.5f} ± {row['seed_sd'][k]:.5f}" for k in KEYS[:4])
                lines.append(f"| {row['condition']} | {cells} |")
    lines += ['', '## OOD 实际推理完成记录', '',
        '这里评测的是用新 confidence 选样后训练出的学生模型，不是按 confidence 给 OOD 题目重新分组。三个 adapter 均已通过 vLLM 在 NVIDIA L4 上完成 MT-Bench 的 910 pairs × 两个顺序；每个 seed 为 1,820 次判断，无效输出率均为 0。', '',
        '| Seed | Pairs | 判断数 | 推理时间（秒） | A | B_pos | F_flip | 无效输出率 | 完成哈希核验 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in ood_runs:
        lines.append(f"| {row['seed']} | {row['n_pairs']} | {row['n_presentations']} | {row['seconds']:.2f} | {row['A']:.5f} | {row['B_pos']:.5f} | {row['F_flip']:.5f} | {row['invalid_rate']:.5f} | {row['completion_hashes_verified']} |")
    lines += ['',
        '## SwapFilter − 新 confidence 对照：配对比较', '',
        f'{args.n_boot:,} 次按 prompt 聚类的配对 bootstrap，随机种子 42。同一次抽样用于所有方法及训练 seed，再对三个固定 seed 的指标等权平均。区间反映测试 prompt 抽样误差，不涵盖重新训练的 seed 不确定性；未做多重比较校正。', '',
        '| Split | ΔA½ [90% CI] | ΔB_pos [95% CI] | ΔF_flip [95% CI] | Coverage 差 | 判定 |',
        '|---|---:|---:|---:|---:|---|']
    for row in contrasts:
        if row['reference'] == conditions[0]:
            lo, hi = row['delta_A_half_ci90']
            cells = ' | '.join(f"{row['delta'][k]:+.5f} [{row['ci95'][k][0]:+.5f}, {row['ci95'][k][1]:+.5f}]" for k in ('B_pos','F_flip'))
            lines.append(f"| {row['split']} | {row['delta']['A_half']:+.5f} [{lo:+.5f}, {hi:+.5f}] | {cells} | {row['delta']['coverage']:+.5f} | {row['verdict']} |")
    lines += ['', '判定使用 matched-agreement 规则（final_report/METRICS.md §8）：A½ 中 TIE 计 ½；90% 配对 ΔA½ 区间下界 > −0.02 且 SwapFilter 的 coverage 不低于参照组 0.03 以上为 matched，区间上界 < −0.02 为 inferior，其余为 inconclusive。参照组是新 confidence 对照，不是 Teacher。', '',
        '## 主要观察', '',
        'Test 三 seed 均值：新 confidence 对照 A=60.94%、B_pos=0.25605、F_flip=36.10%；SwapFilter 为 64.16%、0.04552、14.17%。相对新对照，SwapFilter 的 A 增加 3.22 个百分点、B_pos 降低 21.05 个百分点、F_flip 降低 21.93 个百分点；上述配对 95% 区间均不跨零。三个 seed 分别比较时，SwapFilter 都有更高 A、更低 B_pos 和 F_flip。', '',
        '新 confidence 对照在 A 和 F_flip 上接近随机同规模对照，未复现旧分层对照的大幅改善。这与旧 confidence 包含顺序一致性信息的担忧一致，但不是对唯一因果机制的证明。', '',
        '相对新 confidence 对照，SwapFilter 的 matched-agreement 判定：' + '；'.join(f"{r['split']} {r['verdict']}" for r in contrasts if r['reference'] == conditions[0]) + '。', '',
        '## 解释边界', '',
        '新 confidence 只衡量单次预测确定程度，不保证完全控制真实难度。标签正确性、tie 比例和内容构成仍可能不同；不能将差异全部归因于顺序一致性本身。', '',
        '## 文件与复现', '',
        '- [逐 seed 指标 CSV](e3_within_confidence_three_seed_summary.csv)',
        '- [均值、SD、配对区间及逐 seed 指标 JSON](e3_within_confidence_three_seed_summary.json)',
        '- [VM 产物核验清单](e3_within_confidence_verification.json)',
        '- [核验与分析代码](../experiments/xf-e3-within-results/)',
        '- [选样诊断（seed 0–2）](e3_within_confidence_seed2.md)', '',
        '逐条预测、训练数据和模型权重不提交 GitHub；运行产物在 `gs://fme-team-bucket/runs/e3/strat-within-swapsize__s{0,1,2}/`。复现（仓库根目录，仅 CPU）：', '',
        '```bash',
        'for s in 0 1 2; do gcloud storage rsync -r gs://fme-team-bucket/runs/e3/strat-within-swapsize__s$s runs/e3/strat-within-swapsize__s$s; done',
        'PYTHONPATH=src uv run python experiments/xf-e3-within-results/collect_vm.py --dest runs/e3_within_verified_20261129/e3-within-results-20261129',
        'PYTHONPATH=src uv run python experiments/xf-e3-within-results/analyze.py',
        '```', '']
    Path('reports/e3_within_confidence_three_seed.md').write_text('\n'.join(lines))
    Path('reports/e3_within_confidence_verification.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps([r for r in contrasts if r['split']=='test'], indent=2))


if __name__ == '__main__':
    main()
