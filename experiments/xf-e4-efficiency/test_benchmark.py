"""CPU protocol tests: no model downloads, serving engine or CUDA required."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from posbias.data import toy_pairs

spec = importlib.util.spec_from_file_location('e4_benchmark', Path(__file__).with_name('benchmark.py'))
e4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e4)


@pytest.fixture
def cfg(tmp_path):
    value = e4.load_config(Path(__file__).with_name('models.json'))
    value.update(n_pairs=2, warmup_pairs=1, output=str(tmp_path / 'runs'),
                 pairs=str(tmp_path / 'pairs.parquet'))
    toy_pairs().assign(split='test').to_parquet(value['pairs'], index=False)
    return value


def test_frozen_disjoint_paired_workload_and_tamper_rejection(cfg):
    e4.prepare(cfg)
    _, test, warm = e4.read_workload(cfg)
    assert len(test) == 4 and len(warm) == 2
    assert set(test.pair_id).isdisjoint(warm.pair_id)
    assert test.groupby('pair_id').order.apply(set).tolist() == [{'XY', 'YX'}] * 2
    with pytest.raises(ValueError, match='already exists'):
        e4.prepare(cfg)
    root = Path(cfg['output']) / 'workload'
    with (root / 'test.parquet').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        e4.read_workload(cfg)


def test_timing_boundary_and_cost():
    events = []
    judge = SimpleNamespace(score=lambda pres: events.append('score') or pres)
    ticks = iter([10., 14.])
    def clock():
        events.append('clock')
        return next(ticks)
    _, elapsed = e4.timed_score(judge, pd.DataFrame(), lambda: events.append('sync'), clock)
    assert events == ['sync', 'clock', 'score', 'sync', 'clock']
    result = e4.performance(elapsed, 2, .72)
    assert result['valid_judgments_per_second'] == .5
    assert result['usd_per_1k_valid'] == pytest.approx(.4)
    assert e4.performance(1, 0, .72)['usd_per_1k_valid'] is None


def test_pending_student_and_cache_protocol(cfg, tmp_path):
    with pytest.raises(ValueError, match='disabled'):
        e4.model_spec(cfg, 'e3_student')
    cfg['models']['e3_student']['enabled'] = True
    with pytest.raises(ValueError, match='required'):
        e4.model_spec(cfg, 'e3_student')
    cfg['engine']['enable_prefix_caching'] = True
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='prefix caching'):
        e4.load_config(path)


def test_cpu_artifacts_summary_and_comparability(cfg, monkeypatch):
    import posbias.judge

    class FakeJudge:
        max_tokens = 2048

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            assert kwargs['enable_prefix_caching'] is False
            return cls()

        def prompt_ids(self, *args):
            return [1, 2, 3]

        def score(self, pres):
            return pres.assign(lp_a=-1., lp_b=-1., lp_c=-5., greedy_slot='FIRST',
                               constrained_slot='FIRST', scoring_method='topk', verdict_mass=.74)

    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                           synchronize=lambda: None, get_device_name=lambda _: 'fake GPU',
                           get_device_properties=lambda _: SimpleNamespace(total_memory=100))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda='fake')))
    monkeypatch.setattr(posbias.judge, 'VLLMJudge', FakeJudge)
    e4.prepare(cfg)
    monkeypatch.setenv('VLLM_WORKER_MULTIPROC_METHOD', 'fork')
    for name in ('teacher', 'base'):
        e4.run(cfg, name)
        assert os.environ['VLLM_WORKER_MULTIPROC_METHOD'] == 'spawn'
    e4.summarize(cfg)
    rows = json.loads((Path(cfg['output']) / 'summary.json').read_text())['models']
    assert len(rows) == 2
    assert rows[0]['speedup_vs_teacher'] == 1
    assert rows[0]['ab_equal_top_count_mean'] == 4
    out = Path(cfg['output']) / 'teacher__s0/eval/test'
    assert len(pd.read_parquet(out / 'presentations.parquet')) == 4
    with pytest.raises(ValueError, match='overwrite'):
        e4.run(cfg, 'teacher')
    cfg['engine']['max_num_seqs'] = 16
    with pytest.raises(ValueError, match='configuration changed'):
        e4.summarize(cfg)


def test_scorer_cannot_drop_or_reorder_rows(cfg):
    e4.prepare(cfg)
    _, pres, _ = e4.read_workload(cfg)
    with pytest.raises(ValueError, match='dropped'):
        e4.check_scored(pres, pres.iloc[:-1])
    with pytest.raises(ValueError, match='order or metadata'):
        e4.check_scored(pres, pres.iloc[::-1])
