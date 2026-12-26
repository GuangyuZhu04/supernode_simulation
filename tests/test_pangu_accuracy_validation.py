"""Synthetic regressions for PanGu's structural scenario adapters."""

import csv
from pathlib import Path

import pytest

from scripts.predict_pangu_accuracy import monitored_variants, peer_lengths
from scripts.report_pangu_accuracy import records
from scripts.reproduce_pangu_accuracy import experiments
from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Graph


def synthetic():
    graph = Graph.model_validate(
        read_data(Path(__file__).resolve().parents[1] / 'examples/training_dag_synthetic.yaml')
    )
    for n in graph.nodes:
        if n.recipe == 'expert_half':
            n.op = 'routed'
    return graph


def test_segment_rotation_only_creates_variants_of_used_recipes():
    g = synthetic()
    k = g.recipes['attention'].parts[0].kernel
    k.lengths = [512, 512]
    g.recipes['attention_grad'].parts[0].kernel.lengths = [512, 512]
    for i, count in enumerate([5, 12, 33], 1):
        variants = peer_lengths(g, False, i)
        assert set(variants) == {'attention', 'attention_grad'}
        for v in variants.values():
            lengths = g.recipes[v].parts[0].kernel.lengths
            assert len(lengths) == count and sum(lengths) == 1024 and min(lengths) > 0
    assert k.lengths == [512, 512]


def test_monitor_stress_conserves_grouped_rows_and_has_no_timing_source(tmp_path):
    g = synthetic()
    evidence = tmp_path / 'load.csv'
    with evidence.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(
            [
                ['unit', 'sampled_steps', 'barrel_efficiency_pct', 'max', 'min', 'mean'],
                ['32_dp_groups', 'S0-S11', '90', '', '', ''],
                ['32_ranks', 'S0-S11', '', '120', '85', '100'],
            ]
        )
    cfg = {'source': {}, 'ranks': {}}
    monitored_variants(g, evidence, cfg)
    variants = cfg['ranks']['variants']
    assert [r['rank'] for r in variants] == [4, 8, 12]
    routed = [sum(g.recipes[x['replace']['expert_half']].parts[0].kernel.rows) for x in variants]
    assert min(routed) < 1024 < max(routed)
    assert sum(routed) == 3 * 1024
    evidence.write_text(evidence.read_text().replace('S0-S11', 'unknown'))
    with pytest.raises(ValueError, match='monitor scope'):
        monitored_variants(g, evidence, cfg)


def test_cross_configuration_geometry_is_never_scored_as_an_observation():
    template = dict(
        name='Q',
        phase='forward',
        metric='service',
        kind='gemm',
        scope='window',
        unit='us',
        real8=7,
        real9=8,
        calls=9,
        calls8=9,
        calls9=9,
        m=128,
        n=64,
        k=256,
    )
    rows = [
        dict(template, dataset='matched', key='Q/128', step='base', pred=10, err8_pct=42, err9_pct=25),
        dict(template, dataset='matched', key='Q/128', step='final', pred=8, err8_pct=14, err9_pct=0),
        dict(
            template,
            dataset='issue6',
            key='Q/256',
            step='other',
            pred=15,
            m=256,
            real8=None,
            real9=None,
            err8_pct=None,
            err9_pct=None,
        ),
    ]
    (r,) = records(dict(primary={'matched': 'final', 'issue6': 'other'}, details=rows))
    assert r['m'] == 128 and r['issue6_m'] == 256 and r['issue6_predicted'] == 15
    assert r['issue6_device_measured'] is None and r['abs_gain9_pp'] == 25


def test_full_reproduction_includes_five_levels_for_each_primary():
    cmds = list(experiments())
    for name in ('matched', 'issue6'):
        primary = [args for args in cmds if name in args and 'panels' in args and '--levels' in args]
        levels = []
        for args in primary:
            levels.extend(x for x in args[args.index('--levels') + 1 :] if x.isnumeric())
            assert ('four' in args) == (name == 'matched')
        assert sorted(levels) == ['0', '1', '2', '3', '4']
