"""The standalone expert invocation uses the training solver's byte ledger."""
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Mechanisms
from supernode_sim.fidelity_megamoe import build_megamoe
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def inputs():
    return load_fidelity_study(EX / 'training_dag_precision.yaml'), read_data(EX / 'training_megamoe.yaml')


def simulate(study, raw, level=4, *, reference=False):
    resolved, graph, ports, plan = build_megamoe(study, raw, reference=reference)
    compiler = Compiler(resolved, graph, level, Mechanisms.detailed(), ports=ports, schedule=plan)
    return compiler.run()


@pytest.mark.parametrize('phase', ['forward', 'backward'])
@pytest.mark.parametrize('level', range(5))
def test_example_both_directions_uses_real_dag_dependencies(phase, level):
    study, raw = inputs()
    raw.update(phase=phase)
    q, ev = simulate(study, raw, level)
    ref, original = simulate(study, raw, level, reference=True)
    assert q['work'] == ref['work']
    assert q['work']['SU'] == raw['dispatch_bytes'] + raw['combine_bytes']
    assert 'moe_dispatch' not in ref
    if level == 0:
        assert not ev and not original
        return
    assert q['mgraph_max_error_s'] < 1e-12 and q['exposed_s'] == 0
    assert q['compute_s'] == pytest.approx(q['step_s'])
    qd = q['moe_dispatch']
    assert qd['ep_blocks'] == 2 * raw['chunks'] and qd['routed_blocks'] == raw['chunks']
    assert qd['commands'] == 3 * raw['chunks']
    assert qd['control_sum_s'] == pytest.approx(
        qd['commands'] * raw['control']['cycles_per_command'] / raw['control']['clock_hz']
    )
    assert ev[0]['op'] == 'scatter' and ev[1]['op'] == 'shared'
    assert ev[0]['end_s'] == ev[1]['start_s'] == ev[2]['start_s']
    first, last = ('dispatch', 'combine') if phase == 'forward' else ('combine', 'dispatch')
    assert len(ev) == 2 + 3 * raw['chunks']
    for i in range(raw['chunks']):
        begin = 2 + 3 * i
        arrive, expert, depart = ev[begin:begin+3]
        assert [arrive['op'], expert['op'], depart['op']] == [first, 'routed', last]
        assert expert['start_s'] >= max(ev[1]['end_s'], arrive['end_s'])
        assert depart['start_s'] >= expert['end_s']
        if i:
            assert arrive['start_s'] >= ev[begin - 3]['end_s']
            assert expert['start_s'] >= ev[begin - 2]['end_s']
    # Next exchange need not wait for all compute on this chunk.
    assert ev[5]['start_s'] < ev[3]['end_s']
    for e, old in zip(ev, original, strict=True):
        if e['kind'] == 'ep':
            assert e['legs'][0]['work']['board:d0.AIV'] > 0
            assert old['legs'][0]['work']['board:d0.SDMA'] > 0
            assert 'board:d0.SDMA' not in e['legs'][0]['work']


def test_nonuniform_experts_and_odd_chunks_count_weights_only_once():
    study, raw = inputs()
    raw.update(hidden=1024, intermediate=512, shared_experts=2, expert_rows=[0, 1, 100, 923],
               ep_group=[0, 4], dispatch_bytes=65537, combine_bytes=131074, chunks=3)
    before = study.model_dump()
    local, graph, _, _ = build_megamoe(study, raw)
    assert study.model_dump() == before
    assert local.operator_model.moe.panel_policy == 'paired'
    shared = graph.recipes['shared'].parts[0].kernel
    assert (shared.hidden, shared.intermediate, shared.rows) == (1024, 512, [512, 512])
    assert graph.recipes['routed'].parts[0].kernel.rows == raw['expert_rows']
    grouped, events = simulate(study, raw)
    single, _ = simulate(study, dict(raw, chunks=1))
    assert grouped['work'] == pytest.approx(single['work'])
    for op in ('dispatch', 'combine'):
        chunks = [e['legs'][0]['size'] for e in events if e['op'] == op]
        assert len(chunks) == raw['chunks']
        assert sum(chunks) == raw[op + '_bytes'] and max(chunks) - min(chunks) == 1
    assert grouped['work']['SO'] == raw['dispatch_bytes'] + raw['combine_bytes']


def test_direct_keeps_index_reads_and_aiv_math_and_no_duplicate_ep():
    study, raw = inputs()
    raw.pop('scatter')
    staged, old = simulate(study, raw)
    direct, new = simulate(study, dict(raw, scatter='direct'))
    model = study.models[raw['model']]
    rows = raw['tokens'] * model.top_k
    assert staged['work']['HBM'] - direct['work']['HBM'] == 4 * rows * model.hidden
    assert new[0]['legs'][0]['work']['HBM'] == 4 * rows
    assert old[0]['flops'] == new[0]['flops'] == rows * model.hidden
    assert direct['work']['flops'] == staged['work']['flops']
    assert direct['work']['SU'] == staged['work']['SU']
    assert direct['moe_dispatch']['commands'] == staged['moe_dispatch']['commands']


@pytest.mark.parametrize('invalid', [
    dict(duration_us=1), dict(chunks=0), dict(chunks=2048), dict(combine_bytes=2),
    dict(control={}), dict(control=dict(engines=1, cycles_per_command=2, clock_hz=1e9, latency_us=2)),
    dict(expert_rows=[1024]), dict(expert_rows=[2, 256, 256, 384]), dict(rank=7),
    dict(ep_group=[0, 0]), dict(ep_group=[0, 2, 4]), dict(model='missing'), dict(cards=16),
])
def test_only_valid_structure_is_accepted(invalid):
    study, raw = inputs()
    with pytest.raises(ValueError):
        build_megamoe(study, dict(raw, **invalid))


@pytest.mark.parametrize('reference', [False, True])
def test_no_fictitious_shared_expert_entry(reference):
    study, raw = inputs()
    with pytest.raises(ValueError, match='shared expert entry'):
        build_megamoe(study, dict(raw, shared_experts=0), reference=reference)
    study.models[raw['model']].shared = 0
    with pytest.raises(ValueError, match='shared expert entry'):
        build_megamoe(study, raw, reference=reference)
