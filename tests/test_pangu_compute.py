"""Resource and interval checks without private observations."""
from pathlib import Path

import pytest

from scripts.assess_pangu_compute import layers
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.training_fidelity import load_fidelity_study

EX = Path(__file__).resolve().parents[1] / 'examples'


def transfer(read, write, *, stream=True, hardware_Bps=None, **board):
    study = load_fidelity_study(EX / 'training_dag_precision.yaml')
    if hardware_Bps:
        study.hardware.hbm_Bps = hardware_Bps
    graph = Graph(source={}, cards=8, positions=1, groups={}, rank=0,
                  recipes={'copy': dict(parts=[dict(name='move', kernel=dict(
                      kind='work', operations=0, read_bytes=read, write_bytes=write))])},
                  nodes=[dict(id=0, recipe='copy', stream='main', op='layout', phase='F')])
    if stream:
        board.setdefault('streaming_parts', ['move'])
    s = DagSchedule(source={}, board=board)
    return Compiler(study, graph, 4, Mechanisms.detailed(), schedule=s)


def test_multibuffered_io_has_fill_drain_and_conserves_hbm():
    size = 128 * 1024 * 1024
    ref = transfer(size, size, stream=False)
    model = transfer(size, size)
    before, _ = ref.run()
    after, _ = model.run()
    assert before['work'] == after['work']
    assert after['work']['HBM'] == 2 * size
    part = model.detail['copy'][0]['result']
    assert part['streaming_waves'] == 32
    assert after['step_s'] == pytest.approx(size * (1 + 1 / 32) / model.est.bandwidth)
    assert after['step_s'] < before['step_s']
    resources = after['board']['resources']
    assert resources['board:d0.HBM.R']['demand'] == size / 2
    assert resources['board:d0.HBM.W']['demand'] == size / 2
    assert resources['board:d0.L2']['demand'] == size


@pytest.mark.parametrize('read,write', [(2048, 2048), (2**26, 0), (0, 2**26)])
def test_single_wave_and_one_way_transfers_get_no_overlap(read, write):
    old, _ = transfer(read, write, stream=False).run()
    new, _ = transfer(read, write).run()
    assert old['step_s'] == pytest.approx(new['step_s'])


def test_streaming_respects_bus_and_directional_limits():
    size = 2**26
    for opts, seconds in ((dict(hardware_Bps=1e12), 2*size/8e11),
                          (dict(hbm_Bps=1e12), 2*size/1e12),
                          (dict(hbm_read_Bps=1e11), size/1e11)):
        q, _ = transfer(size, size, **opts).run()
        assert q['step_s'] == pytest.approx(seconds)


def test_only_matching_bytes_of_a_single_program_share_an_out_slot():
    # Two independent programs cannot implicitly turn a read and an
    # unrelated write into one double-buffered copy.
    size = 2**26
    model = transfer(size, 0)
    graph = model.graph.model_dump()
    graph['recipes']['sink'] = dict(parts=[dict(name='store', kernel=dict(
        kind='work', operations=0, read_bytes=0, write_bytes=size))])
    graph['nodes'].append(dict(id=1, phase='F', op='store', stream='other', recipe='sink'))
    model.graph = Graph.model_validate(graph)
    restricted, _ = model.run()
    assert restricted['step_s'] == pytest.approx(2 * size / model.est.bandwidth)
    assert restricted['board']['resources']['board:d0.OUT']['demand'] == size
    model.schedule.board.streaming_scope = 'board'
    separate, _ = model.run()
    assert separate['work'] == restricted['work']
    assert separate['step_s'] == pytest.approx(size / model.est.bandwidth)


def test_partial_l2_hit_does_not_serialize_the_streaming_consumer():
    size = 2**24
    model = transfer(size, size)
    model.graph.nodes.append(model.graph.nodes[0].model_copy(update={'id': 1}))
    pool = dict(stream='main', capacity_bytes=4096, tensors=[
        dict(name='x', size=4096, writer=dict(node=0), readers=[dict(node=1)])])
    model.schedule = DagSchedule(source={}, fifo_streams=['main'],
                                board=dict(streaming_parts=['move'], residency=[pool]))
    result, (first, last) = model.run()
    assert result['work']['HBM'] == 4 * size - 4096
    assert last['solo_s'] < first['solo_s']
    assert result['board']['resources']['board:d0.L2']['demand'] == 2 * size


def test_inconsistent_streaming_declarations_fail():
    with pytest.raises(ValueError, match='Unknown streaming'):
        transfer(1024, 1024, streaming_parts=['other']).run()
    with pytest.raises(ValueError, match='MTE path'):
        transfer(1024, 1024, compute={'path':'sdma'}).run()
    with pytest.raises(ValueError, match='Duplicate streaming'):
        transfer(1024, 1024, streaming_parts=['move', 'move'])
    with pytest.raises(ValueError, match='double buffering'):
        c = transfer(1024, 1024)
        c.study.compute.input_buffers = 1
        c.run()


def test_sample_score_counts_fused_ep_once_and_ignores_external_comms():
    rows = []
    events = []
    for layer in (7, 15, 36, 37):
        for direction in 'FB':
            rows.append(dict(windows=f'{direction}{layer}', real8_ms=2., real9_ms=3.))
            for kind, start, end in [('compute', 0, .002), ('ep', .001, .003), ('hccl', 0, .010)]:
                events.append(dict(kind=kind, start_s=start, end_s=end,
                                   layer=layer, phase=direction+'2'))
    results = layers(events, rows)
    assert len(results) == 8
    assert all((r['pred'], r['delta8'], r['delta9']) == (3, 1, 0) for r in results)
    with pytest.raises(ValueError, match='eight'):
        layers(events, rows[:-1])
