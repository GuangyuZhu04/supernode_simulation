"""Full-rank probes, projected transport, and hard data edges."""

from pathlib import Path
import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_schedule import DagSchedule
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study
from scripts.pangu_schedule_cases import handoff_fabric

EX = Path(__file__).resolve().parents[1] / 'examples'


def study(width=32):
    raw = read_data(EX / 'training_dag_precision.yaml')
    raw.update(cards=[width], su_size=width, fsdp=width)
    raw['hardware']['su_rtt_us'] = {width: 4.2}
    return load_fidelity_study(raw)


def example(size=32):
    return Graph.model_validate(
        dict(
            source={},
            cards=size,
            rank=0,
            positions=size,
            groups={'dense': list(range(size))},
            recipes={'r': dict(kind='reducescatter', group='dense', buckets=[2104754176, 1048576])},
            nodes=[dict(id=7, op='rs', recipe='r', stream='r', phase='B')],
        )
    )


def config(algorithm):
    return dict(name='w', nodes=[7], fabric=handoff_fabric('rs', algorithm))


def compiler(level, plan, *, graph=None):
    return Compiler(
        study(),
        graph or example(),
        level,
        Mechanisms.detailed(),
        ports=PortModel(keep_intervals=False),
        schedule=DagSchedule(source={}, **plan),
    )


@pytest.mark.parametrize('level', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('algorithm', ['natural', 'striped', 'hierarchical'])
def test_physical_subgraph_matches_whole_communicator_with_ordered_buckets(level, algorithm):
    win = config(algorithm)
    control = dict(clock_hz=1e9, cycles_per_command=512, rules=[dict(per_call=3, per_round=1)])
    full = compiler(
        level, dict(physical=win['fabric'], ranks=dict(mode='full', sync_ops=['rs']), control=control)
    )
    project = compiler(level, dict(windows=[win], control=control))
    a, x = full.run()
    b, y = project.run()
    assert a['work']['HBM'] == pytest.approx(b['work']['HBM'])
    assert a['work']['SU'] == pytest.approx(b['work']['SU'])
    assert len(b['collective_windows']) == 2
    if not level:
        assert b['step_s'] == max(b['resource_bounds_s'].values()) and not x and not y
        return
    assert a['global_step_s'] == pytest.approx(b['step_s'], rel=1e-9)
    assert a['commands'] == b['commands']
    for p, q in zip(x, y, strict=True):
        assert q['end_s'] == pytest.approx(p['end_s'])
        assert q['end_s'] - q['start_s'] == pytest.approx(q['isolated_transport_s'] + q['control_s'])
        assert q['rounds'] == p['rounds']
    assert b['port_summary']['payload_bytes'] == pytest.approx(a['port_summary']['payload_bytes'] / 32)


def test_binding_does_not_duplicate_wait_or_affect_other_same_name_calls():
    g = example().model_dump()
    g['nodes'].append(dict(g['nodes'][0], id=8, deps=[7]))
    g = Graph.model_validate(g)
    c = compiler(4, dict(windows=[config('striped')], ranks=dict(mode='adaptive', sync_nodes=[7])), graph=g)
    result, events = c.run()
    assert ['window' in e for e in events] == [True, True, False, False]
    assert ['cohort' in e for e in events] == [True, True, False, False]
    assert len(c.group_coverage) == 2 and result['events'] == 4
    assert events[0]['solo_s'] > events[2]['solo_s']
    assert events[2]['start_s'] == events[1]['end_s']


@pytest.mark.parametrize(
    'changes',
    [
        dict(windows=[config('natural')] * 2),
        dict(windows=[config('natural')], ranks=dict(mode='adaptive', sync_nodes=[])),
        dict(windows=[config('natural')], ranks=dict(mode='adaptive', sync_nodes=[7, 7])),
        dict(windows=[config('natural')], ranks=dict(mode='adaptive', sync_nodes=[8])),
        dict(windows=[dict(config('natural'), nodes=[123])]),
        dict(windows=[config('natural')], physical=config('natural')['fabric'], ranks=dict(mode='full')),
    ],
)
def test_invalid_bindings(changes):
    with pytest.raises(ValueError):
        compiler(1, changes).run()
