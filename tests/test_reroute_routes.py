"""Backup physical routes for the native four-card transport recovery example."""
from copy import deepcopy
from pathlib import Path

import pytest

from supernode_sim.analysis import compile_graph
from supernode_sim.config import Config, load_config
from supernode_sim.reroute_routes import alternate_transfers


@pytest.fixture
def scenario():
    path = Path(__file__).resolve().parents[1] / 'examples' / 'training_reliability_reroute.yaml'
    return load_config(path).model_dump()


def faults(data):
    return data['workload']['training']['pretrain']['reliability']['faults']


def compile_routes(data):
    config = Config.model_validate(data)
    graph = compile_graph(config)
    return alternate_transfers(config, graph)


def test_directed_backup_retains_dependencies_and_qos_and_rebuilds_shared_work(scenario):
    scenario['execution']['features']['training_qos'].update(enabled=True, weights={'tp': 3})
    links = scenario['hardware']['explicit_links']
    next(link for link in links if link['id'] == 'r2').update(
        shared_group='relay', shared_Bps=1e8, latency_s=3e-6)
    config = Config.model_validate(scenario)
    graph = compile_graph(config)
    healthy = deepcopy(graph)
    backups = alternate_transfers(config, graph)['primary_loss']
    assert graph == healthy
    assert len(backups) == 12
    assert set(backups) == {e.id for e in graph.events if e.metadata.get('path') == ['p02']}
    for event in graph.events:
        if event.id not in backups:
            continue
        alternate = backups[event.id]
        assert alternate.deps == event.deps and alternate.slots == event.slots
        assert alternate.allocs == event.allocs and alternate.releases == event.releases
        assert alternate.metadata['path'] == ['r0', 'r2']
        assert alternate.metadata['qos_weight'] == 3
        assert alternate.metadata['traffic_class'] == 'tp'
        assert alternate.startup_s == pytest.approx(5e-6)
        size = event.metadata['payload_bytes']
        expected = {k: v for k, v in event.work.items() if k != 'link:p02'}
        expected.update({'link:r0': size, 'link:r2': size, 'shared:relay': size})
        assert alternate.work == expected
        assert alternate.metadata['payload_bytes'] == size
        assert alternate.metadata['physical_bytes_by_domain'] == {'SO': 2 * size}


@pytest.mark.parametrize('routes', [
    {'npu0->npu2': []},
    {'npu0->npu2': ['r0']},
    {'npu0->npu2': ['r2', 'r0']},
    {'npu0->npu2': ['r0', 'missing']},
    {'npu0->npu2': ['p02']},
    {'npu0->npu2': ['r0', 'r2', 'p20', 'r0', 'r2']},
    {'npu0->npu2': ['r0', 'r2'], 'npu2->npu0': ['p20']},
    {'npu0->npu2': ['r0', 'r2'], 'npu0-npu2': ['r0', 'r2']},
    {'npu1->npu3': ['p13']},
])
def test_invalid_backup_does_not_fall_back_to_shortest_path(scenario, routes):
    faults(scenario)['primary_loss']['reroute']['routes'] = routes
    with pytest.raises(ValueError, match='reroute|explicit route|Explicit route|backup'):
        compile_routes(scenario)


def test_disjoint_policies_can_select_separate_su_and_so_routes(scenario):
    links = scenario['hardware']['explicit_links']
    links.extend([dict(id='su_in', src='npu0', dst='switch', domain='SU', bandwidth_Bps=3.4e11),
                  dict(id='su_out', src='switch', dst='npu1', domain='SU', bandwidth_Bps=3.4e11)])
    policy = faults(scenario)['local'] = deepcopy(faults(scenario)['primary_loss'])
    policy['resources'] = ['link:s01']
    policy['reroute']['routes'] = {'npu0->npu1': ['su_in', 'su_out']}
    replacements = compile_routes(scenario)
    assert len(replacements['local']) == 2
    assert all(e.metadata['domains'] == ['SU'] for e in replacements['local'].values())
    assert len(replacements['primary_loss']) == 12
    assert not replacements['local'].keys() & replacements['primary_loss'].keys()


def test_backup_cannot_change_fabric_even_with_unrestricted_default_routing(scenario):
    fault = faults(scenario)['primary_loss']
    fault['reroute']['routes'] = {'npu0->npu2': ['s01', 'p13', 's32']}
    scenario['hardware']['routing_policy'] = 'shortest_hop'
    with pytest.raises(ValueError, match='fabric'):
        compile_routes(scenario)


@pytest.mark.parametrize('resources', [
    ['cpu0.nic.tx'], ['link:missing'], ['link:r0'], ['link:p02', 'link:r2'], ['link:p02', 'link:p20'],
])
def test_every_target_must_be_physical_used_and_covered(scenario, resources):
    faults(scenario)['primary_loss']['resources'] = resources
    with pytest.raises(ValueError, match='reroute'):
        compile_routes(scenario)


def test_separate_links_of_one_send_must_not_have_different_policies(scenario):
    scenario['hardware']['routes'] = {'npu0->npu2': ['r0', 'r2']}
    fault = faults(scenario)['primary_loss']
    fault['resources'] = ['link:r0']
    fault['reroute']['routes'] = {'npu0->npu2': ['p02']}
    faults(scenario)['downstream'] = dict(deepcopy(fault), resources=['link:r2'])
    with pytest.raises(ValueError, match='overlapping'):
        compile_routes(scenario)


def test_an_alternate_cannot_use_another_failing_resource(scenario):
    fault = faults(scenario)['primary_loss']
    faults(scenario)['other'] = dict(deepcopy(fault), resources=['link:p13'])
    scenario['hardware']['explicit_links'].extend([
        dict(id='a', src='npu0', dst='npu1', domain='SO', bandwidth_Bps=1e8),
        dict(id='b', src='npu3', dst='npu2', domain='SO', bandwidth_Bps=1e8)])
    fault['reroute']['routes'] = {'npu0->npu2': ['a', 'p13', 'b']}
    with pytest.raises(ValueError, match='backup.*link:p13'):
        compile_routes(scenario)


def test_cannot_discard_custom_work_attached_to_the_transfer(scenario):
    config = Config.model_validate(scenario)
    graph = compile_graph(config)
    selected = next(e for e in graph.events if 'link:p02' in e.work)
    selected.work['npu0.compute'] = 128
    with pytest.raises(ValueError, match='unmodified'):
        alternate_transfers(config, graph)
