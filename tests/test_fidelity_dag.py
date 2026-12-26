"""Untimed representative-rank DAG contracts. Expected work comes from shapes."""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from supernode_sim.config import read_data
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.training_fidelity import load_fidelity_study


EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
STUDY = EXAMPLES / 'training_dag_study.yaml'
GRAPH = EXAMPLES / 'training_dag_synthetic.yaml'


def compiler(level=4, policy=None):
    study = load_fidelity_study(STUDY)
    graph = Graph.model_validate(read_data(GRAPH))
    return Compiler(study, graph, level, policy or Mechanisms.detailed())


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('policy', [Mechanisms(), Mechanisms.detailed()])
def test_synthetic_work_from_shapes_and_activity_partition(level, policy):
    c = compiler(level, policy)
    summary, events = c.run()
    projections = 2 * 512 * 256 * (512 + 256 + 8)
    pairs = sum(n * (n + 1) // 2 for n in (512, 320, 192))
    attention = 2 * pairs * (64 + 64) * 4 // 2
    shared_and_routed = 6 * 256 * 128 * (512 + 1024)
    vectors = (6 + 2) * 512 * 256 + 512 * 8 * (2 + 2)
    work = summary['work']
    assert work['flops'] == 3 * (projections + attention + shared_and_routed) + vectors
    # BF16 AG + FP32 RS. Each domain gets its number of peers' worth of shards.
    dense = (2 + 4) * 256 * (512 + 256 + 8 + 3 * 128) // 8
    expert = (2 + 4) * 4 * 3 * 256 * 128 // 4
    cp = 2 * (262144 + 131072)
    ep = 4 * 131072 + 2 * 262144
    assert work['SU'] == 3 * dense + expert + cp + ep + 64
    assert work['SO'] == 4 * dense + 2 * expert
    assert summary['positions'] == 4 * 1024
    assert summary['positions_per_s'] == pytest.approx(4096 / summary['step_s'])
    assert summary['bandwidth_Bps'] == {'SU': 160e9, 'SO': 160e9}
    assert summary['capacities']['inject'] == 320e9
    assert summary['compute_s'] + summary['exposed_s'] == pytest.approx(summary['step_s'])
    assert summary['comm_s'] == pytest.approx(summary['overlap_s'] + summary['exposed_s'])
    bound = max(summary['resource_bounds_s'].values())
    if not level:
        assert summary['basis'] == 'lower_bound' and not events
        assert summary['step_s'] == pytest.approx(bound)
        return
    assert len(events) == summary['events'] == (35 if policy.buckets else 29)
    assert summary['step_s'] >= bound
    assert summary['overlap_s'] > 0
    assert summary['step_s'] == max(e['end_s'] for e in events)
    local = 0
    streams = {}
    for event in sorted(events, key=lambda x: x['start_s']):
        assert all(events[i]['end_s'] <= event['start_s'] for i in event['deps'])
        assert streams.get(event['stream'], 0.0) <= event['start_s']
        streams[event['stream']] = event['end_s']
        for leg in event['legs']:
            if leg['lane'] == 'Compute':
                local += leg['work']['HBM']
            else:
                assert leg['work']['HBM'] == 2 * leg['size']
                assert leg['work']['inject'] == leg['size']
    assert work['HBM'] == pytest.approx(local + 2 * (work['SU'] + work['SO']))


def test_expansion_preserves_bucket_boundaries_and_final_dependencies():
    c = compiler()
    jobs = c.compile()
    dense = [job for job in jobs if job['recipe'] == 'dense_ag']
    assert [sum(leg['size'] for leg in j['legs']) for j in dense] == [229376, 114688, 175616]
    assert [j['bucket'] for j in dense] == [0, 1, 2]
    assert [j['deps'] for j in dense] == [[], [dense[0]['id']], [dense[1]['id']]]
    by_node = {j['node']: j['id'] for j in jobs}
    assert jobs[by_node[3]]['deps'] == [by_node[0], by_node[1]]
    assert next(j for j in jobs if j['node'] == 28)['deps'] == [by_node[22], by_node[27]]
    base = compiler(policy=Mechanisms()).compile()
    assert base[0]['calls'] == 3 and base[0]['algorithm'] == 'uniform_rounds'
    assert base[28]['deps'] == [27]
    # Explicit optional ordering also applies if the producer has a larger ID.
    c.graph.nodes[1].ordered_after = [2]
    assert c.compile()[by_node[1]]['deps'] == [by_node[2]]


def test_refined_chains_repeats_and_fractional_expert_costs():
    c = compiler()
    ev = c.compile()
    assert [item['name'] for item in c.detail['qkv']] == ['project', 'pack_cp']
    qkv = next(x for x in ev if x['recipe'] == 'qkv')
    assert [(leg['stage'], leg['step']) for leg in qkv['legs']] == [(0, 'project'), (1, 'pack_cp')]
    assert [leg['duration_s'] for leg in qkv['legs']] == pytest.approx(
        [x['result']['service_s'] for x in c.detail['qkv']]
    )
    assert c.detail['qkv'][0]['result']['gemm_policy'] == 'dataflow'
    assert c.detail['attention_grad'][0]['result']['recompute_flops'] > 0
    assert c.detail['expert_grad'][0]['result']['stages']
    expert = c.detail['expert_half'][0]['result']
    grouped = [e for e in ev if e['recipe'] == 'expert_half']
    assert sum(e['flops'] for e in grouped) == expert['flops']
    assert sum(e['legs'][0]['work']['HBM'] for e in grouped) == expert['hbm_bytes']
    residual = next(e for e in ev if e['recipe'] == 'residual')
    assert residual['flops'] == 2 * 131072
    assert residual['legs'][0]['work']['HBM'] == 2 * (524288 + 262144)
    assert c.detail['counts'][0]['rendezvous_s'] > 0
    assert c.detail['ep_half'][0]['rendezvous_s'] == 0
    assert c.detail['ep_half'][0]['algorithm'] == 'direct'
    assert c.detail['expert_rs'][0]['algorithm'] == 'recursive'
    assert c.detail['expert_rs'][1]['algorithm'] == 'recursive'
    c.graph.recipes['expert_rs'].algorithm = 'ring'
    c.compile()
    assert c.detail['expert_rs'][1]['algorithm'] == 'ring'
    # Calling run after compile should not accumulate work a second time.
    before = dict(c.ledger)
    assert c.run()[0]['work'] == before


def test_fused_transfer_is_compute_and_same_payload_external_is_communication():
    raw = read_data(GRAPH)
    raw['nodes'] = [dict(id=5, stream='ep', op='dispatch', recipe='ep_half', phase='F')]
    for fused in (True, False):
        raw['recipes']['ep_half']['fused'] = fused
        c = Compiler(load_fidelity_study(STUDY), Graph.model_validate(raw), 4, Mechanisms(protocols=True))
        summary, (ev,) = c.run()
        assert ev['kind'] == ('ep' if fused else 'hccl')
        assert summary['work']['SU'] == 131072 and summary['work']['HBM'] == 262144
        assert summary['overlap_s'] == 0
        assert summary['compute_s' if fused else 'exposed_s'] == summary['step_s']
        assert summary['comm_s' if fused else 'compute_s'] == 0


def test_invalid_graph_references_groups_and_cycles():
    for update in [
        dict(rank=8),
        dict(groups={'dense': [0, 0]}),
        dict(groups={'dense': [1, 2]}),
        dict(groups={'dense': [0, 8]}),
        dict(groups={}),
        dict(positions=0),
    ]:
        with pytest.raises(ValidationError):
            Graph.model_validate(read_data(GRAPH) | update)
    for bad in [dict(id=1), dict(deps=[0]), dict(ordered_after=[500]), dict(recipe='missing')]:
        doc = read_data(GRAPH)
        doc['nodes'][0].update(bad)
        with pytest.raises(ValidationError):
            Graph.model_validate(doc)
    for level in (0, 4):
        c = compiler(level)
        c.graph.nodes[0].ordered_after = [3]
        with pytest.raises(ValueError, match='[Cc]ycl'):
            c.run()
    study = load_fidelity_study(STUDY)
    graph = Graph.model_validate(read_data(GRAPH))
    with pytest.raises(ValueError, match='[Cc]ard'):
        Compiler(study, graph.model_copy(update={'cards': 16}), 4, Mechanisms())
    with pytest.raises(ValueError, match='[Pp]rotocol'):
        Compiler(study, graph, 4, Mechanisms(rendezvous=True))
    with pytest.raises(ValueError, match='L4'):
        compiler(3).run(bind=lambda jobs, initial: jobs)


def test_reject_nonstructural_inputs_even_if_not_selected():
    for key in ('duration_s', 'start_s', 'launch_us', 'floor_us', 'ready_us'):
        raw = read_data(GRAPH)
        raw['nodes'][0][key] = 10
        with pytest.raises(ValidationError):
            Graph.model_validate(raw)
    for key, kernel in [
        ('parts', dict(kind='barrier', launch_us=1.0)),
        ('refined', dict(kind='norm', elements=32, launch_us=1.0)),
        ('parts', dict(kind='work', operations=0, read_bytes=0, write_bytes=0)),
    ]:
        raw = read_data(GRAPH)
        raw['recipes']['norm'][key][0]['kernel'] = kernel
        with pytest.raises(ValidationError):
            Graph.model_validate(raw)
    for change in [dict(buckets=[]), dict(buckets=[0]), dict(buckets=[math.inf]), dict(duration_s=1.0)]:
        raw = read_data(GRAPH)
        raw['recipes']['expert_ag'].update(change)
        with pytest.raises(ValidationError):
            Graph.model_validate(raw)
    graph = Graph.model_validate(read_data(GRAPH))
    for changes in [
        dict(calibration_scope={}),
        dict(adam_effective_Bps=1e12),
        dict(moe=dict(launch_us=1.0)),
        dict(rules=read_data(EXAMPLES / 'training_fidelity_operators.yaml')['operator_model']['rules']),
    ]:
        doc = read_data(STUDY)
        doc['operator_model'].update(changes)
        with pytest.raises(ValueError):
            Compiler(load_fidelity_study(doc), graph, 4, Mechanisms.detailed())


@pytest.mark.parametrize(
    'kind,algorithm',
    [('broadcast', 'recursive'), ('allreduce', 'direct'), ('alltoallv', 'tree'), ('p2p', 'ring')],
)
def test_reject_collective_protocol_mismatch_at_load_time(kind, algorithm):
    raw = read_data(GRAPH)
    raw['recipes']['dense_ag'].update(kind=kind, algorithm=algorithm)
    with pytest.raises(ValidationError, match='does not match'):
        Graph.model_validate(raw)


@pytest.mark.parametrize('policy', [Mechanisms(), Mechanisms.detailed()])
def test_dag_rejects_launch_overrides_from_unused_study_auxiliaries(policy):
    raw = read_data(STUDY)
    raw['operator_model']['auxiliary_per_layer'] = [
        dict(kind='norm', elements=2048),
        dict(kind='barrier', launch_us=1.0),
    ]
    study = load_fidelity_study(raw)
    with pytest.raises(ValueError, match='structural operator_model'):
        Compiler(study, Graph.model_validate(read_data(GRAPH)), 4, policy)


def test_parallel_compute_streams_cannot_exceed_a_chip():
    raw = read_data(GRAPH)
    raw['recipes'] = {
        'v': dict(
            parts=[
                dict(
                    name='vector', kernel=dict(kind='work', operations=100000, read_bytes=0, write_bytes=0)
                )
            ]
        )
    }
    raw['nodes'] = [dict(id=i, stream=str(i), op='vector', recipe='v', phase='F') for i in range(2)]
    c = Compiler(load_fidelity_study(STUDY), Graph.model_validate(raw), 4, Mechanisms.detailed())
    summary, ev = c.run()
    assert ev[0]['start_s'] == ev[1]['start_s'] == 0
    assert summary['step_s'] == pytest.approx(200000 / c.est.vector)
    assert summary['step_s'] == pytest.approx(summary['resource_bounds_s']['Compute'])


@pytest.mark.parametrize('order,expected_us', [('CM', 2), ('MC', 3)])
def test_part_stages_match_explicit_dependencies_under_contention(order, expected_us):
    # At the study's vector and HBM rates each part occupies just one resource
    # for 1 us. A second stream reads for 1 us starting at t=0. Only C can
    # overlap that read at full speed, so reversing the chain changes the step.
    raw = read_data(GRAPH)
    study = load_fidelity_study(STUDY)
    parts = {
        name: dict(name=name, kernel=dict(kind='work', operations=ops, read_bytes=size, write_bytes=0))
        for name, ops, size in [('C', 13_000_000, 0), ('M', 0, 1_310_720)]
    }
    raw['recipes'] = {k: dict(parts=[x]) for k, x in parts.items()}
    raw['recipes']['chain'] = dict(parts=[parts[k] for k in order])

    def node(i, recipe, stream, *deps):
        return dict(id=i, stream=stream, op=recipe, recipe=recipe, phase='F', deps=list(deps))

    other = node(2, 'M', 'b')
    raw['nodes'] = [node(0, 'chain', 'a'), other]
    graph = Graph.model_validate(raw)
    coarse, _ = Compiler(study, graph, 4, Mechanisms()).run()
    staged, (chain, _) = Compiler(study, graph, 4, Mechanisms(part_stages=True)).run()
    raw['nodes'] = [node(0, order[0], 'a'), node(1, order[1], 'a', 0), other]
    explicit, events = Compiler(study, Graph.model_validate(raw), 4, Mechanisms()).run()

    assert coarse['step_s'] * 1e6 == pytest.approx(2.5)
    assert explicit['step_s'] * 1e6 == pytest.approx(expected_us)
    assert staged['step_s'] == pytest.approx(explicit['step_s'])
    assert staged['work'] == coarse['work'] == explicit['work']
    assert chain['solo_s'] * 1e6 == pytest.approx(2)
    assert len(chain['legs']) == 2
    for leg, event in zip(chain['legs'], events[:2], strict=True):
        assert leg['step'] == event['op']
        assert leg['start_s'] == pytest.approx(event['start_s'])
        assert leg['end_s'] == pytest.approx(event['end_s'])


def test_part_stages_scale_repeats_and_keep_stream_and_consumers_blocked():
    raw = read_data(GRAPH)
    chain = raw['recipes']['qkv']['refined']
    chain[0].update(repeat=10_000_000, fraction=0.25)
    chain[1].update(repeat=3, fraction=0.5)
    raw['nodes'] = [
        dict(id=0, stream='a', op='chain', phase='F', recipe='qkv'),
        dict(id=1, stream='a', op='queued', phase='F', recipe='norm'),
        dict(id=2, stream='b', op='consumer', phase='F', recipe='norm', deps=[0]),
    ]
    study = load_fidelity_study(STUDY)
    graph = Graph.model_validate(raw)
    coarse = Mechanisms(primitives=True)
    fine = Mechanisms(primitives=True, part_stages=True)
    assert Compiler(study, graph, 0, coarse).compile() == Compiler(study, graph, 0, fine).compile()
    before, old = Compiler(study, graph, 4, coarse).run()
    after, (first, queued, consumer) = Compiler(study, graph, 4, fine).run()
    assert len(old[0]['legs']) == 1 and len(first['legs']) == 2
    assert first['solo_s'] == pytest.approx(old[0]['solo_s'])
    assert before['work'] == after['work']
    assert before['resource_bounds_s'] == after['resource_bounds_s']
    assert before['step_s'] == pytest.approx(after['step_s'])
    assert first['legs'][0]['end_s'] == first['legs'][1]['start_s']
    assert first['end_s'] == first['legs'][1]['end_s'] == queued['start_s'] == consumer['ready_s']


@pytest.mark.parametrize('level', [0, 1, 4])
def test_shared_injection_limit_is_independent_of_rail_rates(level):
    raw = read_data(GRAPH)
    raw['nodes'] = [dict(id=0, stream='net', op='gather', recipe='dense_ag', phase='F')]
    raw['endpoint_Bps'] = 1e9
    c = Compiler(load_fidelity_study(STUDY), Graph.model_validate(raw), level, Mechanisms.detailed())
    summary, _ = c.run()
    expected = sum(raw['recipes']['dense_ag']['buckets']) / 1e9
    assert summary['resource_bounds_s']['inject'] == pytest.approx(expected)
    assert summary['step_s'] >= expected - 1e-12


def test_window_feedback_isolated_to_the_selected_occurrence():
    from supernode_sim.fidelity_feedback import bind_dag

    raw = read_data(GRAPH)
    raw['nodes'] = [
        dict(id=i, stream='ag', op='repeated', phase='F', recipe='dense_ag') for i in range(3)
    ]
    c = Compiler(load_fidelity_study(STUDY), Graph.model_validate(raw), 4, Mechanisms.detailed())
    jobs = c.compile()
    target, twin = jobs[0], jobs[3]
    assert target['legs'] is not twin['legs']
    assert target['legs'][0]['work'] is not twin['legs'][0]['work']
    # Even callers outside Compiler can pass aliased transfer lists.
    twin['legs'] = target['legs']
    window = dict(config=dict(operations=[dict(name='ag', ranks=target['ranks'])]),
                  operations=[dict(rank=0, op='ag', kind='allgather', start_s=0, end_s=1e-3,
                                   sent_bytes=sum(leg['size'] for leg in target['legs']))])
    bound = bind_dag(jobs,window,0,{0:['ag']})
    assert [x['id'] for x in bound if any(leg['lane']=='window' for leg in x['legs'])]==[0]
    assert not any(leg['lane']=='window' for job in jobs for leg in job['legs'])
