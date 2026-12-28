"""Causal CPU / runtime / device clocks, using hand-computable synthetic inputs."""

from copy import deepcopy
import csv
import json
from math import fsum
from pathlib import Path
import subprocess
import sys

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_control import ControlPlan, control_jobs
from supernode_sim.fidelity_dag_schedule import audit_schedule
from supernode_sim.fidelity_host import HostPlan, attach_host, host_summary


def task(i, stream, service=10, *, op=None, deps=(), rank=0, node=None, bucket=0, kind='compute'):
    return dict(
        id=i,
        node=i if node is None else node,
        bucket=bucket,
        op=op or f'n{i}',
        stream=stream,
        rank=rank,
        phase='F',
        layer=0,
        kind=kind,
        startup_s=0.0,
        deps=list(deps),
        legs=[dict(duration_s=service * 1e-6, work={'resource': service}, size=8)],
    )


def hccl(i, stream, *, ranks=None, **kw):
    return dict(
        task(i, stream, kind='hccl', **kw),
        collective='allreduce',
        ranks=ranks or [0, 1],
        rounds=2,
        startup_s=1e-6,
    )


def plan(**changes):
    defaults = dict(clock_hz=1e9, submit_cycles=1000, runtime_cycles=2000, runtime_depth=10, queue_depth=10)
    return HostPlan(**(defaults | changes))


def control(prepare, **changes):
    rule = dict(kinds=['allreduce'], per_call=2, per_round=1, per_peer_batch=1, prepare_commands=prepare)
    return ControlPlan(clock_hz=1e9, cycles_per_command=1000, rules=[rule | changes])


def attach(jobs, config, *, level=4, order=None, ctl=None):
    first, last = {}, {}
    for slot, j in enumerate(jobs):
        first.setdefault(j['node'], slot)
        last[j['node']] = slot
    if ctl:
        control_jobs(ctl, jobs, level)
    attach_host(config, jobs, first, last, level, node_order=order)


def check(jobs):
    before = deepcopy(jobs)
    spans = []
    events = replay(jobs, {'resource': 1e7}, on_interval=lambda *args: spans.append(args))
    assert jobs == before
    path, residual = audit_schedule(events, 0)
    assert residual < 1e-12
    assert fsum(p['service_s'] for p in path) == pytest.approx(max(e['end_s'] for e in events))
    assert spans[0][0] == 0 and spans[-1][1] == max(e['end_s'] for e in events)
    for e in events:
        if 'host_order' in e:
            assert e['ready_s'] == max(e['device_ready_s'], e['host_ready_s'])
    return events, path, spans


def test_submit_runtime_and_enqueue_are_hidden_under_prior_device_work():
    jobs = [task(0, 'dev'), task(1, 'dev', deps=[0])]
    attach(jobs, plan())
    (first, second), path, intervals = check(jobs)
    assert first['host_start_s'] == 0
    assert first['host_end_s'] == first['runtime_start_s'] == pytest.approx(1e-6)
    assert first['runtime_end_s'] == first['start_s'] == pytest.approx(3e-6)
    assert second['host_start_s'] == first['host_end_s']
    assert second['host_end_s'] == pytest.approx(2e-6)
    assert second['runtime_start_s'] == first['runtime_end_s']
    assert second['runtime_queue_s'] == pytest.approx(1e-6)
    assert second['runtime_end_s'] == pytest.approx(5e-6)
    assert second['device_ready_s'] == first['end_s'] == second['start_s']
    assert second['end_s'] == pytest.approx(23e-6)
    assert all(not rates for _, end, rates in intervals if end <= first['start_s'])
    assert [p['op'] for p in path] == ['host_submit', 'runtime_enqueue', 'n0', 'n1']
    stats = host_summary([first, second])
    assert stats['submissions'] == 2 and stats['host_exposed_sum_s'] == pytest.approx(3e-6)


@pytest.mark.parametrize('trigger,expected', [('start', 3), ('end', 13)])
def test_cpu_hook_is_distinct_from_a_device_wait(trigger, expected):
    jobs = [task(0, 'a'), task(1, 'b')]
    attach(jobs, plan(hooks=[dict(producer=0, at=trigger, consumer=1, cycles=1000)]))
    (a, b), path, _ = check(jobs)
    assert b['host_start_s'] == a[trigger + '_s'] == pytest.approx(expected * 1e-6)
    assert b['host_fence_s'] == pytest.approx((expected - 1) * 1e-6)
    assert b['host_submit_s'] == pytest.approx(2e-6)
    assert b['start_s'] == pytest.approx((expected + 4) * 1e-6)
    assert any(p['op'] == 'host_submit' and p['event'] == 1 for p in path)


def test_bounded_runtime_fifo_and_device_queue_backpressure():
    jobs = [task(i, 'a') for i in range(5)]
    attach(jobs, plan(runtime_depth=1, queue_depth=1))
    es, path, _ = check(jobs)
    assert es[2]['host_start_s'] == es[1]['runtime_start_s']
    assert es[2]['host_backpressure_s'] == pytest.approx(1e-6)
    assert es[2]['runtime_start_s'] == es[1]['start_s'] == pytest.approx(13e-6)
    assert es[2]['device_backpressure_s'] == pytest.approx(8e-6)
    assert es[3]['host_start_s'] == es[2]['runtime_start_s']
    assert es[3]['host_backpressure_s'] == pytest.approx(9e-6)
    assert es[-1]['end_s'] == pytest.approx(53e-6)
    for left, right in zip(es, es[1:]):
        assert left['runtime_start_s'] <= right['host_start_s']
        assert left['start_s'] <= right['runtime_start_s']
    assert replay(es, {'resource': 1e7}) == es


def test_disjoint_stream_slots_and_application_submission_order():
    jobs = [task(0, 'slow'), task(1, 'slow', deps=[0]), task(2, 'independent')]
    attach(
        jobs,
        plan(queue_depth=1, rules=[dict(ops=['n2'], submit_cycles=2000, runtime_cycles=3000)]),
        order=[0, 2, 1],
    )
    (first, waiting, next_stream), _, _ = check(jobs)
    assert next_stream['host_order'] == 1
    assert next_stream['start_s'] == pytest.approx(6e-6)
    assert next_stream['device_backpressure_s'] == 0
    assert waiting['runtime_end_s'] < first['end_s'] == waiting['start_s']


def test_bucket_fence_defaults_to_last_completion_and_waits_only_once():
    jobs = [
        task(0, 'a', node=5),
        task(1, 'a', node=5, bucket=1, deps=[0]),
        task(2, 'b', node=7),
        task(3, 'b', node=7, bucket=1, deps=[2]),
    ]
    attach(jobs, plan(hooks=[dict(producer=5, consumer=7)]))
    (_, last, new, tail), _, _ = check(jobs)
    assert last['end_s'] == new['host_start_s']
    assert tail['host_fence_s'] == 0
    assert new['host_dependencies'] == [(1, 'end')]
    attach(jobs, plan(hooks=[dict(producer=5, producer_bucket=0, consumer=7, consumer_bucket=1)]))
    (first, _, new, tail), _, _ = check(jobs)
    assert first['end_s'] == tail['host_start_s']
    assert new['host_fence_s'] == 0


def test_fused_transfers_are_not_charged_an_independent_host_submit():
    jobs = [task(0, 'core'), task(1, 'ep', kind='ep', deps=[0]), task(2, 'core', deps=[1])]
    attach(jobs, plan(skip_ops=['n2']))
    events, _, _ = check(jobs)
    assert ['host_order' in e for e in events] == [True, False, False]
    assert events[-1]['end_s'] == pytest.approx(33e-6)


@pytest.mark.parametrize('prepare,early,late', [(0, 0, 5), (2, 2, 3), ('setup', 3, 2), ('all', 5, 0)])
def test_prepared_work_replaces_post_arrival_commands_once(prepare, early, late):
    jobs = [task(0, 'dev', service=20), hccl(1, 'hccl', deps=[0])]
    attach(jobs, plan(), ctl=control(prepare))
    (pred, ar), path, spans = check(jobs)
    assert ar.get('prepare_commands', 0) == early
    assert ar['commands'] == 5
    assert ar.get('prepare_s', 0) == pytest.approx(early * 1e-6)
    assert ar.get('control_s', 0) == pytest.approx(late * 1e-6)
    assert ar['active_s'] == pytest.approx(pred['end_s'] + (late + 1) * 1e-6)
    assert ar['end_s'] - ar['start_s'] == pytest.approx((11 + late) * 1e-6)
    assert ar['host_exposed_s'] == 0
    assert all((1, 0) not in rates for _, end, rates in spans if end <= ar['active_s'])
    assert not any(p['op'] == 'aicpu_prepare' for p in path)


def test_local_preparation_processors_queue_without_occupying_device_and_reaudit():
    jobs = [hccl(0, 'a'), hccl(1, 'b')]
    attach(jobs, plan(), ctl=control('all'))
    (a, b), path, spans = check(jobs)
    assert a['prepare_start_s'] == a['runtime_end_s']
    assert b['prepare_after'] == 0 and b['prepare_start_s'] == a['prepare_end_s']
    assert b['prepare_queue_s'] == pytest.approx(3e-6)
    assert b['host_ready_s'] == pytest.approx(13e-6)
    assert all(not rates for _, end, rates in spans if end <= a['active_s'])
    assert [p['op'] for p in path].count('aicpu_prepare') == 2
    corrupted = [a, dict(b, prepare_end_s=b['prepare_end_s'] + 1e-5)]
    with pytest.raises(ArithmeticError, match='MGraph'):
        audit_schedule(corrupted, 0)
    jobs = [hccl(0, 'a'), hccl(1, 'b')]
    attach(jobs, plan(prepare_engines=2), ctl=control('all'))
    (_, b), _, _ = check(jobs)
    assert b['prepare_queue_s'] == 0


def test_expanded_ids_do_not_mix_host_queues_or_charge_preparation_as_rank_wait():
    jobs = []
    for rank in [0, 1]:
        local = [
            task(rank * 2, f'{rank}/dev', service=10 + rank * 7, rank=rank, node=0),
            dict(hccl(rank * 2 + 1, f'{rank}/ar', rank=rank, node=1, deps=[rank * 2]), cohort='pair'),
        ]
        attach(local, plan(runtime_depth=1, queue_depth=1), ctl=control(3))
        jobs.extend(local)
    (a, early, b, late), path, _ = check(jobs)
    assert early['host_after'] == 0 and late['host_after'] == 2
    assert early['host_ready_s'] == late['host_ready_s'] == pytest.approx(8e-6)
    assert early['start_s'] == a['end_s']
    assert early['body_start_s'] == late['start_s'] == b['end_s']
    assert early['rendezvous_wait_s'] == pytest.approx(7e-6)
    assert early['control_start_s'] == late['start_s']
    assert early['active_s'] == pytest.approx(late['start_s'] + 3e-6)
    assert path[0]['rank'] == 1


def test_control_payload_size_is_not_the_volume_on_a_specific_tree_rank():
    job = dict(hccl(0, 'ar'), control_payload_bytes=1024)
    control_jobs(control(2, min_bytes=1024), [job], 4)
    assert job['prepare_commands'] == 2
    with pytest.raises(ValueError, match='Preparing'):
        replay([job], {'resource': 1e7})


@pytest.mark.parametrize('level', [0, 1, 4])
def test_reject_host_cycles_and_unknown_nodes_at_compile(level):
    for kw in [
        dict(hooks=[dict(producer=1, consumer=0)]),
        dict(hooks=[dict(producer=2, consumer=0)]),
        dict(hooks=[dict(producer=0, consumer=1, producer_bucket=2)]),
        dict(order=[0]),
        dict(skip_ops=['absent']),
    ]:
        with pytest.raises(ValueError):
            attach([task(0, 'a'), task(1, 'b')], plan(**kw), level=level)
    with pytest.raises(ValueError, match='Cyclic host'):
        attach([task(0, 'a', deps=[1]), task(1, 'a')], plan(queue_depth=1), level=level)
    # Two slots allow the second operation to make the first one runnable.
    jobs = [task(0, 'a', deps=[1]), task(1, 'a')]
    attach(jobs, plan(queue_depth=2), level=level)
    if level:
        check(jobs)
    else:
        assert not any('host_order' in j for j in jobs)


@pytest.mark.parametrize(
    'kw',
    [
        dict(runtime_depth=0),
        dict(queue_depth=True),
        dict(prepare_engines=0),
        dict(clock_hz=float('inf')),
        dict(submit_cycles=1.5),
        dict(submit_us=5),
        dict(hooks=[dict(producer=1, consumer=0, offset_us=5)]),
        dict(rules=[dict(ops=['a'], submit_cycles=5)], skip_ops=['a']),
        dict(order=[1, 1]),
        dict(rules=[dict(ops=['a'])]),
    ],
)
def test_host_rejects_bad_limits_overrides_and_timing_injection(kw):
    with pytest.raises(ValueError):
        plan(**kw)


def test_unused_preparation_or_excess_commands_are_errors():
    with pytest.raises(ValueError, match='More preparation'):
        control_jobs(control(6), [hccl(0, 'a')], 4)
    with pytest.raises(ValueError, match='No setup'):
        control('setup', per_call=0, per_peer_batch=0)
    with pytest.raises(ValueError, match='skipped'):
        attach([hccl(0, 'a'), task(1, 'a')], plan(skip_ops=['n0']), ctl=control(1))


def test_zero_clock_cost_is_valid_and_no_extra_control_work_at_l0():
    for level in (0, 4):
        jobs = [task(0, 'a'), hccl(1, 'ar', deps=[0])]
        attach(jobs, plan(submit_cycles=0, runtime_cycles=0), ctl=control('setup'), level=level)
        if not level:
            assert all('control_s' not in j and 'prepare_s' not in j for j in jobs)
        else:
            (x, y), _, _ = check(jobs)
            assert x['start_s'] == 0 and x['host_end_s'] == 0
            assert y['start_s'] == x['end_s']


def test_example_has_valid_host_and_control_models():
    config = read_data(Path(__file__).resolve().parents[1] / 'examples/training_dag_host.yaml')
    assert HostPlan.model_validate(config['host']).hooks[0].at == 'end'
    assert ControlPlan.model_validate(config['control']).rules[0].prepare_commands == 'setup'


def test_example_cli_validates_per_rank_clocks_and_descriptor_budget(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / 'skills/supernode-modeling/scripts/run_training_dag.py'
    examples = root / 'examples'
    result = tmp_path / 'result'
    subprocess.run(
        [
            sys.executable,
            '-B',
            '-X',
            'utf8',
            script,
            examples / 'training_dag_precision.yaml',
            '--graph',
            examples / 'training_dag_synthetic.yaml',
            '--ports',
            examples / 'training_dag_ports.yaml',
            '--schedule',
            examples / 'training_dag_host.yaml',
            '-o',
            result,
        ],
        cwd=tmp_path,
        check=True,
    )
    cases = json.loads((result / 'summary.json').read_bytes())['cases']
    assert len(cases) == 5
    assert cases[0]['level'] == 'L0' and 'host' not in cases[0]
    for case in cases[1:]:
        level = result / case['level']
        with (level / 'rank_events.csv').open(encoding='utf-8-sig') as f:
            events = list(csv.DictReader(f))
        stat = case['host']
        assert len(events) == case['events'] * 2
        assert stat['submissions'] == 29 and stat['prepared_calls'] == 11
        assert stat['prepare_commands'] == 14
        assert stat['prepare_sum_s'] + case['control_sum_s'] == pytest.approx(case['commands'] * 512e-9)
        assert stat['host_only_idle_s'] <= case['idle_s'] + 1e-12
        assert stat['runtime_slots_peak'] <= 4 and max(stat['device_slots_peak'].values()) <= 2
        assert case['mgraph_max_error_s'] < 1e-12
        with (level / 'mgraph_path.csv').open(encoding='utf-8-sig') as f:
            path = list(csv.DictReader(f))
        assert any(row['op'] == 'host_submit' for row in path)
        assert fsum(float(row['service_s']) for row in path) == pytest.approx(case['global_step_s'])


def test_prepare_budget_is_independent_of_residual_controller_rate():
    jobs = [hccl(0, 'ar')]
    hardware = dict(prepare_clock_hz=2e9, prepare_cycles_per_command=500)
    attach(jobs, plan(**hardware), ctl=control('setup'))
    (ar,), path, _ = check(jobs)
    assert ar['commands'] == 5 and ar['prepare_commands'] == 3
    assert ar['prepare_s'] == pytest.approx(0.75e-6)
    assert ar['control_s'] == pytest.approx(2e-6)
    assert ar['active_s'] == pytest.approx((3 + 0.75 + 2 + 1) * 1e-6)
    assert [x['op'] for x in path if x['kind'] == 'wait'] == [
        'host_submit',
        'runtime_enqueue',
        'aicpu_prepare',
        'control',
    ]
    with pytest.raises(ValueError, match='both preparation'):
        plan(prepare_clock_hz=1e9)
    with pytest.raises(ValueError, match='nonzero'):
        attach([task(0, 'calc')], plan(**hardware))


def test_blocked_union_excludes_work_on_other_device_streams():
    jobs = [task(0, 'long', service=30), task(1, 'short'), task(2, 'short')]
    attach(jobs, plan(runtime_depth=1, queue_depth=1))
    events, _, _ = check(jobs)
    stats = host_summary(events)
    assert stats['runtime_slots_peak'] == 1
    assert stats['device_slots_peak'] == dict(long=1, short=1)
    assert stats['host_exposed_sum_s'] == pytest.approx(8e-6)
    assert stats['host_blocked_union_s'] == pytest.approx(5e-6)
    assert stats['host_only_idle_s'] == pytest.approx(3e-6)


def test_device_notification_in_flight_hides_submission_to_the_same_consumer():
    jobs = [task(0, 'a'), dict(task(1, 'b'), signals=[(0, 'start', 7e-6)])]
    attach(jobs, plan())
    (producer, consumer), _, _ = check(jobs)
    assert consumer['device_ready_s'] == pytest.approx(producer['start_s'] + 7e-6)
    assert consumer['host_ready_s'] < consumer['device_ready_s']
    assert consumer['host_exposed_s'] == 0


def test_equal_time_credit_for_skipped_producer_and_multiple_fences():
    jobs = [task(0, 'a', kind='ep'), task(1, 'b'), task(2, 'c')]
    hooks = [dict(producer=0, consumer=2), dict(producer=1, consumer=2, at='start')]
    attach(jobs, plan(hooks=hooks))
    (pr, _, last), _, _ = check(jobs)
    assert last['host_start_s'] == pr['end_s'] == pytest.approx(10e-6)
    assert last['host_fence_s'] == pytest.approx(9e-6)


def test_prepared_physical_tree_receiver_holds_only_its_post_arrival_phase():
    # No send leg on the receiver. It still prepares the tree and waits for
    # the actual sender, without a second charge for that phase at audit.
    jobs = []
    for rank in [0, 1]:
        e = dict(
            hccl(rank, f'{rank}/s', rank=rank, node=0),
            cohort='join',
            phase_group='tree',
            phase_delays_s=(),
            control_payload_bytes=8,
        )
        if rank:
            e['legs'] = []
        attach([e], plan(submit_cycles=1000 + rank * 3000), ctl=control('setup', min_bytes=8))
        jobs.append(e)
    (sender, receiver), path, spans = check(jobs)
    assert sender['rendezvous_wait_s'] == pytest.approx(3e-6)
    assert receiver['rendezvous_wait_s'] == 0
    assert receiver['phase_wait_s'] == pytest.approx(10e-6)
    assert sender['phase_wait_s'] == 0
    assert receiver['control_s'] == pytest.approx(2e-6)
    assert receiver['end_s'] == sender['end_s'] == pytest.approx(22e-6)
    assert fsum(p['service_s'] for p in path) == pytest.approx(22e-6)
    assert all((1, 0) not in rates for _, _, rates in spans)
