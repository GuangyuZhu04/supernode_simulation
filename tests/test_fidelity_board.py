"""Physical board resource checks independent of measured wall clocks."""

from math import fsum
from pathlib import Path

import pytest

from supernode_sim.config import read_data
from supernode_sim.fidelity_board import BoardPlan, apply_board, board_study, finish_board
from supernode_sim.fidelity_contention import replay
from supernode_sim.fidelity_dag import Compiler, Graph, Mechanisms
from supernode_sim.fidelity_dag_export import _event_row
from supernode_sim.fidelity_dag_schedule import DagSchedule, expand_ranks
from supernode_sim.fidelity_ports import PortModel
from supernode_sim.training_fidelity import load_fidelity_study


EX = Path(__file__).resolve().parents[1] / 'examples'


def work(unit='vector', operations=0, read=0, write=0):
    return dict(kind='work', unit=unit, operations=operations, read_bytes=read, write_bytes=write)


def tiny(*kernels, level=4):
    # Unrelated streams, no data edges or statistical timing inputs.
    study = load_fidelity_study(EX / 'training_dag_precision.yaml')
    recipes, nodes = {}, []
    for i, kernel in enumerate(kernels):
        name = f'op{i}'
        recipes[name] = dict(parts=[dict(name=f'part{i}', kernel=kernel)])
        nodes.append(dict(id=i, recipe=name, stream=str(i), op=name, phase='F'))
    graph = Graph(source={}, cards=8, positions=1, groups={}, rank=0, recipes=recipes, nodes=nodes)
    return Compiler(study, graph, level, Mechanisms.detailed())


def run(c, **options):
    jobs = c.compile()
    summary = apply_board(c, BoardPlan(**options), jobs, c.capacities)
    events = replay(jobs, c.capacities)
    elapsed = max(e['end_s'] for e in events)
    finish_board(summary, elapsed)
    return summary, events


def demand(summary, name):
    return summary['resources']['board:' + name]['demand']


def test_orthogonal_vector_and_cube_overlap_but_two_cube_jobs_share():
    # Both programs need exactly 1 us of a full chip, using the example's
    # 216 TFLOP/s BF16 and 13 TOP/s vector assumptions. No HBM traffic.
    matrix = work('bf16', 216_000_000)
    vector = work(operations=13_000_000)
    legacy = tiny(matrix, vector)
    assert legacy.run()[0]['step_s'] == pytest.approx(2e-6)
    board, events = run(tiny(matrix, vector))
    assert board['elapsed_s'] == pytest.approx(1e-6)
    assert demand(board, 'd0.AIC') == demand(board, 'd0.AIV') == pytest.approx(0.5e-6)
    assert board['peak_utilization'] == pytest.approx(1)
    assert all('Compute' not in e['legs'][0]['work'] for e in events)
    same, _ = run(tiny(matrix, matrix))
    assert same['elapsed_s'] == pytest.approx(2e-6)
    assert same['bound_s'] == pytest.approx(2e-6)
    assert demand(same, 'd1.AIV') == 0


def test_compute_cannot_use_cores_on_an_unselected_die():
    matrix = work('bf16', 216_000_000)
    left = dict(engine_dies=[0])
    both, _ = run(tiny(matrix, matrix), compute=left)
    striped, _ = run(tiny(matrix, matrix), compute=left, operations={'op1': dict(engine_dies=[1])})
    assert both['elapsed_s'] == pytest.approx(4e-6)
    assert striped['elapsed_s'] == pytest.approx(2e-6)
    assert demand(both, 'd1.AIC') == 0


def test_analyzer_chip_limit_is_enforced_after_resolving_output_scope():
    c = tiny(work(read=1_310_720))
    study = c.study
    original = study.ascend.out_Bps
    assert board_study(study, BoardPlan()) is study
    plan = BoardPlan(ascend_out_scope='die')
    resolved = board_study(study, plan)
    assert study.ascend.out_Bps == original
    assert resolved.ascend.out_Bps == original * 2
    d = Compiler(resolved, c.graph, 4, Mechanisms.detailed())
    assert c.est.bandwidth == 1.31072e12
    assert d.est.bandwidth == 2.62144e12
    assert run(d, ascend_out_scope='die')[0]['elapsed_s'] == pytest.approx(0.5e-6)
    slower = study.model_copy(update={'hardware': study.hardware.model_copy(update={'hbm_Bps': 2.0e12})})
    capped = Compiler(board_study(slower, plan), c.graph, 4, Mechanisms.detailed())
    assert capped.est.bandwidth == pytest.approx(1.6e12)
    with pytest.raises(ValueError, match='Ascend profile'):
        board_study(study.model_copy(update={'ascend': None}), plan)


@pytest.mark.parametrize('field', ['hbm_Bps', 'hbm_read_Bps', 'l2_Bps', 'noc_Bps', 'mte2_Bps'])
def test_chip_vs_die_rate_scope_and_single_die_affinity(field):
    copy = work(read=1000)
    chip, ev = run(tiny(copy), **{field: 1e9})
    die, _ = run(tiny(copy), **{field: 1e9}, rate_scope='die')
    pinned, _ = run(tiny(copy), **{field: 1e9}, rate_scope='die', compute=dict(engine_dies=[1]))
    assert chip['elapsed_s'] == pytest.approx(1e-6)
    assert die['elapsed_s'] == pytest.approx(0.5e-6)
    assert pinned['elapsed_s'] == pytest.approx(1e-6)
    assert _event_row(ev[0])['hbm_bytes'] == 1000
    assert demand(chip, 'd0.HBM.R') == 500 and demand(chip, 'd1.HBM.W') == 0
    assert demand(pinned, 'd1.HBM.R') == 1000 and demand(pinned, 'd0.HBM.R') == 0


def test_separate_read_write_limits_still_share_the_total_hbm_cut():
    c = tiny(work(read=1000), work(write=1000))
    opts = dict(hbm_read_Bps=1e9, hbm_write_Bps=1e9)
    independent, _ = run(c, hbm_Bps=2e9, **opts)
    shared, _ = run(c, hbm_Bps=1e9, **opts)
    assert independent['elapsed_s'] == pytest.approx(1e-6)
    assert shared['elapsed_s'] == pytest.approx(2e-6)
    assert demand(shared, 'd0.HBM') == demand(shared, 'd1.HBM') == 1000
    assert c.ledger['HBM'] == 2000


def test_d2d_remote_read_and_write_charge_actual_bytes_once():
    kernel = work(read=2000, write=1000)
    remote = dict(engine_dies=[0], read_dies=[1], write_dies=[0])
    board, _ = run(tiny(kernel), inter_die_Bps=1e9, compute=remote)
    assert board['elapsed_s'] == pytest.approx(2e-6)
    assert demand(board, 'D2D') == demand(board, 'd1.HBM.R') == 2000
    assert demand(board, 'd0.HBM.W') == 1000
    assert demand(board, 'd0.NoC') == 3000 and demand(board, 'd1.NoC') == 2000
    local, _ = run(tiny(kernel), inter_die_Bps=1e9)
    interleaved, _ = run(tiny(kernel), inter_die_Bps=1e9, compute=dict(mapping='interleaved'))
    assert demand(local, 'D2D') == 0
    assert demand(interleaved, 'D2D') == 1500
    assert interleaved['elapsed_s'] == pytest.approx(1.5e-6)


def test_sdma_is_not_a_second_mte_and_can_bypass_l2():
    copy = work(read=1000, write=1000)
    route = dict(path='sdma')
    shared, _ = run(tiny(copy, copy), compute=route, sdma_Bps=1e9)
    separate, _ = run(tiny(copy, copy), parts={'part1': route}, sdma_Bps=1e9, mte2_Bps=0.5e9)
    assert shared['elapsed_s'] == pytest.approx(4e-6)
    assert separate['elapsed_s'] == pytest.approx(2e-6)
    assert demand(shared, 'd0.L2') == demand(shared, 'd0.MTE2') == demand(shared, 'd0.MTE3') == 0
    assert demand(separate, 'd0.L2') == 1000
    assert demand(separate, 'd0.MTE2') == demand(separate, 'd0.MTE3') == 500
    cached, _ = run(tiny(copy), compute=route, dma_uses_l2=True)
    assert demand(cached, 'd1.L2') == demand(cached, 'd1.SDMA') == 1000


def test_mixed_compute_and_transfer_share_memory_only_where_they_meet():
    c = tiny(work(read=2000))
    raw = c.graph.model_dump()
    raw['groups'] = {'pair': [0, 1]}
    raw['recipes']['msg'] = dict(kind='p2p', group='pair', buckets=[1000])
    raw['nodes'].append(dict(id=1, op='send', stream='net', recipe='msg', phase='F'))
    c = Compiler(c.study, Graph.model_validate(raw), 4, Mechanisms.detailed())
    # Both legs consume exactly 2 kB. Even with protocol startup, the
    # transfer is admitted before a 1 MB/s HBM stream finishes.
    left, right = dict(engine_dies=[0]), dict(engine_dies=[1])
    same, _ = run(c, compute=left, hccl=left, hbm_Bps=2e6)
    separate, _ = run(c, compute=left, hccl=right, hbm_Bps=2e6)
    assert same['elapsed_s'] == pytest.approx(0.004)
    assert 0.002 <= separate['elapsed_s'] < 0.00201
    assert demand(same, 'd0.HBM.R') == 3000 and demand(same, 'd0.HBM.W') == 1000
    assert demand(separate, 'd0.HBM.R') == 2000 and demand(separate, 'd1.HBM.R') == 1000
    assert demand(separate, 'd1.SDMA') == 2000
    assert demand(separate, 'd0.MTE2') == 2000


def test_unknown_auxiliary_directions_are_disclosed_and_one_die_has_no_bridge():
    c = tiny(dict(kind='scatter', elements=256, bytes_moved=513))
    c.study.compute.dies = 1
    c.study.compute.inter_die_Bps = None
    summary, _ = run(c)
    assert summary['ranks'][0]['estimated_direction_bytes'] == 513
    assert demand(summary, 'd0.HBM.R') == demand(summary, 'd0.HBM.W') == 256.5
    assert 'board:D2D' not in summary['resources']


def test_repeated_and_fractional_mixed_parts_charge_only_the_assigned_share():
    c = tiny(work(read=1000, write=1000))
    r = c.graph.recipes['op0']
    r.parts[0].repeat = 4
    r.parts[0].fraction = 0.25
    r.parts.append(r.parts[0].model_copy(update=dict(name='dma', repeat=2)))
    summary, events = run(c, parts={'dma': {'path': 'sdma'}}, mte2_Bps=1e9, sdma_Bps=1e9)
    assert len(events[0]['legs']) == 2
    assert summary['elapsed_s'] == pytest.approx(2e-6)
    assert demand(summary, 'd0.MTE2') == demand(summary, 'd0.SDMA') == 500
    assert _event_row(events[0])['hbm_bytes'] == 3000


def test_gemm_preserves_mte1_rereads_and_uses_fixpipe_for_fp32_dw():
    g = dict(
        kind='gemm',
        implementation='projection',
        phase='wgrad',
        m=128,
        n=128,
        k=512,
        dtype='bf16',
        output='fp32',
    )
    c = tiny(g)
    board, ev = run(c, fixpipe_Bps=1e9)
    assert demand(board, 'd0.FixPipe') == 128 * 128 * 2
    assert demand(board, 'd0.MTE3') == 0
    assert demand(board, 'd0.MTE1') >= demand(board, 'd0.MTE2')
    assert board['elapsed_s'] == pytest.approx(128 * 128 * 4 / 1e9)
    assert ev[0]['legs'][0]['duration_s'] < board['elapsed_s']


def test_physical_leg_reads_source_writes_destination_and_keeps_port_keys():
    c = tiny(work(read=2))
    c.ledger['HBM'] = 3000
    caps = {'HBM': c.est.bandwidth, 'peer1/HBM': c.est.bandwidth, 'port:edge': 1e12}
    jobs = []
    for src, dst, size in [(0, 1, 1000), (1, 0, 2000)]:
        work_map = {'HBM': size, 'peer1/HBM': size, 'port:edge': size + 64}
        leg = dict(src=src, dst=dst, size=size, lane='SU', duration_s=1e-9, work=work_map)
        jobs.append(
            dict(
                id=src,
                rank=src,
                stream=f's{src}',
                kind='hccl',
                op='send',
                legs=[leg],
                resource_prefix='peer1/' if src else '',
                deps=[],
                startup_s=0.0,
            )
        )
    model = BoardPlan(sdma_Bps=1e9)
    stats = apply_board(c, model, jobs, caps)
    assert [(x['hbm_read_bytes'], x['hbm_write_bytes']) for x in stats['ranks']] == [
        (1000, 2000),
        (2000, 1000),
    ]
    first = jobs[0]['legs'][0]['work']
    assert first['port:edge'] == 1064
    assert first['board:d0.HBM.R'] == first['peer1/board:d0.HBM.W'] == 500
    assert 'board:d0.HBM.W' not in first and 'peer1/board:d0.HBM.R' not in first
    assert max(e['end_s'] for e in replay(jobs, caps)) == pytest.approx(3e-6)


@pytest.mark.parametrize('level', range(5))
@pytest.mark.parametrize('detailed', [True, False])
def test_synthetic_multirank_preserves_work_and_resource_isolation(level, detailed):
    study = load_fidelity_study(EX / 'training_dag_precision.yaml')
    graph = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    cfg = read_data(EX / 'training_dag_board.yaml')
    if not detailed:
        # The coarse QKV recipe has no independently materialized pack.
        cfg['board'].pop('parts')
    plan = BoardPlan.model_validate(cfg.pop('board'))
    c = Compiler(
        study,
        graph,
        level,
        Mechanisms.detailed() if detailed else Mechanisms(buckets=True),
        schedule=DagSchedule.model_validate(cfg),
    )
    jobs = c.compile()
    before = c.ledger.copy()
    combined, cap, ranks = expand_ranks(c, jobs, c.capacities)
    audit = apply_board(c, plan, combined, cap)
    assert ranks == [0, 2] and len(audit['ranks']) == 2
    assert c.ledger == before
    assert max(c.bounds['Compute'], c.bounds['HBM']) == audit['bound_s']
    for job in combined:
        prefix = job.get('resource_prefix', '')
        assert all(
            k.startswith(prefix + 'board:') for leg in job['legs'] for k in leg['work'] if 'board:' in k
        )
    if level:
        events = replay(combined, cap)
        end = max(e['end_s'] for e in events)
        finish_board(audit, end)
        assert 0 < audit['peak_utilization'] <= 1 + 1e-8
        assert fsum(_event_row(e)['hbm_bytes'] for e in events[: len(jobs)]) == pytest.approx(before['HBM'])
        assert fsum(_event_row(e)['su_bytes'] for e in events[: len(jobs)]) == pytest.approx(before['SU'])
    else:
        assert 'elapsed_s' not in audit


@pytest.mark.parametrize(
    'opts',
    [
        dict(rate_scope='host'),
        dict(duration_s=1),
        dict(efficiency=0.5),
        dict(sdma_Bps=0),
        dict(noc_Bps=float('inf')),
        dict(compute=dict(engine_dies=[1, 1])),
        dict(operations={'oops': {}}),
        dict(parts={'missing': {}}),
        dict(compute=dict(read_dies=[2])),
        dict(compute=dict(path='sdma')),
    ],
)
def test_bad_scope_or_timing_override_rejected(opts):
    with pytest.raises(ValueError):
        run(tiny(work(operations=10)), **opts)


def test_reject_inconsistent_clocks_and_hbm_ledgers():
    c = tiny(work(read=3000))
    info, _ = run(c)
    with pytest.raises(ArithmeticError):
        finish_board(info, info['bound_s'] / 2)
    with pytest.raises(ValueError):
        finish_board(info, 0.0)
    jobs = c.compile()
    jobs[0]['legs'][0]['work']['HBM'] += 1
    with pytest.raises(ValueError, match='HBM'):
        apply_board(c, BoardPlan(), jobs, c.capacities)


def test_board_schedule_example_with_port_audit():
    study = load_fidelity_study(EX / 'training_dag_precision.yaml')
    graph = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    cfg = DagSchedule.model_validate(read_data(EX / 'training_dag_board.yaml'))
    ports = PortModel.model_validate(read_data(EX / 'training_dag_ports.yaml'))
    c = Compiler(study, graph, 4, Mechanisms.detailed(), ports=ports, schedule=cfg)
    result, _ = c.run()
    assert result['board']['ranks'][0]['remote_bytes'] > 0
    assert result['board']['elapsed_s'] == result['global_step_s']
    assert result['port_summary']['payload_bytes'] == pytest.approx(
        result['work']['SU'] + result['work']['SO']
    )


@pytest.mark.parametrize('level', [0, 4])
def test_full_physical_graph_charges_each_endpoints_actual_memory(level):
    s = load_fidelity_study(EX / 'training_dag_precision.yaml')
    graph = Graph.model_validate(read_data(EX / 'training_dag_synthetic.yaml'))
    raw = read_data(EX / 'training_dag_board.yaml')
    raw['ranks'].pop('mask')
    raw['ranks']['mode'] = 'full'
    raw['physical'] = dict(
        source={},
        host_Bps=160e9,
        rack_Bps=160e9,
        plane_Bps=160e9,
        placement=[dict(rank=i, host=str(i // 2), rack=str(i // 4), plane='p') for i in range(graph.cards)],
    )
    cfg = DagSchedule.model_validate(raw)
    pt = PortModel.model_validate(read_data(EX / 'training_dag_ports.yaml'))
    c = Compiler(s, graph, level, Mechanisms.detailed(), ports=pt, schedule=cfg)
    summary, _ = c.run()
    board, network = summary['board'], summary['physical']
    assert len(board['ranks']) == graph.cards
    for row in board['ranks']:
        ledger = network['rank_work'][str(row['rank'])]
        assert row['hbm_read_bytes'] + row['hbm_write_bytes'] == pytest.approx(ledger['total_hbm_bytes'])
    assert network['hbm_bytes'] == pytest.approx(2 * network['payload_bytes'])
    assert fsum(r['remote_bytes'] for r in board['ranks']) > 0


def test_dag_resolves_per_die_analyzer_scope_once_on_repeated_runs():
    c = tiny(work(read=1_310_720))
    cfg = DagSchedule(source={}, board={'ascend_out_scope': 'die'})
    d = Compiler(c.study, c.graph, 4, c.policy, schedule=cfg)
    original = d.study.ascend.out_Bps
    first, _ = d.run()
    second, _ = d.run()
    assert first == second
    assert first['step_s'] == pytest.approx(0.5e-6)
    assert first['board']['effective_hbm_Bps'] == 2.62144e12
    assert d.study.ascend.out_Bps == c.study.ascend.out_Bps == original
