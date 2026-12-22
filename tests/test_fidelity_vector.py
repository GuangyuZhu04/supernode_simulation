"""V100 micro-op estimates use per-AIV UB and preserve the outer FP8 byte budget."""
import pytest

from supernode_sim.fidelity_compute import ComputeSpec
from supernode_sim.fidelity_vector import AscendVector, ascend_epilogue


def probe(elements=1024, level=4, compute=None, **vector):
    return ascend_epilogue(ComputeSpec(**(compute or {})), level=level, elements=elements,
                           vector=AscendVector(**vector))


def test_fp32_to_fp8_tail_and_parallel_aiv_service():
    result = probe(65, level=3)
    assert result['elements_per_group'] == 64 and result['instructions'] == 6
    assert [a['elements'] for a in result['aivs']] == [64, 1]
    assert result['ub_read_bytes'] == 260 and result['ub_write_bytes'] == 65
    assert result['ub_required_bytes_per_aiv'] == 320
    # The 256-byte FP32 panel takes two cycles on the busiest port, then
    # one cycle each for load, convert and store. The tail runs in parallel.
    assert result['l0c_to_ub_cycles'] == 2
    assert result['cycles'] == 5
    assert probe(65, level=3, l0c_read_bytes_per_cycle=64)['cycles'] == 8
    assert probe(64)['active_aivs'] == 1
    assert probe(128)['cycles'] < probe(128, aiv_per_core=1)['cycles']
    assert probe(128)['instructions'] == probe(128, aiv_per_core=1)['instructions']


def test_ub_is_per_aiv_and_counts_the_strided_layout():
    assert probe(128, ub_bytes=320)['ub_required_bytes_per_aiv'] == 320
    with pytest.raises(ValueError, match='UB needs 640'):
        probe(128, ub_bytes=320, aiv_per_core=1)
    with pytest.raises(ValueError, match='UB needs'):
        probe(128, ub_bytes=320, access='scatter', indexed_stride_bytes=256)
    with pytest.raises(ValueError, match='UB needs'):
        probe(128, ub_bytes=320, compute={'ub_stride_bytes': 512})


def test_simd_ordinary_load_uses_study_banks_not_shared_pattern_rules():
    packed = probe(64)
    strided = probe(64, compute={'ub_stride_bytes': 512})
    # Eight 32-byte transactions land in one bank. A second port halves rounds.
    assert packed['bank_conflict_cycles'] == 0
    assert strided['bank_conflict_cycles'] == 7
    assert strided['cycles'] == packed['cycles'] + 7
    assert probe(64, compute={'ub_stride_bytes': 512, 'ub_read_ports': 2})['bank_conflict_cycles'] == 3
    assert probe(64, compute={'vector_lanes': 4})['elements_per_group'] == 32


@pytest.mark.parametrize('path,width', [('simd', 64), ('simt', 32)])
def test_shared_patterns_count_distinct_blocks_per_instruction(path, width):
    # Multiple accesses to the same 8B block are coalesced, whereas a 256B
    # stride advances a whole bank-group period for each distinct block.
    packed = probe(width, path=path, access='gather_scatter', indexed_stride_bytes=4)
    assert packed['read_conflicts'] == packed['write_conflicts'] == 0
    gather = probe(width, path=path, access='gather', indexed_stride_bytes=256)
    scatter = probe(width, path=path, access='scatter', indexed_stride_bytes=256)
    assert gather['read_conflicts'] == scatter['write_conflicts'] == width - 1
    assert gather['write_conflicts'] == scatter['read_conflicts'] == 0
    assert gather['cycles'] == scatter['cycles'] == packed['cycles'] + width - 1


def test_ports_limit_real_service_without_charging_conflicts_twice():
    simd = probe(64, level=3, simd_read_bytes_per_cycle=16, simd_write_bytes_per_cycle=16)
    assert simd['cycles'] == 2 + 16 + 1 + 4
    # Slow read already takes more than eight rounds.
    slow = probe(64, level=3, simd_read_bytes_per_cycle=16, simd_write_bytes_per_cycle=16,
                 compute={'ub_stride_bytes': 512})
    assert slow['read_conflicts'] == 7 and slow['bank_conflict_cycles'] == 0
    assert slow['cycles'] == simd['cycles']
    assert probe(path='simt')['cycles'] > probe()['cycles']
    assert probe(path='simt', simt_write_bytes_per_cycle=4)['cycles'] > probe(path='simt')['cycles']


def test_scatter_uses_the_actual_group_offset():
    # Two interleaved groups start at 512 and 513. The busiest group of
    # address bits 7:3 has four distinct blocks on the first write, then five.
    result = probe(128, aiv_per_core=1, access='scatter', indexed_stride_bytes=17)
    assert result['write_conflicts'] == 3 + 4
    assert result['ub_required_bytes_per_aiv'] == 512 + 63 * 17 + 2


def test_l4_register_issue_latency_and_outstanding_limits_change_service():
    base = probe()
    registers = probe(compute={'register_bytes': 512})
    assert registers['effective_unroll'] == 2 and registers['cycles'] > base['cycles']
    limited = probe(compute={'max_outstanding': 1})
    assert limited['outstanding_wait_cycles'] > 0 and limited['cycles'] > base['cycles']
    for setting in ('issue_interval_cycles', 'vector_ii_cycles', 'vector_latency_cycles'):
        assert probe(compute={setting: 16})['cycles'] > base['cycles']
        assert probe(level=3, compute={setting: 16}) == probe(level=3)
    assert probe(64, level=4)['cycles'] == 2 + 1 + 4 + 1


def test_admission_and_sample_bounds():
    with pytest.raises(ValueError, match='2048'):
        probe(2048 * 32 + 1, path='simt')
    for options in ({'aiv_per_core': 3}, {'path': 'unknown'}, {'indexed_stride_bytes': 32},
                    {'access': 'gather', 'indexed_stride_bytes': 1}, {'level': 2}, {'elements': 0}):
        with pytest.raises(ValueError):
            probe(**options)
