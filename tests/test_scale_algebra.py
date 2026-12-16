"""The compact weak-scaling geometry must match explicit groups and tensors."""
from itertools import product
from math import gcd, lcm

import pytest

from supernode_sim.case_studies.weak_scaling import inputs
from supernode_sim.case_studies.weak_scaling.performance import local_peer_fraction
from supernode_sim.components import parameter_inventory


def test_peer_fraction_matches_explicit_groups_including_incomplete_su():
    for size, stride, su in product(range(2, 8), range(1, 7), range(2, 23)):
        span = size * stride
        period = lcm(span, su)
        for cards in (span, period, 2 * period + 3 * span):
            same = 0
            for start in range(0, cards, span):
                for lane in range(stride):
                    group = range(start + lane, start + span, stride)
                    same += sum(x != y and x // su == y // su for x in group for y in group)
            assert local_peer_fraction(size, stride, su, cards) == same / (cards * (size - 1))


def test_peer_fraction_large_coprime_period_matches_independent_pair_distance():
    # For coprime span and SU, positions modulo those two lengths are independent.
    # Sum over positive lane distances j, with (size-j) pairs at distance j.
    size, stride, su = 1_000_000_007, 13, 1_000_000_033
    assert gcd(size * stride, su) == 1
    m = min(size - 1, (su - 1) // stride)
    t1 = m * (m + 1) // 2
    t2 = m * (m + 1) * (2 * m + 1) // 6
    numerator = 2 * (size * su * m - (size * stride + su) * t1 + stride * t2)
    expected = numerator / (su * size * (size - 1))
    assert local_peer_fraction(size, stride, su, size * stride * su) == expected


@pytest.mark.parametrize('layers,kv', product((1, 2, 3, 4, 61, 64), (None, 1, 4)))
def test_layer_multiplicities_match_expanded_tensor_ledger(layers, kv):
    model = inputs.Model(layers=layers, hidden=512, head_dim=64, kv_heads=kv,
                         experts=13, shared=2, top_k=3, intermediate=192, vocab=8192,
                         reported_total=1e12, reported_active=2e11)
    tensors = parameter_inventory({
        'layers': layers, 'hidden_dim': 512, 'num_heads': 8, 'head_dim': 64, 'kv_heads': kv or 8,
        'architecture': {'attention_by_layer': ['GQA' if kv else 'MHA'] * layers,
                         'ffn_by_layer': ['MoE'] * layers, 'vocab_size': 8192,
                         'moe': {'num_experts': 13, 'num_shared_experts': 2, 'top_k': 3,
                                 'intermediate_dim': 192}}})
    inventory = model.inventory()
    assert inventory['total_params'] == sum(t.accounted_elements for t in tensors)
    assert inventory['routed_params'] == sum(t.accounted_elements for t in tensors if t.ep_shard)
    assert inventory['active_params'] == pytest.approx(sum(t.active_elements for t in tensors))
    dense = [0] * layers
    for t in tensors:
        if not t.ep_shard:
            dense[t.layer] += t.accounted_elements
    assert inventory['max_dense_layer_params'] == max(dense)


def test_large_model_builds_only_boundary_and_interior_templates(monkeypatch):
    templates = []

    def record(shape):
        templates.append(shape['layers'])
        return parameter_inventory(shape)

    monkeypatch.setattr(inputs, 'parameter_inventory', record)
    model = inputs.Model(layers=1_000_000, hidden=128, head_dim=64, experts=2048, shared=1,
                         top_k=8, intermediate=128, vocab=16000, reported_total=1e14, reported_active=1e12)
    assert model.inventory()['routed_params'] == 1_000_000 * 3 * 128 * 128 * 2048
    assert templates == [3]
