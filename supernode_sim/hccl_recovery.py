"""Ascend 950 communicator recovery on the control clock, without executing HCOMM."""
from __future__ import annotations

from math import ceil, fsum, ulp

from .config import Hccl950Setup, Hccl950Snapshot
from .control_groups import CommunicationGroups


def snapshot_fallback(snapshot: Hccl950Snapshot, swapped: int) -> str | None:
    """The scheduler cannot infer a valid HCOMM changedInfo from spare availability."""
    if swapped > 1:
        return 'multiple_spare_swaps'
    if swapped and not snapshot.verified_spare_mapping:
        return 'unverified_spare_mapping'
    return None


def hccl_cost(spec: Hccl950Setup, groups: CommunicationGroups, slots, scale, *,
              bucket_size=None, fallback=None):
    """Return unscaled service and a wall-clock plan. Rank-local work runs in parallel."""
    stages = []

    def stage(name, duration):
        stages.append((name, duration))

    snapshot = spec.snapshot
    if bucket_size is not None:
        # Only the interrupted DP ring needs a fresh child of a live parent.
        # Two opposing sends between two ranks share a single adjacency.
        path = 'subcomm'
        scope = dict(world_size=0, recovering_ranks=bucket_size, subcomm_count=1, max_subcomms=1,
                     transport_pairs=1 if bucket_size == 2 else bucket_size, max_peers=min(2, bucket_size - 1))
    else:
        scope = groups.hccl_scope(slots)
        if fallback:
            snapshot = None
        if snapshot:
            path = 'rank_table_snapshot'
            stage('snapshot_parse', snapshot.parse_s)
            stage('rank_table_update', snapshot.rank_table_update_s)
        else:
            path = 'rank_table_init'
            stage('rank_table_load', spec.rank_table_load_s)
        stage('world_init', spec.world_init_s + scope['world_size'] * spec.world_per_rank_s)

    # HCOMM iterates subcommunicators on one device. Collapse per-domain
    # transport submissions into a separate service term across those domains.
    if scope['max_subcomms']:
        stage('subcomm_init', scope['max_subcomms'] * spec.subcomm_init_s)
    batches = ceil(scope['max_peers'] / spec.parallel_peers)
    if spec.aggregate_parallel_pairs:
        batches = max(batches, ceil(scope['transport_pairs'] / spec.aggregate_parallel_pairs))
    stage('transport', batches * spec.transport_batch_s)
    if path == 'rank_table_snapshot':
        stage('ccu_restore', snapshot.ccu_restore_s)
    stage('wait_ready', spec.wait_ready_s)
    plan = dict(path=path, **scope, transport_batches=batches,
                stages=[dict(name=k, duration_s=t * scale) for k, t in stages])
    if fallback:
        plan['fallback_reason'] = fallback
    return sum(t for _, t in stages), plan


def observe_hccl_stages(incident, cutoff):
    """Anchor to the same completion that gates state transfers, including partial observations."""
    plan = incident.get('control_detail', {}).get('hccl')
    if not plan or 'communication_ready_due_s' not in incident:
        return
    linked = incident['communication_ready_due_s']
    remaining = []
    for stage in reversed(plan['stages']):
        end = linked - fsum(remaining)
        # Subtracting the remaining service can put an intermediate boundary
        # just beyond the horizon. Keep the final endpoint identical to the gate.
        if end < linked and 0 < end - cutoff <= 4 * ulp(linked):
            end = cutoff
        stage['completed_at_s'] = end if end <= cutoff else None
        remaining.append(stage['duration_s'])
