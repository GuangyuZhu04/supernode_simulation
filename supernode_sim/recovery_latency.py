"""Per-incident recovery latency on the simulated wall clock, in seconds."""
from __future__ import annotations


PLANE_DURATIONS = ('control_plane_s', 'data_plane_s', 'recovery_overlap_s',
                   'data_plane_exposed_s', 'recovery_total_s')

# Name the *local* completion that unblocks this recovery. A healthy replica
# may already be committing steps and unrelated faults can still block the job.
_DATA_END = {
    'global_restart': 'state_loaded_at_s',
    'replica_offline': 'state_loaded_at_s',
    'step_retry': 'state_loaded_at_s',
    'process_restart': 'state_loaded_at_s',
    'global_maintenance': 'state_loaded_at_s',
    'trusted_rollback': 'state_loaded_at_s',
    'gradient_bucket_retry': 'bucket_commit_at_s',
    'replica_restart': 'rejoined_at_s',
    'expert_replay': 'rejoined_at_s',
    'link_reroute': 'retry_complete_at_s',
}


def record_plane_latency(incident: dict) -> None:
    """Use observed milestones only. Missing keys denote inapplicable recovery."""
    effect = incident['effect']
    if effect not in _DATA_END:
        return
    start = incident['at_s']
    linked = incident.get('route_ready_at_s' if effect == 'link_reroute' else 'communication_ready_at_s')
    end = incident.get(_DATA_END[effect])
    control = linked
    if 'isolation_ready_at_s' in incident:
        # Membership repair on the survivors and state catch-up on a
        # returning replica are independent branches after detection.
        isolated = incident['isolation_ready_at_s']
        control = max(linked, isolated) if linked is not None and isolated is not None else None

    data = overlap = exposed = ready = total = None
    if end is not None and linked is not None:
        # Post-link transfers and retries share resources. Count their span
        # once. An expert can also run on the donor *before* reconnect.
        early = 0.
        if effect == 'expert_replay':
            early = max(0., min(linked, incident['expert_done_at_s']) - incident['expert_started_at_s'])
        data = early + max(0., end - linked)
        if control is not None:
            ready = max(control, end)
            total = ready - start
            exposed = ready - control
            overlap = early + max(0., min(end, control) - linked)

    incident.update(control_ready_at_s=control, recovery_ready_at_s=ready,
                    control_plane_s=control - start if control is not None else None,
                    data_plane_s=data, recovery_overlap_s=overlap,
                    data_plane_exposed_s=exposed, recovery_total_s=total)
