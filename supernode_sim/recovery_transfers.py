"""Build local Host checkpoint copies using the training topology's resources."""
from __future__ import annotations

from dataclasses import replace

from .config import Config
from .core import Graph, Resource
from .topology import Topology


# The snapshot is taken at an optimizer boundary. Gradients and workspaces
# need not survive it. Keep the on-device layout, including flat-shard padding.
_SNAPSHOT_STATES = {
    'weight', 'weights', 'quantization_metadata', 'extra_weight_copy',
    'master_weight', 'master_weights', 'optimizer_states',
    'optimizer_momentum', 'optimizer_variance', 'muon_momentum',
}


def _resident_shards(graph: Graph, count: int) -> tuple[float, ...]:
    sizes = {f'npu{i}.hbm': 0.0 for i in range(count)}
    for allocation in graph.initial_allocations:
        if allocation.pool not in sizes:
            continue
        state = allocation.metadata.get('state', allocation.category)
        if state == 'fsdp_flat_padding':
            state = allocation.metadata.get('padding_for')
        if state in _SNAPSHOT_STATES:
            sizes[allocation.pool] += allocation.size_bytes
    if not any(sizes.values()):
        raise ValueError('No persistent training state in NPU HBM. Provide an explicit host_checkpoint.')
    return tuple(sizes.values())


class RecoveryTransfers:
    """One physical shard per NPU, addressed by physical card index."""

    def __init__(self, config: Config, graph: Graph):
        self._host = config.workload.training.pretrain.reliability.host_checkpoint
        count = config.hardware.npu_count
        self.shard_bytes = ((float(self._host.shard_bytes),) * count if self._host
                            else _resident_shards(graph, count))
        self._topology = Topology(config.hardware.model_dump(), config.execution.precision.model_dump())

    def graph_for(self, ranks: tuple[int, ...], *, write: bool) -> Graph:
        """Issue concurrent copies. Host rates cap the same bytes as the routed transfer."""
        phase, direction = ('checkpoint', 'D2H') if write else ('restore', 'H2D')
        if len(set(ranks)) != len(ranks) or any(type(r) is not int or not 0 <= r < len(self.shard_bytes)
                                               for r in ranks):
            raise ValueError('Checkpoint transfers require distinct physical NPU indices in range')
        graph = Graph()
        for rank in ranks:
            npu, host = f'npu{rank}', self._topology.host_for(rank)
            src, dst = (npu, host) if write else (host, npu)
            size = self.shard_bytes[rank]
            event = self._topology.transfer(f'{phase}.{npu}', src, dst, size,
                                            metadata={'phase': phase, 'rank': rank, 'operation': direction})
            # rail_clos materializes local endpoints and link resources in transfer().
            # Copy only touched resources so callers can change a graph's schedules independently.
            for key in event.work:
                if key not in graph.resources:
                    graph.resources[key] = replace(self._topology.resources[key])
            if self._host:
                per_rank = self._host.d2h_Bps if write else self._host.h2d_Bps
                aggregate = self._host.aggregate_d2h_Bps if write else self._host.aggregate_h2d_Bps
                for scope, bandwidth in ((npu, per_rank), ('aggregate', aggregate)):
                    if bandwidth is not None:
                        key = f'checkpoint.{direction.lower()}.{scope}'
                        graph.resources[key] = Resource(key, bandwidth, 'byte/s')
                        event.work[key] = size
                        event.metadata['resource_domains'][key] = 'node'
            graph.events.append(event)
        return graph
