"""Compile dimension products and collective recipes independently of a design point.

The only symbolic operations we need are products of named dimensions, division
by mesh degrees and ring phases. No expression parsing or code evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from .sharding_dp import Layout


@dataclass(frozen=True, slots=True)
class Product:
    dims: tuple[str, ...]
    axes: tuple[int, ...]

    def expression(self, axis_names):
        numerator = '*'.join(self.dims)
        denominator = '*'.join(axis_names[i] for i in self.axes)
        return f'({numerator})/({denominator})' if denominator else numerator


@dataclass(frozen=True, slots=True)
class Recipe:
    stored: tuple[Product, ...]
    needed: tuple[Product, ...]
    gather: tuple[tuple[int, ...], ...]
    partial: Product
    output: Product
    work: Product
    factor: int
    scatter: tuple[int, ...]
    reduce: tuple[int, ...]


def gather_axes(dims, layout, compute):
    """Contiguous nested splits can preserve only their common outer prefix."""
    gather = []
    for dim in dims:
        src = [i for i, d in enumerate(layout) if d == dim]
        dst = [i for i, d in enumerate(compute) if d == dim]
        for j, i in enumerate(src):
            if j >= len(dst) or dst[j] != i:
                gather.extend(src[j:])
                break
    return tuple(sorted(gather, reverse=True))


class CostTable:
    """Structural rows shared across compatible shapes, mesh sizes and chips."""

    def __init__(self):
        self.recipes = {}
        self.terms = {}
        self.hits = 0

    def _term(self, dims, layout):
        key = (dims, tuple(i for i, d in enumerate(layout) if d in dims))
        if key not in self.terms:
            self.terms[key] = Product(*key)
        return self.terms[key]

    def compile(self, axis_names, shapes, out_dims, layouts, op):
        key = (axis_names, shapes, out_dims, layouts, op)
        if key in self.recipes:
            self.hits += 1
            return self.recipes[key]
        output = layouts[-1]
        compute = list(output)
        scatter, reduce = [], []
        if op == 'einsum':
            left, right = layouts[:2]
            for i, out in enumerate(output):
                # Compute partial sums only on a common contraction split.
                # A nested output split can need a permutation, so gather/slice.
                if left[i] and left[i] == right[i] and left[i] not in out_dims:
                    if out and output.count(out) > 1:
                        continue
                    compute[i] = left[i]
                    (scatter if out else reduce).append(i)
        terms = tuple(dict.fromkeys(d for shape in shapes for d in shape))
        operands = list(zip(shapes, layouts[:-1], strict=True))
        row = Recipe(
            stored=tuple(self._term(d, layout) for d, layout in operands),
            needed=tuple(self._term(d, compute) for d in shapes),
            gather=tuple(gather_axes(d, layout, compute) for d, layout in operands),
            partial=self._term(out_dims, compute), output=self._term(out_dims, output),
            work=self._term(terms, compute), factor={'einsum': 2, 'add': 1, 'copy': 0}[op],
            scatter=tuple(scatter), reduce=tuple(reduce))
        self.recipes[key] = row
        return row


class Evaluator:
    """Bind a symbolic cost table once per design, with independent numeric caches."""

    def __init__(self, spec, book=None):
        self.spec = spec
        self.book = book if book is not None else CostTable()
        self.names = tuple(spec.mesh)
        self.axes = tuple(spec.mesh.values())
        self.values = {}
        self.merge_inputs = {}
        seen = set()
        for block in spec.blocks:
            # One gradient contribution can be forwarded directly. Each extra
            # consumer requires one local addition on the shared primal layout.
            self.merge_inputs[block.name] = {i for i, name in enumerate(block.inputs) if name in seen}
            seen.update(block.inputs)
        need = {n for b in spec.blocks if b.op == 'einsum' for n in b.inputs}
        self.recompute = {}
        for b in reversed(spec.blocks):
            if not b.retain and b.name in need:
                self.recompute[b.name] = 1.
                need.update(b.inputs)
        # A discarded layer output read by the next layer has no consumer
        # after the last layer. Price that extra chain per repeated layer.
        if spec.layers > 1 and spec.input.name in need:
            boundary = {spec.blocks[-1].name}
            for b in reversed(spec.blocks):
                if not b.retain and b.name in boundary:
                    self.recompute.setdefault(b.name, (spec.layers - 1) / spec.layers)
                    boundary.update(b.inputs)

    def derivatives(self, block, shapes, layouts, *, detailed):
        """Derive both contractions on exactly the selected primal layouts."""
        spec = self.spec
        options = spec.verification
        width = options.gradient_bytes
        for j in (0, 1):
            operands = (tuple(block.dims),)
            operands_layout = (layouts[-1],)
            widths = (width,)
            use_weight = bool(block.weight and not j)
            if block.op == 'einsum':
                operands += (shapes[1 - j],)
                operands_layout += (layouts[1 - j],)
                widths += (spec.weight_bytes if use_weight else spec.activation_bytes,)
            yield self.price(operands, shapes[j], operands_layout + (layouts[j],),
                             'einsum' if block.op == 'einsum' else 'copy', widths, width,
                             weight=use_weight, detailed=detailed)

    def elements(self, term):
        if term not in self.values:
            total = prod(self.spec.dimensions[d] for d in term.dims)
            degree = prod(self.axes[i].size for i in term.axes)
            if total % degree:
                raise ValueError('Non-integral local element count')
            self.values[term] = total // degree
        return self.values[term]

    def price(self, shapes: tuple[tuple[str, ...], ...], out_dims: tuple[str, ...],
              layouts: tuple[Layout, ...], op: str, widths: tuple[int, ...], out_width: int,
              *, weight: bool = False, detailed: bool = False):
        spec = self.spec
        recipe = self.book.compile(self.names, shapes, out_dims, layouts, op)
        flops = recipe.factor * self.elements(recipe.work)
        out_bytes = self.elements(recipe.output) * out_width
        partial = self.elements(recipe.partial) * out_width
        hbm = partial
        weight_elements = self.elements(recipe.stored[-1]) if weight else 0
        comm = [0.] * len(self.axes)
        prefetch = [0.] * len(self.axes)
        transfers = []

        def phase(i, size, kind, operand=None):
            axis = self.axes[i]
            rounds = (axis.size - 1) * (2 if kind == 'all_reduce' else 1)
            startup = rounds * axis.latency_s
            wire = rounds * (size / axis.size)
            duration = startup + wire / axis.bandwidth_Bps
            is_weight = operand == 1 and weight
            times = prefetch if is_weight else comm
            times[i] += duration
            if detailed:
                transfers.append(dict(kind=kind, axis=self.names[i], operand=operand,
                                      weight=is_weight, payload_bytes=size, wire_bytes=wire,
                                      rounds=rounds, startup_s=startup, time_s=duration))

        for operand, width in enumerate(widths):
            hbm += self.elements(recipe.needed[operand]) * width
            volume = self.elements(recipe.stored[operand]) * width
            for i in recipe.gather[operand]:
                volume *= self.axes[i].size
                phase(i, volume, 'all_gather', operand)
        volume = partial
        for i in recipe.scatter:
            phase(i, volume, 'reduce_scatter')
            volume //= self.axes[i].size
        for i in recipe.reduce:
            phase(i, out_bytes, 'all_reduce')

        compute_s, hbm_s = flops / spec.flops_s, hbm / spec.hbm_Bps
        body, gather = max(compute_s, hbm_s, *comm), max(prefetch)
        policy = spec.prefetch
        if policy is False:
            comm = [a + b for a, b in zip(comm, prefetch)]
            prefetch = [0.] * len(self.axes)
            block_s, gather_s = max(compute_s, hbm_s, *comm), 0.
        elif policy == 'local':
            block_s, gather_s = max(body, gather), 0.
        elif policy == 'serial':
            block_s, gather_s = body + gather, 0.
        else:
            block_s, gather_s = body, gather
        detail = None
        if detailed:
            detail = dict(compute_s=compute_s, hbm_s=hbm_s, flops=flops, hbm_bytes=hbm,
                          output_bytes=out_bytes, partial_bytes=partial,
                          input_bytes=[self.elements(t) * w for t, w in zip(recipe.stored, widths)],
                          local_input_bytes=[self.elements(t) * w for t, w in zip(recipe.needed, widths)],
                          weight_elements=weight_elements, body_s=body, weight_gather_s=gather,
                          communication_s=dict(zip(self.names, comm)), weight_prefetch_s=dict(zip(self.names, prefetch)),
                          reductions={t['axis']: t['kind'] for t in transfers if t['operand'] is None},
                          transfers=transfers,
                          formulas=dict(flops=f'{recipe.factor}*{recipe.work.expression(self.names)}',
                                        local_inputs=[t.expression(self.names) for t in recipe.needed],
                                        local_output=recipe.output.expression(self.names)))
        return block_s, gather_s, out_bytes, weight_elements, detail
