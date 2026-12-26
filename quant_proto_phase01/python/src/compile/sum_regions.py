"""Ground actions between regions of a signed sum.

At each occurrence, identify the ground alternatives by their *local*
indices. The rest of the carrier is a spectator. Map each alternative's
payload and already delivered questions to one common order, apply the
ordinary ground morphism, and undo the placement on the resulting label.
No histories are stored. No matrix of the enclosing type is constructed.
"""
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter

from backends.wiring import routed_commands
from compile.code_layout import same_ordered_codes
from compile.cutgraph import CutGraphRefusal, render_commands
from compile.frames import canonical_frame
from compile.guarded_basis import sparse_tag_permutation_box
from core.perm import WirePerm, inverse
from lang.terms import ExpInvolution, GlobalPhase, Id, NPlusMap, PlusMap, Seq, TagPerm
from lang.types import Q, Ten, Unit, build_plus_tree, flatten_plus, payload_width, tag_width, width
from typing_.check import type_of


@dataclass
class GroundCut:
    site: tuple
    term: object
    word: object
    index: int
    payload: tuple
    delivered: tuple
    end: int
    commands: list = field(default_factory=list)

    def place(self, graph, n):
        """Resolve only after pending connections have been supplied."""
        def wire(line):
            q = graph.resolve(line).qubit
            if q is None:
                raise CutGraphRefusal("ground sum cut has an unresolved line")
            return q
        return _Port(self.site, self.term, self.index, self.word.code,
                     tuple(map(wire, self.word.lines)), tuple(map(wire, self.payload)),
                     sorted((wire(dst), wire(src)) for dst, src in self.delivered),
                     render_commands(graph, n, self.commands))


@dataclass(frozen=True)
class _Port:
    site: tuple
    term: object
    index: int
    code: int
    tags: tuple
    payload: tuple
    sent: list
    prefix: object


def emit_guarded(out, guard, commands, phase=0., place=lambda i: i):
    from compile.to_pytket import _emit_nway_controlled, _discharge_branch_phase
    word = 0
    for _, bit in guard:
        word = 2 * word + bit
    wires = [q for q, _ in guard]
    if commands:
        _emit_nway_controlled(out, wires, word, commands, place)
    _discharge_branch_phase(out, wires, [word], phase)


def _extend_ground(term, ty, pad, spare):
    """Extend by identity before lowering, including the scalar on siblings.

    Flattening the whole expression under PlusMap can force a dense box.
    For a uniform register, pad each factor instead. A basis permutation
    must fix every idle label on *all* its payload words.
    """
    leaves = tuple(flatten_plus(ty))
    n = len(leaves)
    # A finite data digit may have unused physical codes. Its type need
    # not equal the full padding word. The added arms still use the full
    # word, and every lifted operation is the identity on those arms.
    if all(t == leaves[0] for t in leaves) and width(leaves[0]) == width(pad):
        ports = leaves + (pad,)*spare
        reg = build_plus_tree(list(ports))
        if (isinstance(term, Seq) and type_of(term.f) == (ty, ty)
                and type_of(term.g) == (ty, ty)):
            return Seq(_extend_ground(term.f, ty, pad, spare),
                       _extend_ground(term.g, ty, pad, spare))
        if isinstance(term, NPlusMap) and tuple(term.summand_types) == leaves:
            return NPlusMap(ports, tuple(term.branches)+(Id(pad),)*spare)
        base = term.body if isinstance(term, ExpInvolution) else term
        if (isinstance(base, TagPerm) and base.ty == ty
                and all(i == j for i, j in enumerate(base.perm)
                        if i >= n << payload_width(ty))):
            perm = TagPerm(base.perm, reg)
            if base is term:
                return perm
            # exp(i theta (P + I_spare)) has scalar exp(i theta) on
            # every spare port. Erase it before a sibling can interfere.
            correction = NPlusMap(ports, tuple(Id(t) for t in leaves) +
                                   (GlobalPhase(-term.theta, pad),)*spare)
            return Seq(ExpInvolution(term.theta, perm, reg), correction)
    rest = build_plus_tree([pad] * spare)
    return PlusMap(ty, rest, term, Id(rest))


def _ground_block(term):
    """Give a ragged local sum identity on *every* unused tag. Those codes
    can designate live siblings at the enclosing higher-order type."""
    from compile.to_pytket import _compile_ordinary_leaf
    ty, _ = type_of(term)
    spare = (1 << tag_width(ty)) - len(flatten_plus(ty))
    if spare:
        # A sibling may have arbitrary contents, including nonzero padding.
        pad = Unit()
        for _ in range(payload_width(ty)):
            pad = Q() if isinstance(pad, Unit) else Ten(Q(), pad)
        term = _extend_ground(term, ty, pad, spare)
    b = _compile_ordinary_leaf(term)
    face = canonical_frame(type_of(term)[0])
    if (b.circuit.n_qubits != face.n_qubits or
            any(f is None or f.n_qubits != face.n_qubits or
                not same_ordered_codes(f.codes, face.codes)
                for f in (b.input_frame, b.logical_output_frame()))):
        raise CutGraphRefusal("ground sum needs a canonical local interface")
    return routed_commands(b.circuit.get_commands(), b.perm), float(b.circuit.phase)


def label_permutation(width, before, after):
    """Extend a partial bijection. Only the union of both charts can move."""
    src, dst = set(before), set(after)
    if len(src) != len(before) or len(dst) != len(after) or len(src) != len(dst):
        raise CutGraphRefusal("label transport needs a bijection")
    chart = list(range(max(src | dst) + 1))
    for i, j in zip(before, after, strict=True):
        chart[i] = j
    for i, j in zip(sorted(dst - src), sorted(src - dst), strict=True):
        chart[i] = j
    return sparse_tag_permutation_box(chart, width)


def _emit_cut(out, tags, outside, ports, cache):
    term = ports[0][0].term
    ty, _ = type_of(term)
    length = len(flatten_plus(ty))
    ports.sort(key=lambda row: row[0].index)
    if [cut.index for cut, _ in ports] != list(range(length)):
        raise CutGraphRefusal("ground sum has an incomplete or duplicated local interface")
    codes = [cut.code for cut, _ in ports]
    if len(set(codes)) != length:
        raise CutGraphRefusal("overlapping ground sum encodings")

    # In the local chart the first lines are payload, then questions in
    # public destination order. Equal widths alone do not justify a join.
    # Use an existing ordering: when all arms agree, alignment is free.
    first = ports[0][0]
    target = [*first.payload, *(q for _, q in first.sent)]
    destinations = [dst for dst, _ in first.sent]
    support = set(target)
    returns = []
    for cut, guard in ports:
        sent = cut.sent
        order = [*cut.payload, *(q for _, q in sent)]
        if (len(support) != len(order) or set(order) != support or
                [dst for dst, _ in sent] != destinations):
            raise CutGraphRefusal("ground sum alternatives disagree on live signed ports")
        prefix = cut.prefix
        commands = prefix.get_commands()
        protected = {q for q, _ in guard}
        if protected.intersection(support) or any(
                q.index[0] in protected for cmd in commands for q in cmd.qubits):
            raise CutGraphRefusal("payload and ground sum tag overlap")
        relative = list(range(out.n_qubits))
        for dst, src in zip(target, order, strict=True):
            relative[dst] = src
        align = WirePerm(relative)
        emit_guarded(out, guard, routed_commands(commands, align), float(prefix.phase))
        returns.append((guard, inverse(align)))

    # Regroup in the *label* register alone. This also covers a ground
    # subtree whose leaves are nonadjacent after additive symmetries.
    k = tag_width(ty)
    if k > len(tags):
        raise CutGraphRefusal("local sum does not fit its tag register")
    base = (codes[0] >> k) << k
    if codes == list(range(base, base + length)):
        scatter = None
    else:
        base = 0
        scatter = label_permutation(len(tags), range(length), codes)
        out.add_gate(scatter.dagger, list(tags))
    high = tuple((q, (base >> i) & 1) for i, q in enumerate(reversed(tags[:-k]), k))
    placed = tags[-k:] + first.payload
    if id(term) not in cache:
        cache[id(term)] = _ground_block(term)
    commands, phase = cache[id(term)]
    emit_guarded(out, outside + high, commands, phase, placed.__getitem__)
    if scatter is not None:
        out.add_gate(scatter, list(tags))
    for guard, undo in returns:
        emit_guarded(out, guard, routed_commands([], undo))


def emit_regions(out, blocks):
    """The order along each signed path induces a partial order of cuts.
    Disjoint arms need not encounter the same number of ground maps."""
    dependencies = TopologicalSorter()
    sites = {}
    for guard, _, _, cuts in blocks:
        prev = ()
        for cut in cuts:
            tags = cut.tags
            outside = tuple((q, b) for q, b in guard if q not in tags)
            key = cut.site, tags, outside
            dependencies.add(key, *prev)
            sites.setdefault(key, []).append((cut, guard))
            prev = (key,)
    cache = {}
    try:
        for key in dependencies.static_order():
            _emit_cut(out, key[1], key[2], sites[key], cache)
    except CycleError as exc:
        raise CutGraphRefusal("cyclic dependence between ground sum actions") from exc
    return len(sites)
