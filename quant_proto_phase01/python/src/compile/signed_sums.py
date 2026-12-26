"""Closed bifunctorial maps with function-valued summands.

There are two different operations here. A structural map transports *whole*
bundles. Its branches can use the ordinary sum alignment plan. A map that
opens a bundle must connect question ports backwards and answers forwards.
Keep the higher-order alternatives separate. At a ground sub-sum, reconcile
the signed ports and delegate the entire local action to ordinary lowering.
The next region dispatches on the outgoing label. The flat carrier is an
encoding, not a promise that a label is immutable through composition.
"""
from bisect import bisect_right
from dataclasses import dataclass

from lang.analysis import node_fact
from lang.terms import (
    Contextual, Apply, AssocPlusL, AssocPlusR, AssocTenL, AssocTenR, CasePar, DistL,
    DistR, GlobalPhase, Id, Lam, NPlusMap, Pair, PlusMap, Seq, TenTerm,
    TwistPlus, TwistTen, Var,
)
from lang.types import Plus, Ten, flatten_plus, has_arrow, payload_width, tag_width, width
from typing_.check import TypeCheckError, type_of
from compile.cutgraph import (
    Cell, CutGraphRefusal, Data, SignedPorts, PairV, PortLeaf, Value, compile_cutgraph, root_domains,
)
from compile.frames import canonical_frame
from compile.sum_regions import GroundCut, emit_guarded, emit_regions, label_permutation


def arms(t):
    if isinstance(t, PlusMap):
        return ((t.ty_left, t.left), (t.ty_right, t.right))
    return tuple(zip(t.summand_types, t.branches, strict=True))


def _closed(t):
    from compile.to_pytket import _free_names
    return all(not _free_names(f) and type_of(f)[0] == a for a, f in arms(t))


@node_fact
def bundle_map(t):
    """No binder can open a signed slot in a purely structural map."""
    from compile.to_pytket import _free_names
    if isinstance(t, (Id, TwistTen, TwistPlus, AssocTenL, AssocTenR,
                      AssocPlusL, AssocPlusR, DistL, DistR, GlobalPhase)):
        return True
    if isinstance(t, (PlusMap, NPlusMap)):
        return _closed(t) and all(bundle_map(f) for _, f in arms(t))
    if isinstance(t, (Seq, TenTerm)):
        return (bundle_map(t.f) and bundle_map(t.g)
                and (isinstance(t, TenTerm) or type_of(t.f)[1] == type_of(t.g)[0]))
    if isinstance(t, (Contextual, Apply, Lam, Pair, Var)):
        return False
    return not _free_names(t) and not any(map(has_arrow, type_of(t)))


@node_fact
def _uses_ground_tag(term):
    """Whole-word operations require an ordinary sum chart. Coherence,
    phases and componentwise maps alone can keep the original tag."""
    if isinstance(term, (AssocPlusL, AssocPlusR, TwistPlus, Id, GlobalPhase)):
        return False
    if isinstance(term, Seq):
        return _uses_ground_tag(term.f) or _uses_ground_tag(term.g)
    if isinstance(term, (PlusMap, NPlusMap)):
        return any(isinstance(a, Plus) and _uses_ground_tag(f) for a, f in arms(term))
    return True


@node_fact
def needs_sectors(t):
    """Raw bundle wiring keeps its in-place ABI. Under binders, connect
    even structural permutations at their signed interfaces."""
    from compile.to_pytket import _plus_with_lolli_anywhere
    if _has_signed_map(t):
        return not bundle_map(t)
    # A distributor can itself be the entire body of a closed operation.
    # Its returned questions still cross the cut in the reverse direction.
    return (isinstance(t, Lam) and _plus_with_lolli_anywhere(t.cod)
            and _has_distribution(t))


@node_fact
def _has_distribution(t):
    from compile.to_pytket import _subterms
    if isinstance(t, CasePar):
        return False
    if isinstance(t, (DistL, DistR, TwistPlus, AssocPlusL, AssocPlusR)):
        return has_arrow(type_of(t)[1])
    return any(_has_distribution(c) for c in _subterms(t))


@node_fact
def _has_signed_map(t):
    from compile.to_pytket import _subterms
    if isinstance(t, Contextual):
        return True
    if isinstance(t, CasePar):
        return False  # its certified encoder has its own cut rule
    if isinstance(t, (PlusMap, NPlusMap)):
        # Respect the existing coherent-case ABI. Those arms consume a
        # distributed context via LetPair and return first-order results.
        # A sealed *operation* is supplied as an application to the
        # identity on the exact arm. Keep that binder until it is plugged.
        dom, cod = type_of(t)
        if has_arrow(dom):
            from compile.to_pytket import _free_names
            for declared, arm in arms(t):
                actual = type_of(arm)[0]
                if (actual != declared and not _free_names(arm)
                        and (has_arrow(declared) or has_arrow(actual))):
                    raise TypeCheckError("signed sum arm requires its exact domain")
        if has_arrow(cod) or (has_arrow(dom) and any(
                isinstance(f, Apply) and isinstance(f.arg, Id) for _, f in arms(t))):
            return _closed(t)
    return any(_has_signed_map(child) for child in _subterms(t))


@dataclass(frozen=True)
class _Word:
    lines: tuple
    code: int
    count: int
    idle: tuple


@dataclass(frozen=True)
class _Selected(Value):
    # The enclosing word locates the physical label. Only the current
    # subtree determines whether an ordinary sum operation is available.
    ty: Plus
    word: _Word
    index: int
    value: Value


class _Split(Exception):
    """Request exactly the alternatives needed by this occurrence."""


def _leaves(ty):
    return flatten_plus(ty) if isinstance(ty, Plus) else (ty,)


class _SumPort(PortLeaf):
    """A public negative sum. The tag determines the payload port tree."""
    def __init__(self, ty, lines):
        super().__init__([Cell(line) for line in lines], ty)
        self.lines = lines


class _SectorGraph(SignedPorts):
    def __init__(self, path, public_ports, **kwargs):
        super().__init__(**kwargs)
        self.path = path
        self.public_ports = public_ports
        self.words = []
        self.outputs = []
        self.regions = []
        self._context = ()
        self._visits = {}

    def _occurrence(self, m):
        # Shared syntax can occur in several arms and more than once in
        # sequence. Count uses within their enclosing sum-map occurrences.
        key = self._context, id(m)
        i = self._visits.get(key, 0)
        self._visits[key] = i + 1
        return key, i

    def lower_on_input(self, term, v, env, sector):
        # Delegate a closed first-order composite as one block, even when
        # its input arrived as a child of a function-valued alternative.
        # Pure additive coherence only changes local indices.
        if (isinstance(v, _Selected) and not has_arrow(v.ty)
                and isinstance(term, (Seq, PlusMap, NPlusMap))
                and type_of(term) == (v.ty, v.ty) and bundle_map(term)
                and _uses_ground_tag(term)):
            return self._ground(term, v, sector)
        return super().lower_on_input(term, v, env, sector)

    def _ground(self, m, v, sector):
        """End one constant-label region at a first-order sum boundary.

        A path indexes a *port* here. Resuming at port i describes the
        suffix for output i, regardless of which input fed it.
        """
        if sector.guard:
            raise CutGraphRefusal("a ground sum cut cannot escape a pending case guard")
        ty = v.ty
        leaf = _leaves(ty)[v.index]
        data = self.fix_open_components(v.value, leaf, sector)
        face = canonical_frame(leaf)
        active = self.to_face(self.lines_of(data, sector), self.joint_frame(data, sector),
                              face, sector, "ground sum payload").placed
        pad = payload_width(ty) - len(active)
        if pad > len(v.word.idle):
            raise CutGraphRefusal("ground sum needs more payload padding than its carrier")
        sent = tuple((dst, self.qline(sector, c.line)) for dst, c in self.root_cells
                     if c.line is not c.neutral)
        payload = tuple(self.qline(sector, line) for line in active) + v.word.idle[:pad]
        cut = GroundCut(self._occurrence(m), m, v.word, v.index,
                        payload, sent, len(self.commands))
        self.regions.append(cut)
        return _Selected(ty, v.word, v.index, self.value_from_lines(leaf, active, face))

    def schedule(self, roots):
        if not self.regions:
            return super().schedule(roots)
        # Preserve the actual dependency order. A delayed delivery may
        # reorder commands within an interval, never across a label change.
        commands = super().schedule(roots, merge=False)
        ends = [cut.end for cut in self.regions]
        tail, previous = [], 0
        for cmd in commands:
            i = bisect_right(ends, cmd.seq)
            if i < previous:
                raise CutGraphRefusal("a signed dependency crosses a ground sum cut")
            previous = i
            segment = self.regions[i].commands if i < len(ends) else tail
            segment.append(cmd)
        return tail

    def port_from_lines(self, ty, lines, *, local_to=None):
        if (isinstance(ty, Plus) and local_to is None
                and all(line.kind == "input" for line in lines)):
            return _SumPort(ty, lines)
        return super().port_from_lines(ty, lines, local_to=local_to)

    def connect(self, v, port, sector, *, defer=True):
        if isinstance(port, _SumPort):
            self._offer(v, port.ty, port.lines, sector)
            return
        super().connect(v, port, sector, defer=defer)

    def _read(self, v, ty, sec):
        if isinstance(v, _Selected):
            if v.ty != ty:
                raise CutGraphRefusal("sum selection requires its declared subtree")
            return v
        if not isinstance(v, Data):
            raise CutGraphRefusal("sum map requires a tagged argument")
        leaves = _leaves(ty)
        i = len(self.words)
        if i == len(self.path):
            raise _Split(len(leaves))
        code = self.path[i]
        leaf = leaves[code]
        v = self.fix_open_components(v, ty, sec)
        frame = self.producer_frame(v, ty)
        lines = self.to_face(v.lines, frame, canonical_frame(ty), sec,
                             "sum input").placed
        k = tag_width(ty)
        end = k + width(leaf)
        word = _Word(tuple(lines[:k]), code, len(leaves), tuple(lines[end:]))
        self.words.append(word)
        return _Selected(ty, word, code, self.value_from_lines(leaf, lines[k:end]))

    @staticmethod
    def _part(v, types):
        i = v.index
        for j, ty in enumerate(types):
            n = len(_leaves(ty))
            if i < n:
                return j, (_Selected(ty, v.word, i, v.value) if isinstance(ty, Plus)
                           else v.value)
            i -= n
        raise CutGraphRefusal("sum input tag outside its declared arms")

    @staticmethod
    def _pack(word, cod, types, j, value):
        idx = sum(len(_leaves(t)) for t in types[:j])
        if isinstance(types[j], Plus):
            if not isinstance(value, _Selected) or value.ty != types[j]:
                raise CutGraphRefusal("sum map lost the nested tag")
            idx += value.index
            value = value.value
        return _Selected(cod, word, idx, value)

    def _contextual(self, term, v, sector):
        """Interpret the derivation on this path. No summed bank is ever
        opened. Each remaining value is the original graph object, with
        its own closure, negative ports and pending connections intact."""
        from typing_.contexts import derive, product
        d = derive(term)
        if any(d.residual):
            raise CutGraphRefusal("a held context must be discharged before export")
        reg, bank = self.split(v, d.dom.left, d.dom.right, sector)
        values = {}
        for i, ty in enumerate(term.slots[:-1]):
            values[i], bank = self.split(bank, ty, product(term.slots[i+1:]), sector)
        values[len(term.slots)-1] = bank
        if len(term.ports) == 1:
            data, index, word = reg, 0, None
        else:
            tagged = self._read(reg, d.dom.left, sector)
            data, index, word = tagged.value, tagged.index, tagged.word
        site = self._occurrence(term)
        parent = self._context
        try:
            for step in d.steps:
                part, local = step[index]
                self._context = site, part.occurrence
                if isinstance(part.action, Id) and not part.take:
                    continue
                if len(part.members) > 1:
                    # Retype just this sub-sum. The label's physical
                    # coordinates and all the unused values stay in place.
                    view = _Selected(part.register, word, local, data)
                    data = self._ground(part.action, view, sector).value
                    continue
                if part.take:
                    fields = [values.pop(i) for i in part.take]
                    args = fields[-1]
                    for val in reversed(fields[:-1]):
                        args = PairV(val, args)
                    data = PairV(data, args)
                data = self.lower_on_input(part.action, data, {}, sector)
        finally:
            self._context = parent
        if values:
            raise CutGraphRefusal("undelivered linear context")
        return data if word is None else _Selected(d.cod, word, index, data)

    def morph(self, m, v, env, sector):
        if isinstance(m, Contextual):
            return self._contextual(m, v, sector)
        if isinstance(m, (PlusMap, NPlusMap)):
            dom, cod = type_of(m)
            if not isinstance(v, _Selected) and not (has_arrow(dom) or has_arrow(cod)):
                return super().morph(m, v, env, sector)
            if not _closed(m):
                raise TypeCheckError("higher-order sum map requires closed, typed arms")
            rows = arms(m)
            tagged = self._read(v, dom, sector)
            j, operand = self._part(tagged, [a for a, _ in rows])
            parent = self._context
            self._context = self._occurrence(m), j
            try:
                result = self.lower_on_input(rows[j][1], operand, {}, sector)
            finally:
                self._context = parent
            return self._pack(tagged.word, cod, [type_of(f)[1] for _, f in rows], j, result)
        if isinstance(m, (DistL, DistR)):
            dom, cod = type_of(m)
            x, y = self.split(v, dom.left, dom.right, sector)
            right = isinstance(m, DistR)
            tagged = self._read(y if right else x, dom.right if right else dom.left, sector)
            a = dom.right if right else dom.left
            j, payload = self._part(tagged, (a.left, a.right))
            pair = PairV(x, payload) if right else PairV(payload, y)
            return self._pack(tagged.word, cod, (cod.left, cod.right), j, pair)
        if isinstance(m, (AssocPlusL, AssocPlusR, TwistPlus)):
            dom, cod = type_of(m)
            tagged = self._read(v, dom, sector)
            index = tagged.index
            if isinstance(m, TwistPlus):
                a, b = len(_leaves(m.a)), len(_leaves(m.b))
                index = (index + b) % (a + b)
            return _Selected(cod, tagged.word, index, tagged.value)
        if isinstance(v, _Selected) and not isinstance(m, (Id, GlobalPhase, Seq)):
            dom, cod = type_of(m)
            if dom == v.ty == cod and not has_arrow(v.ty) and bundle_map(m):
                return self._ground(m, v, sector)
            raise CutGraphRefusal(f"{type(m).__name__} requires a ground sum interface")
        return super().morph(m, v, env, sector)

    def _offer(self, v, ty, lines, sector):
        """Connect a result to the actual public sink, including negative
        questions. Do not export a function by copying its input bundle."""
        if isinstance(ty, Plus) and has_arrow(ty) and not isinstance(v, _Selected):
            v = self._read(v, ty, sector)
        if isinstance(v, _Selected):
            if v.ty != ty:
                raise CutGraphRefusal("sum export requires its declared subtree")
            k = tag_width(ty)
            labels = tuple(lines[:k]) if self.public_ports else v.word.lines
            self.outputs.append(_Word(labels, v.index, len(_leaves(ty)), ()))
            leaf = _leaves(ty)[v.index]
            end = k + width(leaf)
            self._offer(v.value, leaf, lines[k:end], sector)
            if not self.public_ports:
                if k != len(v.word.lines):
                    raise CutGraphRefusal("in-place sum needs a common label width")
                self.through.extend(zip(lines[:k], v.word.lines, strict=True))
                self.through.extend(zip(lines[end:], v.word.idle))
        elif isinstance(v, PairV) and isinstance(ty, Ten):
            n = width(ty.left)
            self._offer(v.fst, ty.left, lines[:n], sector)
            self._offer(v.snd, ty.right, lines[n:], sector)
        else:
            self.connect(v, super().port_from_lines(ty, lines), sector)

    def export(self, v, sector, ty):
        result = super().export(v, sector, ty)
        if self.public_ports:
            # Reserve each incoming label in place until we know the tag
            # layouts of *all* paths. No payload may occupy its position.
            for word in self.words + self.outputs:
                for line in word.lines:
                    line = self.resolve(line)
                    self.connections[line] = line
        return result

    def bits(self, words):
        bits = []
        for w in words:
            if not 0 <= w.code < w.count:
                raise CutGraphRefusal("tag outside the declared summands")
            for i, line in enumerate(w.lines):
                q = self.resolve(line).qubit
                if q is None:
                    raise CutGraphRefusal("sum tag has no public position")
                bits.append((q, (w.code >> (len(w.lines) - i - 1)) & 1))
        if len(dict(bits)) != len(bits):
            raise CutGraphRefusal("sum tags overlap")
        return tuple(bits)


def _sectors(term, domains, explain):
    pending = [()]
    while pending:
        path = pending.pop()
        def make(**kwargs):
            nonlocal low
            low = _SectorGraph(path, bool(domains), **kwargs)
            return low
        low = None
        try:
            block = compile_cutgraph(term, public_domains=domains,
                                     explain=explain, _factory=make)
        except _Split as branch:
            pending.extend((*path, i) for i in reversed(range(branch.args[0])))
            continue
        guard = low.bits(low.words)
        cuts = [cut.place(low, block.circuit.n_qubits) for cut in low.regions]
        result = low.bits(low.outputs)
        if not domains:
            # The through connections already place the label registers.
            # Compare their codes on the original wires, even after a
            # tensor permutation changes the order in which they exit.
            codes = dict(result)
            if set(codes) != {q for q, _ in guard}:
                raise CutGraphRefusal("in-place sum has unmatched label registers")
            result = tuple((q, codes[q]) for q, _ in guard)
        yield guard, result, block, cuts


def _check_partition(patterns):
    """Different paths must be orthogonal even for ragged tag trees."""
    patterns = list(patterns)
    if len({tuple(i for i, _ in p) for p in patterns}) == 1:
        if len(set(patterns)) != len(patterns):
            raise CutGraphRefusal("duplicate signed sum path")
        return
    seen = []
    for pattern in patterns:
        if any(all(i not in other or other[i] == b for i, b in pattern)
               for other in seen):
            raise CutGraphRefusal("overlapping signed sum paths")
        seen.append(dict(pattern))


def _copy_labels(circuit, pairs):
    """XOR the output label into its zero slots, then erase the input
    using the inverse correspondence. Orthogonality is checked both ways."""
    from compile.guarded_basis import emit_guarded_operation
    from pytket.circuit import Op, OpType
    x = Op.create(OpType.X)
    for direction in (0, 1):
        for pair in pairs:
            source, target = pair[direction], pair[1 - direction]
            for wire, bit in target:
                if bit and not emit_guarded_operation(circuit, x, [wire], source):
                    raise CutGraphRefusal("cannot transport the signed label")


def _drop_idle_controls(actions):
    """Erase a guard bit only if *both* words have the very same action.
    A forwarded abstract result must not control its supplier's questions.
    Keep unused binary encodings intact and compare phases explicitly.
    """
    actions = {guard: (commands, phase) for guard, commands, phase in actions}
    for wire, _ in next(iter(actions)):
        merged = {}
        for guard, action in actions.items():
            sibling = tuple((q, b ^ (q == wire)) for q, b in guard)
            if actions.get(sibling) != action:
                break
            merged[tuple(pair for pair in guard if pair[0] != wire)] = action
        else:
            actions = merged
    return [(guard, *action) for guard, action in actions.items()]


@node_fact
def _validate_cuts(term):
    """A boundary with function-valued alternatives needs an exact type.
    The legacy width convention for ordinary gate composition is weaker."""
    from compile.to_pytket import _plus_with_lolli_anywhere, _subterms
    held = isinstance(term, Contextual)
    for child in _subterms(term):
        held = _validate_cuts(child) or held
    if isinstance(term, Seq):
        left, right = type_of(term.f)[1], type_of(term.g)[0]
        if left != right and (held or any(map(_plus_with_lolli_anywhere, (left, right)))):
            raise TypeCheckError("signed sum composition requires matching interfaces")
    return held


def compile_sectors(term, *, materialize, explain, artifacts, public_domains):
    """Elaborate typed paths, multiplex on incoming tags and place outputs.

    Each block contains the final constant-label interval, with the earlier
    intervals attached to their ground cuts. The caller
    records its root artifact. Path-local receipts cannot be published as
    unconditional occurrences on the combined circuit.
    """
    from pytket.circuit import Circuit
    from backends.wiring import finish_wiring, routed_commands
    from core.perm import WirePerm, identity, inverse
    from compile.code_layout import same_ordered_codes
    from compile.frames import (DERIVED, SelectedBoundary, apply_wire_perm,
                                chart_of_frame)
    from compile.to_pytket import Compiled, _fresh_name, _all_names

    _validate_cuts(term)
    domains = root_domains(term) if public_domains is None else public_domains
    if not domains and any(map(has_arrow, type_of(term))):
        dom, cod = type_of(term)
        name = _fresh_name("sum", _all_names(term))
        term = Lam(name, dom, cod, Seq(Var(name, dom), term))
        domains = (dom,)
    blocks = list(_sectors(term, domains, explain))
    source, target, first, _ = blocks[0]
    n = first.circuit.n_qubits
    labels = [(a, b) for a, b, _, _ in blocks]
    _check_partition(a for a, _ in labels)
    _check_partition(b for _, b in labels)
    # Usually the tag keeps the same word and can be moved statically.
    # Nested distribution can merge several input tags into one flat tag.
    fixed_tags = all([q for q, _ in a] == [q for q, _ in source]
                     and [q for q, _ in b] == [q for q, _ in target]
                     for a, b in labels)
    same = fixed_tags and all([x for _, x in a] == [y for _, y in b]
                              for a, b in labels)
    if domains and ({q for a, _ in labels for q, _ in a} &
                    {q for _, b in labels for q, _ in b}):
        raise CutGraphRefusal("signed sum labels require independent ports")
    common = first.perm if fixed_tags else identity(n)
    actions = []
    out = Circuit(n)
    fout = first.logical_output_frame()
    for guard, result, block, _ in blocks:
        if (block.circuit.n_qubits != n or not same_ordered_codes(
                block.logical_output_frame().codes, fout.codes)):
            raise CutGraphRefusal("signed alternatives have different public frames")
        cmds = routed_commands(block.circuit.get_commands(), block.perm, common)
        protected = {q for q, _ in guard}
        if domains:
            protected.update(q for q, _ in result)
        if any(q.index[0] in protected for c in cmds for q in c.qubits):
            raise CutGraphRefusal("signed map needs a stable, independent tag")
        actions.append((guard, cmds, float(block.circuit.phase)))
    count = emit_regions(out, blocks)
    for guard, cmds, phase in (_drop_idle_controls(actions) if fixed_tags else actions):
        emit_guarded(out, guard, cmds, phase)
    if domains and fixed_tags:
        order = list(common.new_to_old)
        if any(order[q] != q for q, _ in source + target):
            raise CutGraphRefusal("a tag is also used by the payload")
    if domains and same:
        for (i, _), (j, _) in zip(source, target, strict=True):
            order[i], order[j] = j, i
        common = WirePerm(order)
    elif domains:
        _copy_labels(out, labels)
    elif any(a != b for a, b in labels):
        # No second tag register exists. Relabel after the last read,
        # using the same code transport as a local ground cut.
        if not fixed_tags:
            raise CutGraphRefusal("in-place relabelling needs one common register")
        def code(pattern):
            return sum(b << i for i, (_, b) in enumerate(reversed(pattern)))
        change = label_permutation(len(source), [code(a) for a, _ in labels],
                                   [code(b) for _, b in labels])
        out.add_gate(change, [q for q, _ in source])
    out, route, _ = finish_wiring(out, common, fixed=materialize)
    fout = apply_wire_perm(fout, inverse(route).new_to_old)
    fin = first.input_frame
    sb = SelectedBoundary(ingress=chart_of_frame(fin, "ambient"),
                          egress=chart_of_frame(fout, "ambient"),
                          origin="signed sum", authority=DERIVED)
    return Compiled(circuit=out, perm=route, fixed_outputs=materialize,
                    log=[f"Signed sum: {len(blocks)} paths, {count} ground cuts"] if explain else None,
                    input_frame=fin, output_frame=fout, selected_boundary=sb)
