"""Typed-cut reference lowering for continuation-bearing programs.

One logical pass over the typed derivation builds a graph of *lines*
(logical wires), *cells* (the ports of abstract functions and of a capture's
hole), *placeholders* (open inputs of continuations and of promised extras),
guarded *commands* (gates and phases, each recorded on the lines it touches,
under the tag words of the coherent regions it belongs to) and
*connections* (deliveries into cells, bindings of placeholders, guarded
transports). Every Source constructor has one rule (ARCHITECTURE.md,
section 3):

  Variable          expose the binding's value; an abstract function is its
                    complete signed port tree over its bundle lines
  Pair / LetPair    ordered product; projection by the typed components
  Lambda            a closure over its captured bindings; as a value its body
                    runs on fresh carrier lines
  Application       connect the operand to the head's declared domain by type
                    path (polarity reversed under an arrow), expose the
                    head's result
  Sequence/primitive a gate or phase is one command; any other first-order
                    morphism is a leaf block of the existing emitter, its
                    gates and routing imported on the block's lines
  Capture           X = (P -o Q) -o R, Y = P (x) (Q -o R): the hole's dom
                    cells receive the question (P), its cod placeholders are
                    the continuation's input, R is the body's result
  Handling family   an interface call runs its provider; the answer flows
                    back, the extra settles the family's K component (a
                    promise while the call is still owed by an escaping
                    value, settled when that value is applied)
  Coherent case     each arm is lowered over the same bindings under its own
                    tag word with a sector-local view of the lines; the exit
                    transports every arm's result (and the captured lines of
                    a common escaping function) to the common C slot with
                    tag-controlled swaps and publishes (tag, C); a function
                    that differs between the sectors cannot leave the block
                    (named refusal)

Placement: commands are scheduled by their per-qubit chains (a placeholder's
chain follows the chain of the line that supplies it, after the guarded
transports of the other sectors). A cut checks for wire loops and cycles in
unconditional command order. The scheduler checks the full order once the
guarded supplies are known. The qubits are the root
inputs and the fresh lines actually used; the result sits after the inputs
in the public carrier layout, the remaining lines before it in ascending
order.

The emitted circuit is the reference: unoptimized and exact, drawing the
gates the source commands name (H; H stays H; H). It is checked by the
generated-program oracle and the exact-matrix fixtures.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from lang.types import Q, Unit, Ten, Plus, Arrow, width
from lang.terms import (
    Id, GlobalPhase, Seq, Pair, LetPair, Lam, Apply, Var, FunVar, Capture,
    HandleFamily, PlusMap, DistR, UndistL,
)
from typing_.check import type_of
from core.perm import WirePerm, identity as perm_identity


class CutGraphRefusal(Exception):
    """A named refusal of the reference lowering (never a miscompile)."""


# --------------------------------------------------------------------------
# lines, cells, commands
# --------------------------------------------------------------------------

class Line:
    """A logical wire. Kinds: 'input' (a root qubit), 'fresh' (an allocated
    carrier or ancilla line), 'placeholder' (an open input, bound later to the
    line that supplies it)."""
    __slots__ = ("id", "kind", "timeline", "bound", "binding_guard", "junction", "label", "qubit")

    def __init__(self, id_, kind, label=""):
        self.id = id_
        self.kind = kind
        self.timeline: list = []      # Command | ("bind", placeholder Line)
        self.bound: Optional[Line] = None
        self.binding_guard: Tuple[Tuple[Line, int], ...] = ()
        self.junction: list = []      # guarded transports before this chain
        self.label = label
        self.qubit: Optional[int] = None

    def __repr__(self):
        return f"L{self.id}{self.kind[0]}"


class Cell:
    """A port of an abstract function or a hole: the line delivered into it.
    `neutral` is the line the port carried before any delivery (the
    environment's own wire for that port); None for a hole."""
    __slots__ = ("line", "neutral", "label")

    def __init__(self, neutral, label=""):
        self.line = neutral
        self.neutral = neutral
        self.label = label


class PlaceholderCell(Cell):
    """A continuation's input port: delivering binds its placeholder."""
    __slots__ = ("ph",)

    def __init__(self, ph):
        super().__init__(None, label=ph.label)
        self.ph = ph


@dataclass
class Command:
    op: tuple                        # ("gate", OpType, params) | ("op", pytket Op) | ("swap",) | ("phase", theta)
    phys: List[Line]                 # qubit lines at creation (re-resolved at emission)
    guard: List[Tuple[Line, int]]    # (tag qubit line, bit)
    seq: int = 0


# --------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------

class Value:
    pass


class Data(Value):
    def __init__(self, lines):
        self.lines = list(lines)


class PairV(Value):
    def __init__(self, fst, snd):
        self.fst, self.snd = fst, snd


class UnitV(Value):
    pass


class Fun(Value):
    """A function value: an open function (`dom_port` + `result`), a closure
    (`closure` = (Lam, captured env)), or a family interface (`call` =
    (provider value, B type, K type, K promise)). A call runs the provider
    where it is applied -- in a coherent arm, under the arm's tag, so that an
    arm-dependent order of calls is honoured; identical guarded commands of
    complementary arms are merged afterwards (shared-call hoisting)."""

    def __init__(self, *, dom_port=None, result=None, closure=None, call=None,
                 ty=None, label=""):
        self.dom_port, self.result = dom_port, result
        self.closure, self.call = closure, call
        self.ty, self.label = ty, label


class Promise(Value):
    """The value a provider call settles (its extra). A consumer that needs it
    before the call runs takes placeholders, bound at settlement; an
    application of an unsettled callable extra is performed at settlement on
    placeholder results."""

    def __init__(self, ty, label=""):
        self.ty, self.label = ty, label
        self.value: Optional[Value] = None
        self.waiting: list = []

    def settle(self, value):
        if self.value is not None:
            raise CutGraphRefusal(f"the extra {self.label} settled twice")
        self.value = value
        waiting, self.waiting = self.waiting, []
        for cb in waiting:
            cb(value)


class PortLeaf:
    def __init__(self, cells):
        self.cells = list(cells)


class PortPair:
    def __init__(self, left, right):
        self.left, self.right = left, right


class PortArrow:
    """A function-shaped sink: the head supplies `question` (a value) and
    receives the operand's answer into `answer` (a port tree)."""

    def __init__(self, question, answer):
        self.question, self.answer = question, answer


class Sector:
    """A coherent region: its tag words, and its view of which qubit each
    logical line sits on (a guarded transport exchanges two lines' places for
    this sector only)."""

    def __init__(self, guard=(), parent=None):
        self.guard = tuple(guard)
        self.view: Dict[Line, Line] = dict(parent.view) if parent is not None else {}
        self.settled: list = []       # (promise, value) settled inside this sector

    def phys(self, ln: Line) -> Line:
        return self.view.get(ln, ln)


# --------------------------------------------------------------------------
# the lowering
# --------------------------------------------------------------------------

class Lowering:
    def __init__(self, explain=False):
        self.lines: List[Line] = []
        self.commands: List[Command] = []
        self.log: List[str] = []
        self.explain = explain
        self._leaf_cache: dict = {}
        self.root_cells: List[Tuple[int, Cell]] = []   # (input position, cell)
        self.all_cells: List[Cell] = []                # every port cell over a real line
        self.owner: Dict[int, Cell] = {}               # id(line) -> the cell holding it
        self.root_input: Optional[Value] = None        # a morphism program's input

    # ---- lines -----------------------------------------------------------
    def new_line(self, kind, label=""):
        ln = Line(len(self.lines), kind, label)
        self.lines.append(ln)
        return ln

    def fresh(self, label=""):
        return self.new_line("fresh", label)

    def placeholder(self, label=""):
        return self.new_line("placeholder", label)

    def resolve(self, ln: Line) -> Line:
        n = 0
        while ln.bound is not None:
            ln = ln.bound
            n += 1
            if n > len(self.lines) + 1:
                raise CutGraphRefusal("cyclic placeholder binding")
        return ln

    def qline(self, sector: Sector, ln: Line) -> Line:
        """the line a logical line is realized on, in this sector"""
        return self.resolve(sector.phys(ln))

    # ---- commands --------------------------------------------------------
    def _record(self, cmd: Command, timelines: List[Line]):
        cmd.seq = len(self.commands)
        self.commands.append(cmd)
        for ln in timelines:
            ln.timeline.append(cmd)
        return cmd

    def emit(self, op, logical_lines, sector: Sector):
        phys = [self.qline(sector, l) for l in logical_lines]
        if len(set(phys)) != len(phys):
            raise CutGraphRefusal(
                f"a command {op[0]} touches one qubit twice: the derivation "
                f"identifies two lines of one gate")
        guard = [(self.qline(sector, t), b) for t, b in sector.guard]
        cmd = Command(op, phys, guard)
        tls = list(phys) + [t for t, _b in guard if t not in phys]
        return self._record(cmd, tls)

    def swap_places(self, a: Line, b: Line, sector: Sector):
        """a and b exchange qubits in this sector: a controlled SWAP under its
        tag words (unguarded, a plain SWAP) and the sector's view follows"""
        pa, pb = self.qline(sector, a), self.qline(sector, b)
        if pa is pb:
            return
        self.emit(("swap",), [a, b], sector)
        sector.view[a], sector.view[b] = pb, pa

    # ---- connections -----------------------------------------------------
    @staticmethod
    def _line_name(line: Line) -> str:
        return line.label or repr(line)

    def _bind_line(self, pending: Line, supplying: Line, guard=()):
        # Unconditional joins fix command order across the two chains.
        # Guarded supplies can change the remaining order as the case closes.
        verify_order = not guard and pending.timeline and supplying.timeline
        pending.bound = supplying
        pending.binding_guard = guard
        supplying.timeline.append(("bind", pending))
        if verify_order:
            roots = [line for line in self.lines if line.bound is None or line.binding_guard]
            try:
                self._sort_commands(self._command_dependencies(roots, unconditional_only=True))
            except CutGraphRefusal as error:
                supplying.timeline.pop()
                pending.bound = None
                pending.binding_guard = ()
                raise CutGraphRefusal(
                    f"cut {self._line_name(supplying)} -> {self._line_name(pending)}: {error}"
                ) from None

    def bind_placeholder(self, ph: Line, src: Line, sector: Sector):
        """A placeholder receives the line that supplies it. The first supply
        makes the two one qubit (the placeholder's chain continues the
        source's); a supply from another sector swaps that sector's line into
        the qubit under its guard, placed before the placeholder's chain."""
        root = self.resolve(ph)
        source = sector.phys(src)
        src_q = self.resolve(source)
        if root.kind == "placeholder":
            if root is src_q:
                # A repeated delivery can share a representative without
                # feeding its own input. Check the directed bindings.
                path = [ph]
                guards = dict(sector.guard)
                line = source
                while line is not None:
                    path.append(line)
                    if line is ph:
                        cycle = " <- ".join(self._line_name(port) for port in path)
                        raise CutGraphRefusal(f"cyclic wire connection: {cycle}")
                    if any(guards.get(tag, bit) != bit for tag, bit in line.binding_guard):
                        return
                    guards.update(line.binding_guard)
                    line = line.bound
                return
            self._bind_line(root, src_q, sector.guard)
            return
        # already supplied: an open source is identified with the qubit
        if src_q is root:
            if sector.guard:
                root.timeline.append(("supply", ph, tuple(
                    (self.qline(sector, t), b) for t, b in sector.guard)))
            return
        if src_q.kind == "placeholder":
            self._bind_line(src_q, root, sector.guard)
            return
        if not sector.guard:
            raise CutGraphRefusal(
                f"the open input {ph.label!r} is supplied twice without a "
                f"sector to distinguish the two (a linearity failure)")
        guard = [(self.qline(sector, t), b) for t, b in sector.guard]
        cmd = Command(("swap",), [src_q, root], guard)
        cmd.seq = len(self.commands)
        self.commands.append(cmd)
        src_q.timeline.append(cmd)
        root.timeline.append(("supply", ph, tuple(guard), cmd))
        for t, _b in guard:
            if t not in (src_q, root):
                t.timeline.append(cmd)
        # this sector's view: the source now sits on the placeholder's qubit,
        # and whatever line of this sector sat there moves to the source's
        holder = None
        for l, pq in sector.view.items():
            if self.resolve(pq) is root:
                holder = l
                break
        if holder is None:
            for l in self.lines:
                if l.bound is None and l is not src and l.kind != "placeholder" \
                        and l not in sector.view and self.resolve(l) is root:
                    holder = l
                    break
        sector.view[src] = root
        if holder is not None and holder is not src:
            sector.view[holder] = src_q

    def deliver(self, line: Line, cell: Cell, sector: Sector):
        """A line enters a port cell. A hole's or neutral cell takes it; a
        cell already holding a delivered line receives another sector's line
        by a guarded transport into its place."""
        if isinstance(cell, PlaceholderCell):
            self.bind_placeholder(cell.ph, line, sector)
            return
        if cell.line is None or cell.line is cell.neutral:
            displaced = cell.line
            cell.line = line
            src_cell = self.owner.get(id(line))
            self.owner[id(line)] = cell
            if displaced is not None and src_cell is not None and src_cell is not cell:
                # the two channels exchange lines: the port's previous line
                # moves into the cell the delivered line came from
                src_cell.line = displaced
                self.owner[id(displaced)] = src_cell
            return
        if self.qline(sector, line) is self.qline(sector, cell.line):
            return
        if not sector.guard:
            raise CutGraphRefusal(
                f"the port {cell.label!r} receives two deliveries without a "
                f"sector to distinguish them (a linearity failure)")
        self.swap_places(line, cell.line, sector)

    # ---- values and types ---------------------------------------------------
    def value_from_lines(self, ty, lines: List[Line]) -> Value:
        if isinstance(ty, Unit):
            return UnitV()
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return PairV(self.value_from_lines(ty.left, lines[:wl]),
                         self.value_from_lines(ty.right, lines[wl:]))
        if isinstance(ty, Arrow):
            wd = width(ty.dom)
            return Fun(dom_port=self.port_from_lines(ty.dom, lines[:wd]),
                       result=self.value_from_lines(ty.cod, lines[wd:]),
                       ty=ty, label="abstract")
        return Data(lines)

    def port_from_lines(self, ty, lines: List[Line]):
        """An abstract function's domain port over its bundle lines: a data
        leaf is cells neutral on the lines; an arrow in the domain reverses
        polarity -- its dom is a question the head supplies, its cod the
        answer port."""
        if isinstance(ty, Unit):
            return PortLeaf([])
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return PortPair(self.port_from_lines(ty.left, lines[:wl]),
                            self.port_from_lines(ty.right, lines[wl:]))
        if isinstance(ty, Arrow):
            wd = width(ty.dom)
            return PortArrow(self.value_from_lines(ty.dom, lines[:wd]),
                             self.port_from_lines(ty.cod, lines[wd:]))
        cells = [Cell(l, label=l.label) for l in lines]
        for l, c in zip(lines, cells):
            if l.kind == "input":
                self.root_cells.append((l, c))
            self.owner[id(l)] = c
        self.all_cells.extend(cells)
        return PortLeaf(cells)

    def port_from_cells(self, ty, cells):
        if isinstance(ty, Unit):
            return PortLeaf([])
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return PortPair(self.port_from_cells(ty.left, cells[:wl]),
                            self.port_from_cells(ty.right, cells[wl:]))
        if isinstance(ty, Arrow):
            raise CutGraphRefusal("a higher-order question is not a first-order P")
        return PortLeaf(cells)

    def lines_of(self, v: Value, sector: Sector) -> List[Line]:
        """The ordered logical lines of a value; a function is materialized on
        its public carrier [dom | cod]."""
        if isinstance(v, Data):
            return list(v.lines)
        if isinstance(v, UnitV):
            return []
        if isinstance(v, PairV):
            return self.lines_of(v.fst, sector) + self.lines_of(v.snd, sector)
        if isinstance(v, Promise):
            if v.value is not None:
                return self.lines_of(v.value, sector)
            phs = [self.placeholder(f"{v.label}[{i}]") for i in range(width(v.ty))]

            def on_settle(val, phs=phs, sec=sector):
                for ph, r in zip(phs, self.lines_of(val, sec)):
                    self.bind_placeholder(ph, r, sec)
            v.waiting.append(on_settle)
            return phs
        if isinstance(v, Fun):
            return self.materialize(v, sector)
        raise CutGraphRefusal(f"no lines for {type(v).__name__}")

    def export(self, v: Value, sector: Sector, inputs: List[Line]) -> List[Line]:
        """The program's result on the public carrier, in type order. A
        returned function occupies [dom | cod]: its dom lines are open inputs
        (placeholders -- a closure's body runs on them; one the body delivers
        into a port is identified with the port's own line, one left open is
        a fresh qubit), then its result follows; a dom line that reaches the
        result (the body acted in place) shows a spare line instead -- the
        eager lambda's layout rule."""
        if isinstance(v, PairV):
            return self.export(v.fst, sector, inputs) + self.export(v.snd, sector, inputs)
        if isinstance(v, Promise) and v.value is not None:
            return self.export(v.value, sector, inputs)
        if isinstance(v, Fun):
            if v.closure is not None or v.call is not None:
                dom_ty = v.ty.dom
                phs = [self.placeholder(f"carrier:{v.label}[{i}]") for i in range(width(dom_ty))]
                arg = self.value_from_lines(dom_ty, phs)
                res = self.apply(v, arg, sector)
                shown = self.lines_of(arg, sector)
            else:
                shown = self.port_lines(v.dom_port, sector)
                res = v.result
            res_lines = self.export(res, sector, inputs)
            taken = {id(self.qline(sector, l)) for l in res_lines}
            dom_out = []
            for l in shown:
                if id(self.qline(sector, l)) in taken:
                    dom_out.append(self.fresh(f"spare:{v.label}"))
                else:
                    dom_out.append(l)
                    taken.add(id(self.qline(sector, l)))
            return dom_out + res_lines
        return self.lines_of(v, sector)

    def materialize(self, f: Fun, sector: Sector) -> List[Line]:
        """A function as a value on its public carrier [dom | cod]: fresh dom
        lines, the body run on them, then the result's lines. The carrier's
        positions are distinct qubits: a dom position whose line reaches the
        result (the body acted in place) shows a spare fresh line instead --
        the eager lambda's layout rule."""
        if f.closure is not None or f.call is not None:
            dom_ty = f.ty.dom
            # open inputs: a dom line the body delivers into a port keeps that
            # port's qubit; one left open becomes a fresh carrier qubit
            phs = [self.placeholder(f"carrier:{f.label}[{i}]") for i in range(width(dom_ty))]
            arg = self.value_from_lines(dom_ty, phs)
            res = self.apply(f, arg, sector)
            res_lines = self.lines_of(res, sector)
            # the carrier's dom part is the argument's bundle as the body left
            # it: a port the body delivered into shows the delivered line
            dom_lines = self.lines_of(arg, sector)
        else:
            dom_lines = self.port_lines(f.dom_port, sector)
            res_lines = self.lines_of(f.result, sector)
        taken = {id(self.qline(sector, l)) for l in res_lines}
        dom_out = []
        for l in dom_lines:
            if id(self.qline(sector, l)) in taken:
                dom_out.append(self.fresh(f"spare:{f.label}"))
            else:
                dom_out.append(l)
                taken.add(id(self.qline(sector, l)))
        return dom_out + res_lines

    def port_lines(self, port, sector) -> List[Line]:
        if isinstance(port, PortLeaf):
            out = []
            for c in port.cells:
                if isinstance(c, PlaceholderCell):
                    out.append(c.ph)
                else:
                    out.append(c.line if c.line is not None else c.neutral)
            return out
        if isinstance(port, PortPair):
            return self.port_lines(port.left, sector) + self.port_lines(port.right, sector)
        return self.lines_of(port.question, sector) + self.port_lines(port.answer, sector)

    def port_width(self, port) -> int:
        if isinstance(port, PortLeaf):
            return len(port.cells)
        if isinstance(port, PortPair):
            return self.port_width(port.left) + self.port_width(port.right)
        return len(self.lines_of(port.question, Sector())) + self.port_width(port.answer)

    def split(self, v: Value, ty_x, ty_y, sector) -> Tuple[Value, Value]:
        if isinstance(v, PairV):
            return v.fst, v.snd
        if isinstance(v, Promise) and v.value is not None:
            return self.split(v.value, ty_x, ty_y, sector)
        lines = self.lines_of(v, sector)
        wx = width(ty_x)
        return (self.value_from_lines(ty_x, lines[:wx]),
                self.value_from_lines(ty_y, lines[wx:]))

    # ---- connection and application -------------------------------------------
    def connect(self, v: Value, port, sector: Sector):
        if isinstance(port, PortLeaf):
            lines = self.lines_of(v, sector)
            if len(lines) != len(port.cells):
                raise CutGraphRefusal("connection: width mismatch at a leaf")
            for l, c in zip(lines, port.cells):
                self.deliver(l, c, sector)
            return
        if isinstance(port, PortPair):
            if isinstance(v, PairV):
                self.connect(v.fst, port.left, sector)
                self.connect(v.snd, port.right, sector)
                return
            if isinstance(v, Promise) and v.value is not None:
                self.connect(v.value, port, sector)
                return
            lines = self.lines_of(v, sector)
            nl = self.port_width(port.left)
            self.connect(Data(lines[:nl]), port.left, sector)
            self.connect(Data(lines[nl:]), port.right, sector)
            return
        if isinstance(port, PortArrow):
            ans = self.apply(v, port.question, sector)
            self.connect(ans, port.answer, sector)
            return
        raise CutGraphRefusal("unknown port")

    def apply(self, f: Value, arg: Value, sector: Sector) -> Value:
        if isinstance(f, Promise):
            if f.value is not None:
                return self.apply(f.value, arg, sector)
            cod = f.ty.cod
            res_phs = [self.placeholder(f"{f.label}.res[{i}]") for i in range(width(cod))]

            def on_settle(val, arg=arg, res_phs=res_phs, sec=sector):
                res = self.apply(val, arg, sec)
                for ph, r in zip(res_phs, self.lines_of(res, sec)):
                    self.bind_placeholder(ph, r, sec)
            f.waiting.append(on_settle)
            return self.value_from_lines(cod, res_phs)
        if not isinstance(f, Fun):
            raise CutGraphRefusal(f"application of a non-function {type(f).__name__}")
        if f.call is not None:
            prov, b_ty, k_ty, prom = f.call
            res = self.apply(prov, arg, sector)
            b, k = self.split(res, b_ty, k_ty, sector)
            self.settle_in(prom, k, sector)
            return b
        if f.closure is not None:
            lam, env = f.closure
            env2 = dict(env)
            env2[lam.name] = arg
            return self.lower_value(lam.body, env2, sector)
        self.connect(arg, f.dom_port, sector)
        return f.result

    def settle_in(self, prom: Promise, value: Value, sector: Sector):
        """An extra settles where its call ran: in a coherent sector, the
        settlement is the sector's and the case exit joins the sectors'
        values into one (transported to common lines) before the promise is
        settled for the enclosing scope."""
        if not sector.guard:
            prom.settle(value)
        else:
            sector.settled.append((prom, value))

    # ---- morphisms ---------------------------------------------------------
    def morph(self, m, v: Value, sector: Sector) -> Value:
        if isinstance(m, Id):
            return v
        if isinstance(m, GlobalPhase):
            self.emit(("phase", float(m.theta)), [], sector)
            return v
        if isinstance(m, Seq):
            return self.morph(m.g, self.morph(m.f, v, sector), sector)
        if isinstance(m, LetPair) and isinstance(m.pair, Id):
            raise CutGraphRefusal("a morphism-shaped let outside a coherent arm")
        from compile.to_pytket import _gate_shape
        gs = _gate_shape(m)
        lines = self.lines_of(v, sector)
        if gs is not None:
            op, wires = gs
            self.emit(("gate", op, ()), [lines[w] for w in wires], sector)
            return self.value_from_lines(type_of(m)[1], lines)
        return self.leaf_block(m, lines, sector)

    def leaf_block(self, m, lines: List[Line], sector: Sector) -> Value:
        """A first-order morphism compiled by the existing emitter; its gates
        are imported on the block's lines and its routing relabels them."""
        from compile.to_pytket import compile as _compile, _free_names
        if _free_names(m):
            raise CutGraphRefusal(
                f"a morphism with free variables ({type(m).__name__}) is not a leaf block")
        dom, cod = type_of(m)
        if width(dom) != len(lines):
            raise CutGraphRefusal(
                f"leaf {type(m).__name__}: {len(lines)} lines for a {width(dom)}-wide domain")
        sub = self._leaf_cache.get(id(m))
        if sub is None:
            sub = _compile(m, materialize=False)
            self._leaf_cache[id(m)] = sub
        n = sub.circuit.n_qubits
        block = list(lines) + [self.fresh(f"leaf:{type(m).__name__}[{i}]")
                               for i in range(n - len(lines))]
        for cmd in sub.circuit.get_commands():
            qs = [q.index[0] for q in cmd.qubits]
            self.emit(("op", cmd.op), [block[q] for q in qs], sector)
        if abs(float(sub.circuit.phase)) > 1e-12:
            self.emit(("phase", float(sub.circuit.phase) * math.pi), [], sector)
        out = [block[q] for q in sub.perm.new_to_old]
        return self.value_from_lines(cod, out[:width(cod)])

    # ---- source constructors ----------------------------------------------
    def lower_value(self, t, env: dict, sector: Sector) -> Value:
        if isinstance(t, (Var, FunVar)):
            if t.name not in env:
                raise CutGraphRefusal(f"unbound variable {t.name!r}")
            return env[t.name]
        if isinstance(t, Pair):
            return PairV(self.lower_value(t.fst, env, sector),
                         self.lower_value(t.snd, env, sector))
        if isinstance(t, LetPair):
            v = self.lower_value(t.pair, env, sector)
            vx, vy = self.split(v, t.ty_x, t.ty_y, sector)
            env2 = dict(env)
            env2[t.x], env2[t.y] = vx, vy
            return self.lower_value(t.body, env2, sector)
        if isinstance(t, Lam):
            return Fun(closure=(t, dict(env)), ty=Arrow(t.dom, t.cod), label=t.name)
        if isinstance(t, Apply):
            f = self.lower_value(t.f, env, sector)
            a = self.lower_value(t.arg, env, sector)
            return self.apply(f, a, sector)
        if isinstance(t, Capture):
            return self.lower_capture(t, env, sector)
        if isinstance(t, HandleFamily):
            return self.lower_family(t, env, sector)
        if isinstance(t, Seq):
            chain = _seq_chain(t)
            if len(chain) == 4 and isinstance(chain[1], DistR) \
                    and isinstance(chain[2], PlusMap) and isinstance(chain[3], UndistL):
                return self.lower_case(chain, env, sector)
            v = self.lower_value(t.f, env, sector)
            return self.morph(t.g, v, sector)
        if isinstance(t, Id) and isinstance(t.ty, Unit):
            return UnitV()
        dom, _cod = type_of(t)
        if isinstance(dom, Unit):
            return self.morph(t, UnitV(), sector)
        if self.root_input is not None:
            # a morphism of the program's domain consumes the input value
            inp, self.root_input = self.root_input, None
            return self.morph(t, inp, sector)
        raise CutGraphRefusal(f"{type(t).__name__} is not a value term here: {str(t)[:160]}")

    def lower_capture(self, t: Capture, env, sector) -> Value:
        """d(X) for X : (P -o Q) -o R: X is applied to the hole, a function
        whose dom cells receive the question and whose cod placeholders are
        the continuation's input; the result is (P, Q -o R). X may be a lambda
        or any term of that type (an abstract function: the connection then
        delivers the hole's answer into X's answer port)."""
        X = self.lower_value(t.term, env, sector)
        label = t.term.name if isinstance(t.term, Lam) else "hole"
        cells = [Cell(None, label=f"{label}.q[{i}]") for i in range(width(t.p))]
        cod_phs = [self.placeholder(f"{label}.a[{i}]") for i in range(width(t.q))]
        hole = Fun(dom_port=self.port_from_cells(t.p, cells),
                   result=self.value_from_lines(t.q, cod_phs), ty=Arrow(t.p, t.q),
                   label=f"hole {label}")
        r = self.apply(X, hole, sector)
        if any(c.line is None for c in cells):
            raise CutGraphRefusal(
                f"Capture: the captured computation never applies its hole "
                f"(no question delivered)")
        p_val = self.value_from_lines(t.p, [c.line for c in cells])
        k = Fun(dom_port=self.sink_for(hole.result, sector), result=r,
                ty=Arrow(t.q, t.r), label=f"continuation {label}")
        return PairV(p_val, k)

    def sink_for(self, v: Value, sector) -> object:
        """The port tree through which the continuation's argument supplies
        the hole's answer: a data answer binds its placeholders; a callable
        answer (the hole returned a function, used inside the body) is a
        function-shaped sink -- the argument function is applied to the
        question the body delivered and its answer binds the placeholders."""
        if isinstance(v, Data):
            return PortLeaf([PlaceholderCell(l) for l in v.lines])
        if isinstance(v, UnitV):
            return PortLeaf([])
        if isinstance(v, PairV):
            return PortPair(self.sink_for(v.fst, sector), self.sink_for(v.snd, sector))
        if isinstance(v, Fun) and v.dom_port is not None:
            q_lines = self.port_lines(v.dom_port, sector)
            return PortArrow(Data(q_lines), self.sink_for(v.result, sector))
        raise CutGraphRefusal("a continuation's input of this shape is not supported")

    def lower_family(self, t: HandleFamily, env, sector) -> Value:
        ifaces, promises = [], []
        for i, (u, a_ty, b_ty, k_ty) in enumerate(zip(t.providers, t.a_tys, t.b_tys, t.k_tys)):
            prov = self.lower_value(u, env, sector)
            prom = Promise(k_ty, label=f"K_{i}")
            promises.append(prom)
            ifaces.append(Fun(call=(prov, b_ty, k_ty, prom), ty=Arrow(a_ty, b_ty),
                              label=f"interface {i}"))
        client = self.lower_value(t.client, env, sector)
        # the interface tuple and the extras tree follow the declared shapes
        # (the descriptor's association), not a fixed comb
        f_shape = t.client.dom if isinstance(t.client, Lam) else type_of(t.client)[1].dom
        c_val = self.apply(client, _shape_tree(f_shape, ifaces), sector)
        k_shape = type_of(t)[1].right
        return PairV(c_val, _shape_tree(k_shape, promises))

    # ---- coherent case -------------------------------------------------------
    def lower_case(self, chain, env, sector) -> Value:
        head, dist, pm, und = chain
        v = self.lower_value(head, env, sector)
        ctx_v, tag_v = self.split(v, dist.a, Plus(dist.b, dist.c), sector)
        tag_lines = self.lines_of(tag_v, sector)
        if len(tag_lines) != 1 or not (isinstance(dist.b, Unit) and isinstance(dist.c, Unit)):
            raise CutGraphRefusal(
                "coherent case: the reference lowering handles a Source case "
                "over a boolean sum with unit payloads (named refusal otherwise)")
        tag = tag_lines[0]
        results, sectors = [], []
        for bit, arm in enumerate((pm.left, pm.right)):
            sec = Sector(sector.guard + ((tag, bit),), parent=sector)
            r = self.lower_arm(arm, PairV(ctx_v, UnitV()), env, sec)
            results.append(r)
            sectors.append(sec)
        joined = self.join(results, sectors, und.c)
        # calls settled inside the alternatives: one value for the enclosing
        # scope, joined like the result (a call settled in one alternative and
        # still owed in the other has no single settlement: named refusal)
        proms = []
        for sec in sectors:
            for prom, _v in sec.settled:
                if prom not in proms:
                    proms.append(prom)
        for prom in proms:
            vals = []
            for sec in sectors:
                mine = [v for pr, v in sec.settled if pr is prom]
                if len(mine) != 1:
                    raise CutGraphRefusal(
                        f"coherent case: the extra {prom.label} is settled in one "
                        f"alternative and not in the other (named refusal)")
                vals.append(mine[0])
            self.settle_in(prom, self.join(vals, sectors, prom.ty), sector)
        return PairV(Data([tag]), joined)

    def lower_arm(self, arm, inp: Value, env, sec: Sector) -> Value:
        """A Source alternative: `let (ctx, payload) = <input> in (payload, body)`."""
        if isinstance(arm, LetPair) and isinstance(arm.pair, Id):
            vx, vy = self.split(inp, arm.ty_x, arm.ty_y, sec)
            env2 = dict(env)
            env2[arm.x], env2[arm.y] = vx, vy
            r = self.lower_value(arm.body, env2, sec)
        elif isinstance(arm, Lam):
            env2 = dict(env)
            env2[arm.name] = inp
            r = self.lower_value(arm.body, env2, sec)
        else:
            r = self.morph(arm, inp, sec)
        # drop the unit payload the alternative returns first
        if isinstance(r, PairV) and isinstance(r.fst, UnitV):
            return r.snd
        if isinstance(r, PairV) and isinstance(r.fst, Data) and not r.fst.lines:
            return r.snd
        return r

    def join(self, results, sectors, c_ty) -> Value:
        r0, s0 = results[0], sectors[0]
        flat0 = self.flatten(r0, s0)
        for r, s in zip(results[1:], sectors[1:]):
            flat = self.flatten(r, s)
            if len(flat) != len(flat0):
                raise CutGraphRefusal(
                    "coherent case: the alternatives' results have different shapes")
            for (k0, a0), (k1, a1) in zip(flat0, flat):
                if k0 != k1:
                    raise CutGraphRefusal(
                        "coherent case: the alternatives' results have different shapes")
                if k0 == "line":
                    self.transport(a1, a0, s, s0)
                else:
                    if not self.same_graph(a0, a1):
                        raise CutGraphRefusal(
                            "coherent case: the alternatives return different functions "
                            "for one component; a sector-dependent function cannot "
                            "leave the block (named refusal)")
                    for la, lb in zip(self.captured_lines(a1, s), self.captured_lines(a0, s0)):
                        self.transport(la, lb, s, s0)
        return r0

    def transport(self, src: Line, dst: Line, sec: Sector, s0: Sector):
        """In sector `sec`, the line `src` must end on the qubit where `dst`
        sits in the first sector: a controlled SWAP under `sec`'s tag words."""
        p_src = self.qline(sec, src)
        p_dst = self.qline(s0, dst)
        if p_src is p_dst:
            return
        holder = None
        for l, p in sec.view.items():
            if self.resolve(p) is p_dst:
                holder = l
                break
        if holder is None and self.qline(sec, dst) is p_dst:
            holder = dst
        guard = [(self.qline(sec, t), b) for t, b in sec.guard]
        cmd = Command(("swap",), [p_src, p_dst], guard)
        self._record(cmd, [p_src, p_dst] + [t for t, _b in guard if t not in (p_src, p_dst)])
        sec.view[src] = p_dst
        if holder is not None:
            sec.view[holder] = p_src

    def flatten(self, v, sec):
        if isinstance(v, Data):
            return [("line", l) for l in v.lines]
        if isinstance(v, UnitV):
            return []
        if isinstance(v, PairV):
            return self.flatten(v.fst, sec) + self.flatten(v.snd, sec)
        if isinstance(v, Promise):
            if v.value is not None:
                return self.flatten(v.value, sec)
            return [("line", l) for l in self.lines_of(v, sec)]
        if isinstance(v, Fun):
            return [("fun", v)]
        raise CutGraphRefusal(f"cannot flatten {type(v).__name__}")

    def same_graph(self, f0: Fun, f1: Fun) -> bool:
        """the same open graph in both sectors: the same closure term over
        the same captured functions (captured data may vary and is
        transported), or the same open function / interface"""
        if f0 is f1:
            return True
        if f0.closure is not None and f1.closure is not None:
            lam0, env0 = f0.closure
            lam1, env1 = f1.closure
            if not (lam0 is lam1 or lam0 == lam1):
                return False
            from compile.to_pytket import _free_names
            for nm in _free_names(lam0):
                a, b = env0.get(nm), env1.get(nm)
                if isinstance(a, Fun) or isinstance(b, Fun):
                    if not (isinstance(a, Fun) and isinstance(b, Fun) and self.same_graph(a, b)):
                        return False
            return True
        if f0.call is not None and f1.call is not None:
            return f0.call[0] is f1.call[0] or (
                isinstance(f0.call[0], Fun) and isinstance(f1.call[0], Fun)
                and self.same_graph(f0.call[0], f1.call[0]))
        return False

    def captured_lines(self, f: Fun, sec):
        """the DATA lines a closure captures (a captured function is compared
        as a graph by same_graph, never materialized here)"""
        if f.closure is None:
            return []
        from compile.to_pytket import _free_names
        lam, env = f.closure
        out = []
        for nm in sorted(_free_names(lam)):
            if nm in env:
                out.extend(self.data_lines(env[nm], sec))
        return out

    def data_lines(self, v, sec):
        if isinstance(v, Data):
            return list(v.lines)
        if isinstance(v, PairV):
            return self.data_lines(v.fst, sec) + self.data_lines(v.snd, sec)
        if isinstance(v, Promise) and v.value is not None:
            return self.data_lines(v.value, sec)
        return []

    # ---- scheduling and emission ------------------------------------------
    def expand(self, ln: Line, out: list, chains: dict, supplies: list, seen: set,
               *, unconditional_only=False):
        """A qubit's event sequence: its commands in recording order; a
        placeholder bound to it contributes its own sequence at the point of
        the binding (chain), and every later supply of that placeholder from
        another sector is a marker: the supplying sector's commands recorded
        on this qubit between the binding and the marker prepare the data the
        chain then acts on."""
        if id(ln) in seen:
            raise CutGraphRefusal("causal schedule: a line's chain is cyclic")
        seen.add(id(ln))
        for item in ln.timeline:
            if isinstance(item, Command):
                out.append(item)
            elif item[0] == "bind":
                ph = item[1]
                if unconditional_only and ph.binding_guard:
                    continue
                start = len(out)
                self.expand(ph, out, chains, supplies, seen,
                            unconditional_only=unconditional_only)
                chains[id(ph)] = (start, len(out))
            elif item[0] == "supply":
                ph, guard = item[1], item[2]
                if len(item) > 3:
                    out.append(item[3])          # the transport itself
                supplies.append((id(ph), tuple(guard), len(out)))

    @staticmethod
    def compatible(g1, g2) -> bool:
        """two guards can hold together (no tag word differs)"""
        d1, d2 = dict((id(t), b) for t, b in g1), dict((id(t), b) for t, b in g2)
        return all(d2.get(k, b) == b for k, b in d1.items())

    @staticmethod
    def within(g_cmd, g_sector) -> bool:
        """the command's sector lies within the given sector"""
        d = dict((id(t), b) for t, b in g_cmd)
        return all(d.get(id(t)) == b for t, b in g_sector)

    def _command_dependencies(self, roots: List[Line], *, unconditional_only=False):
        succ: Dict[int, set] = {
            cmd.seq: set() for cmd in self.commands if not unconditional_only or not cmd.guard
        }
        for r in roots:
            seq, chains, supplies = [], {}, []
            self.expand(r, seq, chains, supplies, set(), unconditional_only=unconditional_only)
            if unconditional_only:
                # Adjacent unconditional events give the full transitive
                # order on this chain. A repeated event is a self-loop.
                order = [cmd.seq for cmd in seq if not cmd.guard]
                for a, b in zip(order, order[1:]):
                    succ[a].add(b)
                continue
            edges = set()
            for a in range(len(seq)):
                for b in range(a + 1, len(seq)):
                    if self.compatible(seq[a].guard, seq[b].guard):
                        edges.add((a, b))
            for ph_id, guard, idx in supplies:
                if ph_id not in chains:
                    continue
                start, end = chains[ph_id]
                for k in range(end, idx):
                    c = seq[k]
                    if self.within(c.guard, guard):
                        # the supplying sector's preparation precedes the chain
                        for m in range(start, end):
                            edges.discard((m, k))
                            edges.add((k, m))
            for a, b in edges:
                succ[seq[a].seq].add(seq[b].seq)
        return succ

    def _sort_commands(self, succ: Dict[int, set]) -> List[int]:
        indeg = dict.fromkeys(succ, 0)
        for a, bs in succ.items():
            for b in bs:
                indeg[b] += 1
        ready = [seq for seq in succ if indeg[seq] == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            a = heapq.heappop(ready)
            order.append(a)
            for b in sorted(succ[a]):
                indeg[b] -= 1
                if indeg[b] == 0:
                    heapq.heappush(ready, b)
        if len(order) != len(succ):
            # After the topological sort stalls, each remaining node has a
            # remaining predecessor. Following predecessors yields a cycle.
            remaining = {seq for seq, degree in indeg.items() if degree}
            predecessor = {
                b: a for a in sorted(remaining) for b in succ[a] if b in remaining
            }
            path, at = [], {}
            seq = min(remaining)
            while seq not in at:
                at[seq] = len(path)
                path.append(seq)
                seq = predecessor[seq]
            cycle = [seq] + list(reversed(path[at[seq]:]))
            witness = " -> ".join(f"command {seq}" for seq in cycle)
            raise CutGraphRefusal(
                "causal schedule: the connected commands have no gate order "
                f"(a cyclic dependency through the continuation ports): {witness}"
            )
        return order

    def schedule(self, roots: List[Line]) -> List[Command]:
        order = self._sort_commands(self._command_dependencies(roots))
        return self.hoist_common([self.commands[seq] for seq in order])

    def hoist_common(self, order: List[Command]) -> List[Command]:
        """Shared-call hoisting (an optimization the architecture permits):
        two identical commands on the same qubits under tag words that differ
        only in the last bit are one command under the common guard -- the
        same connections, order and phase, drawn once -- provided the later
        one can be moved up to the earlier: every command between them that
        touches those qubits (or the tag) lies in a sector disjoint from the
        later one's, and so commutes with it. The pairing is greedy in
        schedule order (a peephole, not an optimal alignment)."""
        def key(c):
            return (c.op[0], c.op[1] if len(c.op) > 1 else None,
                    tuple(c.op[2]) if c.op[0] == "gate" else None,
                    tuple(id(q) for q in c.phys))

        def same_guard(g1, g2):
            return len(g1) == len(g2) and all(x[0] is y[0] and x[1] == y[1] for x, y in zip(g1, g2))
        changed = True
        while changed:
            changed = False
            for i, c in enumerate(order):
                if not c.guard:
                    continue
                t, b = c.guard[-1]
                partner = list(c.guard[:-1]) + [(t, 1 - b)]
                touched = set(id(q) for q in c.phys) | set(id(t2) for t2, _b in c.guard)
                for j in range(i + 1, len(order)):
                    d = order[j]
                    if key(d) == key(c) and same_guard(d.guard, partner):
                        order[i] = Command(c.op, list(c.phys), list(c.guard[:-1]), c.seq)
                        del order[j]
                        changed = True
                        break
                    if (set(id(q) for q in d.phys) | set(id(t2) for t2, _b in d.guard)) & touched \
                            and self.compatible(d.guard, partner):
                        break
                if changed:
                    break
        return order


def _left_tensor(vals):
    acc = vals[0]
    for v in vals[1:]:
        acc = PairV(acc, v)
    return acc


def _arrow_leaves(ty):
    if isinstance(ty, Ten):
        return _arrow_leaves(ty.left) + _arrow_leaves(ty.right)
    return 1


def _shape_tree(ty, vals):
    """`vals` (one per leaf of `ty`, in order) assembled with `ty`'s tensor
    association."""
    if isinstance(ty, Ten):
        nl = _arrow_leaves(ty.left)
        return PairV(_shape_tree(ty.left, vals[:nl]), _shape_tree(ty.right, vals[nl:]))
    assert len(vals) == 1
    return vals[0]


def _seq_chain(t):
    if isinstance(t, Seq):
        return _seq_chain(t.f) + _seq_chain(t.g)
    return [t]


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def compile_cutgraph(term, *, materialize=False, explain=False):
    """Lower a closed program through the typed cut graph and emit it."""
    from pytket.circuit import Circuit, OpType, Op, QControlBox
    from compile.to_pytket import Compiled
    from backends.materialize import swaps_for_perm, apply_swaps

    low = Lowering(explain=explain)
    root = Sector()
    dom_ty, out_ty = type_of(term)
    if isinstance(term, Lam):
        # boundary exposure: a curried spine of lambdas at the root exposes
        # every binder on the public carrier in order ([dom_1 | dom_2 | ... |
        # cod]); the innermost body is the program
        inputs, env, body = [], {}, term
        while isinstance(body, Lam):
            lines = [low.new_line("input", f"in[{len(inputs) + i}]") for i in range(width(body.dom))]
            inputs.extend(lines)
            env[body.name] = low.value_from_lines(body.dom, lines)
            out_ty = body.cod
            body = body.body
        result = low.lower_value(body, env, root)
    else:
        # a morphism-shaped program: its domain is the input value, which
        # `Id(dom)` and any morphism of that domain inside the term consume
        inputs = [low.new_line("input", f"in[{i}]") for i in range(width(dom_ty))]
        low.root_input = low.value_from_lines(dom_ty, inputs) if not isinstance(dom_ty, Unit) else None
        result = low.lower_value(term, {}, root)
    res_lines = low.export(result, root, inputs)
    n_in = len(inputs)
    # An open input left in a port (a continuation's input never supplied
    # by data, exported with the function that owns it) IS the port's own
    # qubit: the environment's answer arrives there (the public carrier
    # convention for an exported continuation).
    taken_neutral = set()
    for cell in low.all_cells:
        if cell.line is None:
            continue
        ln = low.resolve(cell.line)
        nq = low.resolve(cell.neutral) if cell.neutral is not None else None
        if ln.kind == "placeholder" and nq is not None and nq.kind != "placeholder" \
                and id(nq) not in taken_neutral:
            low._bind_line(ln, nq)
            taken_neutral.add(id(nq))
    if len(res_lines) != width(out_ty):
        raise CutGraphRefusal(
            f"the result has {len(res_lines)} lines for a {width(out_ty)}-wide type")
    res_q = [low.qline(root, l) for l in res_lines]
    if len(set(map(id, res_q))) != len(res_q):
        raise CutGraphRefusal("the result places one qubit twice")

    # qubits: the root inputs in order, then every other line a command or
    # the result reaches, in order of creation
    reached = set()
    for ln in res_q:
        reached.add(id(ln))
    for c in low.commands:
        for ln in c.phys:
            reached.add(id(low.resolve(ln)))
        for t, _b in c.guard:
            reached.add(id(low.resolve(t)))
    used = [low.resolve(ln) for ln in inputs]
    seen = set(map(id, used))
    for ln in low.lines:
        r = low.resolve(ln)
        if id(r) in reached and id(r) not in seen:
            seen.add(id(r))
            used.append(r)
    n_out = len(res_q)
    root_is_lam = isinstance(term, Lam)
    # a closed lambda root is laid out on the public carrier [dom | cod]; a
    # morphism-shaped root (a term with a domain, compiled in place as the
    # ordinary emitter does) keeps its register at max(width in, width out)
    # with the result at the front
    if root_is_lam:
        n = max(len(used), n_in + n_out)
    else:
        n = max(len(used), n_in, n_out)
    for i, ln in enumerate(used):
        ln.qubit = i
    circ = Circuit(n)

    def qidx(ln):
        return low.resolve(ln).qubit

    native1 = {OpType.X: OpType.CX, OpType.Z: OpType.CZ, OpType.H: OpType.CH,
               OpType.Y: OpType.CY, OpType.SWAP: OpType.CSWAP, OpType.CX: OpType.CCX,
               OpType.Rz: OpType.CRz, OpType.U1: OpType.CU1, OpType.Ry: OpType.CRy,
               OpType.Rx: OpType.CRx, OpType.S: OpType.CS, OpType.Sdg: OpType.CSdg}
    for cmd in low.schedule(used):
        qs = [qidx(l) for l in cmd.phys]
        ctrls = [(qidx(t), b) for t, b in cmd.guard]
        zeros = [q for q, b in ctrls if b == 0]
        for q in zeros:
            circ.X(q)
        kind = cmd.op[0]
        if kind == "phase":
            theta = cmd.op[1]
            if not ctrls:
                circ.add_phase(theta / math.pi)
            else:
                tq = [q for q, _b in ctrls]
                if len(tq) == 1:
                    circ.add_gate(OpType.U1, [theta / math.pi], [tq[0]])
                elif len(tq) == 2:
                    circ.add_gate(OpType.CU1, [theta / math.pi], tq)
                else:
                    circ.add_qcontrolbox(QControlBox(Op.create(OpType.U1, [theta / math.pi]),
                                                     len(tq) - 1), tq)
        else:
            if kind == "gate":
                op = Op.create(cmd.op[1], list(cmd.op[2]))
            elif kind == "swap":
                op = Op.create(OpType.SWAP)
            else:
                op = cmd.op[1]
            cq = [q for q, _b in ctrls]
            if not ctrls:
                circ.add_gate(op, qs)
            elif len(ctrls) == 1 and op.type in native1 and not op.params:
                circ.add_gate(native1[op.type], cq + qs)
            elif len(ctrls) == 1 and op.type in native1 and op.params:
                circ.add_gate(native1[op.type], list(op.params), cq + qs)
            elif len(ctrls) == 2 and op.type == OpType.X:
                circ.add_gate(OpType.CCX, cq + qs)
            else:
                circ.add_qcontrolbox(QControlBox(op, len(ctrls)), cq + qs)
        for q in reversed(zeros):
            circ.X(q)

    # The public carrier layout: the result after the inputs' positions; an
    # input position that is a port cell of an abstract function shows the
    # line delivered into it (the environment reads the question there); the
    # remaining positions take the remaining qubits in ascending order.
    new_to_old = [None] * n
    placed = set()
    res_base = n_in if root_is_lam else 0
    # Layout: the result's lines at the result positions; a root port cell's
    # input position shows the line delivered into it, and when that line is
    # a root input, its own position shows the port's displaced line (the two
    # channels exchange places); every other position takes the remaining
    # qubits in ascending order.
    pos_of = {id(low.resolve(ln)): i for i, ln in enumerate(inputs)}

    def place(pos, q):
        if q is not None and q not in placed and new_to_old[pos] is None:
            new_to_old[pos] = q
            placed.add(q)
    for j, ln in enumerate(res_q):
        place(res_base + j, ln.qubit)
    for lnc, cell in (low.root_cells if root_is_lam else []):
        pos = pos_of.get(id(low.resolve(lnc)))
        if cell.line is None or pos is None:
            continue
        ln = low.resolve(cell.line)
        if cell.neutral is not None and ln is low.resolve(cell.neutral):
            continue
        place(pos, ln.qubit)
        if cell.neutral is not None and id(ln) in pos_of:
            place(pos_of[id(ln)], low.resolve(cell.neutral).qubit)
    rest = [q for q in range(n) if q not in placed]
    for pos in range(n):
        if new_to_old[pos] is None:
            new_to_old[pos] = rest.pop(0)
    p = WirePerm(n, new_to_old)
    if materialize:
        apply_swaps(circ, swaps_for_perm(p))
        p = perm_identity(n)
    from compile.frames import canonical_frame, with_spectators
    fin = canonical_frame(Unit())
    fout = canonical_frame(type_of(term)[1])
    if fin.n_qubits < n:
        fin = with_spectators(fin, n, residual_name="fn_layout", role="residual")
    if fout.n_qubits < n:
        fout = with_spectators(fout, n, residual_name="fn_layout", role="residual")
    log = low.log if explain else None
    return Compiled(circuit=circ, perm=p, log=log, input_frame=fin, output_frame=fout)
