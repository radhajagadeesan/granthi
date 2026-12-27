"""Typed-cut reference lowering for continuation-bearing programs.

Lowering the typed derivation builds a graph of *lines*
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
                    the continuation's input, R is the body's result.
                    Preserve concrete functions as code until the call site.
                    If the supplier is visited last, one discovery pass
                    collects its closed code for all such captures together.
                    No physical placement is reused between passes
  Handling family   an interface call runs its provider; the answer flows
                    back, the extra settles the family's K component (a
                    promise while the call is still owed by an escaping
                    value, settled when that value is applied)
  Coherent case     each arm is lowered over the same bindings under its own
                    tag word with a sector-local permutation of physical lines.
                    The exit joins the arms on one signed boundary. A function
                    is completed on a common argument and exported with the
                    corresponding open sink.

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
import contextlib
import math
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from compile.coordinates import locate
from compile.code_layout import OrderedCodes, same_ordered_codes, wire_codes
from lang.types import Q, Unit, Ten, Plus, Arrow, width, tag_width, payload_width, flatten_plus, has_arrow
from lang.terms import (
    Id, GlobalPhase, Seq, TenTerm, Pair, LetPair, Lam, Apply, Var, FunVar, Capture,
    TwistTen, AssocTenL, AssocTenR,
    HandleFamily, CasePar, PlusMap, NPlusMap, DistR, UndistL, WireIdentity,
)
from typing_.check import type_of
from lang.analysis import node_fact
from core.perm import WirePerm


class CutGraphRefusal(Exception):
    """A named refusal of the reference lowering (never a miscompile)."""


# --------------------------------------------------------------------------
# lines, cells, commands
# --------------------------------------------------------------------------

def _guard_word(guard):
    """Decision identity includes the occurrence even on a reused tag line."""
    return {(id(t), occ): bit for t, bit, occ in guard}


def _ordered_pairs(seq, reads):
    """Yield the same compatible incidence pairs as a per-chain scan.

    A set bit denotes an earlier *position*, not a command number. The
    supply pass can reverse an edge at just one incidence. Index a bounded
    window of earlier positions at a time so a rare tag late in a long
    chain never needs a chain-sized bitmap of its own.
    """
    words = [_guard_word(c.guard) for c in seq]
    window = 2048
    for start in range(0, len(seq), window):
        stop = min(start + window, len(seq))
        tested, readers, occurrences = {}, {}, {}
        prior = 0
        for b in range(start, len(seq)):
            cmd = id(seq[b])
            eligible = prior
            if reads[b]:
                shared = 0
                for occ in reads[b]:
                    shared |= readers.get(occ, 0)
                # Two reads of the same decision do not order each other.
                # A repeated command must still expose its self-loop.
                eligible &= ~shared | occurrences.get(cmd, 0)
            for key, bit in words[b].items():
                eligible &= ~tested.get((key, 1 - bit), 0)
                if not eligible:
                    break
            while eligible:
                pos = eligible.bit_length() - 1
                yield start + pos, b
                eligible ^= 1 << pos

            if b < stop:
                flag = 1 << (b - start)
                prior |= flag
                for item in words[b].items():
                    tested[item] = tested.get(item, 0) | flag
                for occ in reads[b]:
                    readers[occ] = readers.get(occ, 0) | flag
                if reads[b]:
                    occurrences[cmd] = occurrences.get(cmd, 0) | flag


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
    environment's own wire for that port); None for a hole. A port private to a capture is
    shared by nested decisions only up to its defining sector."""
    __slots__ = ("line", "neutral", "label", "local_to")

    def __init__(self, neutral, label="", *, local_to: Optional[Sector] = None):
        self.local_to = local_to
        self.line = neutral
        self.neutral = neutral
        self.label = label


class ExitInput(Cell):
    """A joined question imported by a later decision.

    Keep the alternatives' incoming lines distinct until that decision
    reaches the scope which owns the open question. Binding the first
    alternative immediately would alias distinct, still-open questions
    in the other alternatives.
    """
    __slots__ = ("port", "scope")

    def __init__(self, port, scope):
        super().__init__(None, port.label)
        self.port = port
        self.scope = scope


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
    guard: List[tuple]               # (tag qubit line, bit, decision occurrence)
    seq: int = 0
    merged: bool = False             # one command standing for two complementary occurrences


# --------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------

class Value:
    pass


@dataclass
class MatchedCut:
    """The one result of matching a producer face against a consumer face
    (the cut transport `Lowering.to_face`): the common register that holds
    both issued spans, the lines that now present the consumer's face, the
    producer's extra lines left at |0>, the chart on the whole register
    after the transport, and whether a basis permutation was drawn. Binding,
    emission and receipt publication consume this record; no caller places
    lines on its own."""
    src_frame: object
    dst_frame: object
    register: List["Line"]
    placed: List["Line"]
    leftover: List["Line"]
    face: object
    moved: bool
    physical: Tuple[Line, ...]
    sector: "Sector"


@dataclass(frozen=True)
class JoinedFace:
    """The common presentation issued at a guarded region's exit."""

    physical: Tuple[Line, ...]
    face: object
    sector: "Sector"


@dataclass(eq=False, frozen=True)
class FaceDemand:
    """An ordered view of open incidences and the consumer that fixed it."""

    frame: object
    lines: Tuple[Line, ...]
    owner: object


class Projection:
    """A component of a value whose chart is a JOINT chart that does not
    factor at this tensor: the parent's chart and the positions this
    component occupies in it. A fixed consumer cannot take it componentwise
    (named refusal); a flexible consumer adopts it; the joint chart is what
    the parent's face carries."""

    def __init__(self, parent, positions):
        self.parent = parent
        self.positions = tuple(positions)
        self.n_qubits = len(self.positions)
        w = parent.n_qubits
        seen, codes = set(), []
        for c in parent.codes:
            r = 0
            for j, pos in enumerate(self.positions):
                r |= ((c >> (w - 1 - pos)) & 1) << (self.n_qubits - 1 - j)
            if r not in seen:
                seen.add(r)
                codes.append(r)
        self.codes = tuple(codes)
        self.logical = None


class Data(Value):
    """Lines of a first-order value and the chart issued for them (the face
    a producer presents): a `Frame` over exactly these lines in their
    order, or None while the lines are still open (placeholders of a face
    whose chart is selected when it is supplied), or a `Projection` of a
    joint chart. A value introduced without a selection (a program input, a
    question delivered into a hole) is issued its type's canonical chart at
    that introduction, explicitly (`value_from_lines`); no consumer
    reconstructs a chart from a type."""

    def __init__(self, lines, frame=None):
        self.lines = list(lines)
        self.frame = frame


class PairV(Value):
    def __init__(self, fst, snd):
        self.fst, self.snd = fst, snd


class UnitV(Value):
    pass


class Fun(Value):
    """A function value: an open function (`dom_port` + `result`), a closure
    (`closure` = (Lam, captured env) plus any implicit input), or a family interface (`call` =
    (provider value, B type, K type, K promise)). A call runs the provider
    where it is applied -- in a coherent arm, under the arm's tag, so that an
    arm-dependent order of calls is honoured; identical guarded commands of
    complementary arms are merged afterwards (shared-call hoisting).
    A choice stores (decision word, value) alternatives, evaluated at
    the actual caller, including calls through a captured function."""

    def __init__(self, *, dom_port=None, result=None, closure=None, call=None, choice=None,
                 ty=None, label="", captured_input=None):
        self.dom_port, self.result = dom_port, result
        self.closure, self.call, self.choice = closure, call, choice
        self.captured_input = captured_input
        self.ty, self.label = ty, label


class Promise(Value):
    """The value a provider call settles (its extra). A consumer that needs it
    before the call runs takes placeholders, bound at settlement; an
    application of an unsettled callable extra is performed at settlement on
    placeholder results."""

    def __init__(self, ty, scope: "Sector", label=""):
        self.ty, self.scope, self.label = ty, scope, label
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
    """A consumer face at a data leaf: its cells, its logical type and its
    chart. A FIXED face (an abstract function's domain on the public
    carrier) requires the canonical chart of its type; a FLEXIBLE face (a
    hole's question, a continuation's or a promise's open input) adopts the
    chart of the producer that connects to it, and a fixed consumer the
    flexible face's lines were handed to before that is served by the
    alignment once the producer is known (`required`)."""

    def __init__(self, cells, ty=None, fixed=True):
        self.cells = list(cells)
        self.ty = ty
        self.fixed = fixed
        self.frame = None            # the chart adopted by a flexible face
        self.required = None         # (frame, lines): a fixed consumer downstream


class PortPair:
    def __init__(self, left, right):
        self.left, self.right = left, right


class PortArrow:
    """A function-shaped sink: the head supplies `question` (a value) and
    receives the operand's answer into `answer` (a port tree). `ty` is the
    arrow type of the operand the sink expects."""

    def __init__(self, question, answer, ty=None, *, captured=False):
        self.captured = captured
        self.question, self.answer = question, answer
        self.ty = ty


class Sector:
    """A coherent region: its tag words, and its view of which qubit each
    logical line sits on (a guarded transport exchanges two lines' places for
    this sector only)."""

    def __init__(self, guard=(), parent=None):
        # a guard element is (tag line, bit, decision occurrence): two cases
        # selecting on one physical line at different occurrences are two
        # decisions, never one sector (a two-element form means occurrence 0)
        self.parent = parent
        self.guard = tuple((g[0], g[1], g[2] if len(g) > 2 else 0) for g in guard)
        # Physical exchanges are authoritative. The sparse permutation is
        # indexed by current representatives and rebuilt if a cut binds a
        # placeholder. A child inherits the exchanges, never the mutable index.
        self.moves: List[Tuple[Line, Line]] = list(parent.moves) if parent is not None else []
        self._image: Dict[Line, Line] = {}
        self._origin: Dict[Line, Line] = {}
        self._indexed = 0
        self._epoch = 0
        # A supply can swap the incoming value onto an already occupied
        # physical port. The port then follows the supplier, while the
        # displaced value continues on the other wire.
        self.suppliers: Dict[Line, Line] = dict(parent.suppliers) if parent is not None else {}
        self.callbacks = {}           # closed functions delivered to a captured port
        self.settled: list = []       # (promise, value) settled inside this sector
        # this sector's contents of the port cells it delivered into (a cell
        # is one position of the public boundary; what sits there can differ
        # between the sectors until the case exit reconciles them)
        self.cells: Dict[int, Line] = dict(parent.cells) if parent is not None else {}
        self.touched: List["Cell"] = []

    def adopt_placement(self, arm: "Sector"):
        """All alternatives were aligned to this arm. Its exchanges
        also displaced any live lines outside the returned value.
        Preserve both the permutation and the suppliers that name it."""
        assert arm.parent is self
        self.moves.extend(arm.moves[len(self.moves):])
        self.suppliers.update(arm.suppliers)

    def placed(self, root: Line, resolve, epoch: int) -> Line:
        """Compose each exchange once between bindings, for all aliases."""
        if not self.moves:
            return root
        if self._epoch != epoch:
            self._image.clear()
            self._origin.clear()
            self._indexed = 0
            self._epoch = epoch
        while self._indexed < len(self.moves):
            left, right = self.moves[self._indexed]
            a, b = resolve(left), resolve(right)
            x, y = self._origin.get(a, a), self._origin.get(b, b)
            self._image[x], self._image[y] = b, a
            self._origin[a], self._origin[b] = y, x
            self._indexed += 1
        return self._image.get(root, root)


@dataclass
class CaseExit:
    """One decision's shared arguments, scoped to its own alternatives.

    A cell issued on a common argument is reconciled here and read back
    through the result's sink. Publishing that cell as another delivery
    to the parent would route the same incidence a second time.
    """
    sectors: List[Sector]
    arguments: set[Line] = field(default_factory=set)
    sinks: List[Tuple[Fun, Value]] = field(default_factory=list)


# --------------------------------------------------------------------------
# the lowering
# --------------------------------------------------------------------------

@node_fact
def _input_domain(t):
    """The input still needed after supplying the named variables in env.

    Normalization can leave an Id alongside a Var, even under a lambda.
    The Var already owns its input. Only the Id still needs one.
    """
    from compile.to_pytket import _free_names

    if isinstance(t, (Var, FunVar)):
        return None
    if not _free_names(t):
        return type_of(t)[0]
    if isinstance(t, Seq):
        return _input_domain(t.f)
    if isinstance(t, CasePar):
        return _input_domain(t.case)
    if isinstance(t, Capture):
        return _input_domain(t.term)
    if isinstance(t, Lam):
        return _input_domain(t.body)
    if isinstance(t, (Pair, TenTerm, Apply, LetPair, HandleFamily)):
        return _input_product(t)[0]
    return type_of(t)[0]


@node_fact
def _input_product(t):
    """Invert the context rules in typing_.check. Record types only, never
    the lines or values of a particular use of a shared subterm."""
    if isinstance(t, Pair):
        terms = (t.fst, t.snd)
    elif isinstance(t, TenTerm):
        terms = (t.f, t.g)
    elif isinstance(t, Apply):
        terms = (t.f, t.arg)
    elif isinstance(t, LetPair):
        # A let normally binds the entire scrutinee. Only an additional
        # free context in the body contributes a second input.
        terms = (t.pair,) if type_of(t)[0] == type_of(t.pair)[0] else (t.pair, t.body)
    elif isinstance(t, HandleFamily):
        terms = (*t.providers, t.client)
    else:
        raise TypeError(type(t).__name__)

    # Pair and tensor keep both domains. Application and family contexts
    # omit literal units, but a product of units remains a product.
    elide_units = not isinstance(t, (Pair, TenTerm))
    layers, dom = [], None
    for i, term in enumerate(terms):
        part = _input_domain(term)
        if part is None or (elide_units and isinstance(part, Unit)):
            continue
        layers.append((i, dom, part))
        dom = part if dom is None else Ten(dom, part)
    return dom, tuple(layers)


def _operation_product(ty):
    """Tensor trees of functions on ground data have no live data component."""
    if isinstance(ty, Ten):
        return _operation_product(ty.left) and _operation_product(ty.right)
    return isinstance(ty, Arrow) and not has_arrow(ty.dom) and not has_arrow(ty.cod)


@dataclass(frozen=True)
class _ClosedLambda:
    term: Lam
    bindings: tuple
    implicit: object


def _activate(code):
    """Only static code, pairs and units cross the discovery boundary."""
    if isinstance(code, _ClosedLambda):
        lam = code.term
        env = {name: _activate(binding) for name, binding in code.bindings}
        arg = None if code.implicit is None else _activate(code.implicit)
        return Fun(closure=(lam, env), ty=Arrow(lam.dom, lam.cod),
                   label=lam.name, captured_input=arg)
    if not code:
        return UnitV()
    return PairV(_activate(code[0]), _activate(code[1]))


class _Delivery:
    """One continuation, possibly supplied under several decision words.
    The supply determines the function. Its body may have *already* called
    that function in a different order in each sector. Discover all closed
    supplies together, then instantiate them at their uses. Forward references
    to decisions are resolved by the actual supplier, never by wire number."""
    def __init__(self, key, scope, plan):
        self.key = key
        self.scope = scope
        self.plan = plan
        self.rows = []
        self.tags = {}
        self.refs = {}
        self.valid = True

    def value(self, low, ty):
        def word(pattern):
            out = []
            for key, bit in pattern:
                if key not in self.refs:
                    self.refs[key] = (low.placeholder("pending selector"), low._next_decision())
                ph, occ = self.refs[key]
                out.append((ph, bit, occ))
            return tuple(out)

        def tree(t, choices):
            if isinstance(t, Ten):
                return PairV(tree(t.left, [(w, v.fst) for w, v in choices]),
                             tree(t.right, [(w, v.snd) for w, v in choices]))
            return Fun(choice=choices, ty=t, label="continuation argument")

        return tree(ty, [(word(p), _activate(v)) for p, v in self.plan])

    def supply(self, low, arg, sector):
        code = low._closed_code(arg)
        depth = len(self.scope.guard)
        if code is None or sector.guard[:depth] != self.scope.guard:
            self.valid = False
            return
        pattern = []
        for tag, bit, occ in sector.guard[depth:]:
            key = self.tags.setdefault((tag, occ), len(self.tags))
            pattern.append((key, bit))
            if self.plan is not None:
                if key not in self.refs:
                    raise CutGraphRefusal("capture: unexpected supplier decision")
                ph, _ = self.refs[key]
                actual = low.qline(sector, tag)
                if ph.bound is None:
                    low._bind_line(ph, actual)
                elif ph.bound is not actual:
                    raise CutGraphRefusal("capture: selector changed during delivery")
        self.rows.append((tuple(pattern), code))


class Lowering:
    def __init__(self, explain=False, *, plans=None):
        self.lines: List[Line] = []
        self.commands: List[Command] = []
        self.log: List[str] = []
        self.explain = explain
        self._leaf_cache: dict = {}
        self.root_cells: List[Tuple[Line, Cell]] = []  # (input line, cell)
        self.all_cells: List[Cell] = []                # every port cell over a real line
        self.owner: Dict[int, Cell] = {}               # id(line) -> the cell holding it
        self._binding_epoch = 0                       # invalidates sector permutations
        self._sealed_case_plans: dict = {}            # deferred casepar case occurrences
        self._demand_frames = {}  # type node -> canonical consumer frame
        self._recorded_demands = {}  # occurrence-local, ordered incidence groups
        self.open_requirements: Dict[int, list] = {}   # placeholder id -> fixed consumers' charts
        self.adopted: Dict[int, object] = {}           # placeholder id -> the chart its face adopted
        self.exit_inputs: Dict[Line, ExitInput] = {}
        self._has_unconditional = False
        self._closed_values = {}   # closure environments are immutable
        self._deliveries = {}  # positive callback ports
        self._plans = plans or {}
        self._occurrences = {}
        self._guard_sources = {}   # (logical line, decision) -> original control
        self._guard_reads = {}     # (physical line, decision) -> delayed reads
        self._decisions = 0                            # case decision occurrences minted
        self.cuts: list = []                           # issued cut records (receipts)
        self.cut_stack: list = []                      # the cut occurrences whose connections are being drawn (innermost last)

    # ---- lines -----------------------------------------------------------
    def new_line(self, kind, label=""):
        ln = Line(len(self.lines), kind, label)
        self.lines.append(ln)
        return ln

    def fresh(self, label=""):
        return self.new_line("fresh", label)

    def placeholder(self, label=""):
        return self.new_line("placeholder", label)

    def resolve(self, ln: Line, sector: Optional[Sector] = None) -> Line:
        n = 0
        while ln.bound is not None:
            if sector is not None and ln in sector.suppliers:
                # A sector's supplier names the origin before the exchanges.
                # Follow any subsequent physical bindings of that origin.
                return self.resolve(sector.suppliers[ln])
            ln = ln.bound
            n += 1
            if n > len(self.lines) + 1:
                raise CutGraphRefusal("cyclic placeholder binding")
        return ln

    def qline(self, sector: Sector, ln: Line) -> Line:
        """the line a logical line is realized on, in this sector"""
        return sector.placed(self.resolve(ln, sector), self.resolve, self._binding_epoch)

    # ---- commands --------------------------------------------------------
    def _reserve_reads(self, parent, word):
        """A deferred call has two times. The consumer determines its
        position on the target. The choice of function reads its tag at
        the original decision, even if a later gate changes that tag.
        Reserve this position on each control timeline exactly once."""
        for tag, _, occ in word:
            if (tag, occ) in self._guard_sources:
                continue
            line = self.qline(parent, tag)
            self._guard_sources[tag, occ] = line
            reads = self._guard_reads[line, occ] = []
            line.timeline.append(("reads", reads))

    def _guard(self, sector):
        def physical(tag, occ):
            line = self._guard_sources.get((tag, occ))
            return line if line is not None else self.qline(sector, tag)
        return [(physical(t, occ), bit, occ) for t, bit, occ in sector.guard]

    def _record_reads(self, cmd):
        for line, _, occ in cmd.guard:
            if line not in cmd.phys:
                timeline = self._guard_reads.get((line, occ), line.timeline)
                timeline.append(("guard", cmd, line))

    def _record(self, cmd: Command):
        """A command enters the timelines of its lines: as itself on the
        lines it acts on, as a guard occurrence ("guard", cmd, tag) on the
        tag lines that only control it (dropped when the guard is)."""
        cmd.seq = len(self.commands)
        self.commands.append(cmd)
        if not cmd.guard:
            self._has_unconditional = True
        for ln in cmd.phys:
            ln.timeline.append(cmd)
        self._record_reads(cmd)
        return cmd

    def emit(self, op, logical_lines, sector: Sector):
        phys = [self.qline(sector, l) for l in logical_lines]
        if len(set(phys)) != len(phys):
            raise CutGraphRefusal(
                f"a command {op[0]} touches one qubit twice: the derivation "
                f"identifies two lines of one gate")
        guard = self._guard(sector)
        cmd = Command(op, phys, guard)
        return self._record(cmd)

    def swap_places(self, a: Line, b: Line, sector: Sector):
        """a and b exchange qubits in this sector: a controlled SWAP under its
        tag words (unguarded, a plain SWAP) and the sector's view follows"""
        pa, pb = self.qline(sector, a), self.qline(sector, b)
        if pa is pb:
            return
        self.emit(("swap",), [a, b], sector)
        sector.moves.append((pa, pb))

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
        # The early verifier's graph has no vertices in a purely guarded
        # network. The final verifier still checks the full graph.
        if verify_order and self._has_unconditional:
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
        self._binding_epoch += 1

    def bind_placeholder(self, ph: Line, src: Line, sector: Sector):
        """A placeholder receives the line that supplies it. The first supply
        makes the two one qubit (the placeholder's chain continues the
        source's); a supply from another sector swaps that sector's line into
        the qubit under its guard, placed before the placeholder's chain."""
        # An input exported from a previous join can be supplied by
        # different questions of a new join. These are linear alternatives,
        # not successive identifications of one wire. Follow lexical
        # scope rather than tag values or depths (siblings can share both).
        incoming = self.exit_inputs.get(ph)
        if incoming is not None and ph.bound is None and sector is not incoming.scope:
            ancestor = sector.parent
            while ancestor is not None:
                if ancestor is incoming.scope:
                    self.deliver(src, incoming, sector)
                    return
                ancestor = ancestor.parent
        origin = self.resolve(src, sector)
        src_q = sector.placed(origin, self.resolve, self._binding_epoch)
        self._supply(ph, src, src_q, sector)
        if self.resolve(ph) is not self.resolve(origin):
            # This arm entered the port on a different wire. Read the
            # port's output from this supplier through the permutation.
            sector.suppliers[ph] = origin

    def _supply(self, ph: Line, src: Line, src_q: Line, sector: Sector):
        root = self.resolve(ph)
        # Keep the original directed path for cycle detection if unmoved.
        source = src if src_q is self.resolve(src) else src_q
        if root.kind == "placeholder":
            if root is src_q:
                # A repeated delivery can share a representative without
                # feeding its own input. Check the directed bindings.
                path = [ph]
                guards = {(t, o): b for t, b, o in sector.guard}
                line = source
                while line is not None:
                    path.append(line)
                    if line is ph:
                        cycle = " <- ".join(self._line_name(port) for port in path)
                        raise CutGraphRefusal(f"cyclic wire connection: {cycle}")
                    if any(guards.get((tag, o), bit) != bit for tag, bit, o in line.binding_guard):
                        return
                    guards.update({(t, o): b for t, b, o in line.binding_guard})
                    line = line.bound
                return
            self._bind_line(root, src_q, sector.guard)
            return
        # already supplied: an open source is identified with the qubit
        if src_q is root:
            if sector.guard:
                root.timeline.append(("supply", ph, tuple(self._guard(sector))))
            return
        if src_q.kind == "placeholder":
            self._bind_line(src_q, root, sector.guard)
            return
        if not sector.guard:
            raise CutGraphRefusal(
                f"the open input {ph.label!r} is supplied twice without a "
                f"sector to distinguish the two (a linearity failure)")
        guard = self._guard(sector)
        cmd = Command(("swap",), [src_q, root], guard)
        cmd.seq = len(self.commands)
        self.commands.append(cmd)
        src_q.timeline.append(cmd)
        root.timeline.append(("supply", ph, tuple(guard), cmd))
        self._record_reads(cmd)
        sector.moves.append((src_q, root))

    def cell_line(self, cell: Cell, sector: Sector) -> Optional[Line]:
        """the line a port cell holds, as this sector sees it"""
        if isinstance(cell, PlaceholderCell):
            return cell.ph
        return sector.cells.get(id(cell), cell.line)

    def set_cell(self, cell: Cell, line: Line, sector: Sector):
        """A cell takes a line. In the root scope the record is the cell's
        own (and the two channels exchange lines: the port's previous line
        moves into the cell the delivered line came from); in a coherent
        sector the record is the sector's, reconciled at the case exit."""
        if sector.guard:
            sector.cells[id(cell)] = line
            # A nested case reconciles deliveries to an enclosing hole.
            # Stop at the defining arm. Its siblings have no such port,
            # even when an answer-side cell carries a neutral placeholder.
            if cell.local_to is not sector and cell not in sector.touched:
                sector.touched.append(cell)
            return
        displaced = cell.line
        cell.line = line
        src_cell = self.owner.get(id(line))
        self.owner[id(line)] = cell
        if displaced is not None and src_cell is not None and src_cell is not cell:
            src_cell.line = displaced
            self.owner[id(displaced)] = src_cell

    def deliver(self, line: Line, cell: Cell, sector: Sector):
        """A line enters a port cell. A hole's or neutral cell takes it; a
        cell already holding a delivered line receives another sector's line
        by a guarded transport into its place."""
        if isinstance(cell, PlaceholderCell):
            self.bind_placeholder(cell.ph, line, sector)
            return
        cur = self.cell_line(cell, sector)
        if cur is None or cur is cell.neutral:
            self.set_cell(cell, line, sector)
            return
        if self.qline(sector, line) is self.qline(sector, cur):
            return
        if not sector.guard:
            raise CutGraphRefusal(
                f"the port {cell.label!r} receives two deliveries without a "
                f"sector to distinguish them (a linearity failure)")
        self.swap_places(line, cur, sector)

    # ---- values and types ---------------------------------------------------
    def value_from_lines(self, ty, lines: List[Line], frame=None, *, local_to=None) -> Value:
        """A value over lines, with its face. `frame` is the issued chart of
        the whole (a leaf's output, a projected component); without one, a
        value whose lines are open stays open (chart selected on supply) and
        any other value is issued the canonical chart of its type here --
        the one place a chart is introduced from a type."""
        from compile.frames import canonical_frame
        if isinstance(ty, Unit):
            return UnitV()
        if isinstance(ty, Ten):
            wl = width(ty.left)
            if frame is not None:
                lf, lpos, rf, rpos = self.split_frame(frame, ty.left, ty.right)
                if isinstance(lf, Projection) or isinstance(rf, Projection):
                    # Keep the whole chart until a consumer actually projects it.
                    return Data(lines, frame)
                return PairV(self.value_from_lines(ty.left, [lines[p] for p in lpos], lf, local_to=local_to),
                             self.value_from_lines(ty.right, [lines[p] for p in rpos], rf, local_to=local_to))
            return PairV(self.value_from_lines(ty.left, lines[:wl], local_to=local_to),
                         self.value_from_lines(ty.right, lines[wl:], local_to=local_to))
        if isinstance(ty, Arrow):
            wd = width(ty.dom)
            return Fun(dom_port=self.port_from_lines(ty.dom, lines[:wd], local_to=local_to),
                       result=self.value_from_lines(ty.cod, lines[wd:], local_to=local_to),
                       ty=ty, label="abstract")
        if frame is None and lines and not all(self.resolve(l).kind == "placeholder" for l in lines):
            frame = canonical_frame(ty)
        return Data(lines, frame)

    @staticmethod
    def split_frame(frame, lt, rt):
        """A joint chart split at a tensor into its two components, following
        the producer's ACTUAL wire selection: a wire belongs to the component
        whose semantic label its bit is a function of (a constant wire fills
        the component still short of its width). The split is certified by
        the ORDERED rows -- the parent's rows must be reproduced, row by row,
        by the components' codes placed on their wires -- and otherwise yields
        two projections of the joint chart. Returns (left chart, left
        positions, right chart, right positions)."""
        from compile.frames import Frame, semantic_dim
        wl, wr = width(lt), width(rt)
        if frame is None:
            return None, list(range(wl)), None, list(range(wl, wl + wr))
        if isinstance(frame, Projection):
            return (Projection(frame.parent, frame.positions[:wl]), list(range(wl)),
                    Projection(frame.parent, frame.positions[wl:]), list(range(wl, wl + wr)))
        w = frame.n_qubits
        dl, dr = semantic_dim(lt), semantic_dim(rt)
        # A full ordered placement is a certificate of independence.
        # Semantic ordinal bits [0,wl) belong to the left factor. Read
        # their physical positions in order, retaining local permutations.
        if (isinstance(frame.codes, OrderedCodes) and frame.codes.width == w
                and w == wl + wr and dl == 1 << wl and dr == 1 << wr):
            order = frame.codes.wire_order()
            if order is not None:
                lpos = [j for j, i in enumerate(order) if i < wl]
                rpos = [j for j, i in enumerate(order) if i >= wl]
                left = wire_codes(tuple(order[j] for j in lpos))
                right = wire_codes(tuple(order[j] - wl for j in rpos))
                lf = Frame(lt, wl, left, label=f"{frame.label}.l")
                rf = Frame(rt, wr, right, label=f"{frame.label}.r")
                return lf, lpos, rf, rpos
        rows = list(frame.codes)

        def by_width():
            cut_at = min(wl, w)
            return (Projection(frame, range(cut_at)), list(range(cut_at)),
                    Projection(frame, range(cut_at, w)), list(range(cut_at, w)))
        if len(rows) != dl * dr:
            return by_width()

        def bit(c, j):
            return (c >> (w - 1 - j)) & 1
        lpos, rpos, const = [], [], []
        for jw in range(w):
            bits = [bit(c, jw) for c in rows]
            if len(set(bits)) == 1:
                const.append(jw)
                continue
            fn_left = all(bits[k] == bits[(k // dr) * dr] for k in range(len(rows)))
            fn_right = all(bits[k] == bits[k % dr] for k in range(len(rows)))
            if fn_left and not fn_right:
                lpos.append(jw)
            elif fn_right and not fn_left:
                rpos.append(jw)
            else:
                return by_width()
        for jw in const:
            # a constant wire (padding) belongs to the component still short
            # of its canonical span, else to the wider sibling's span
            if len(lpos) < wl:
                lpos.append(jw)
            else:
                rpos.append(jw)
        lpos.sort()
        rpos.sort()
        if (dl > 1 and not lpos) or (dr > 1 and not rpos):
            return by_width()

        def word(c, pos):
            return sum(bit(c, pj) << (len(pos) - 1 - j) for j, pj in enumerate(pos))
        left_codes = [word(rows[i * dr], lpos) for i in range(dl)]
        right_codes = [word(rows[j], rpos) for j in range(dr)]
        if len(set(left_codes)) != dl or len(set(right_codes)) != dr:
            return by_width()
        for k, c in enumerate(rows):
            if word(c, lpos) != left_codes[k // dr] or word(c, rpos) != right_codes[k % dr]:
                return by_width()
        try:
            lf = Frame(logical=lt, n_qubits=len(lpos), codes=tuple(left_codes), label=f"{frame.label}.l")
            rf = Frame(logical=rt, n_qubits=len(rpos), codes=tuple(right_codes), label=f"{frame.label}.r")
        except (ValueError, TypeError):
            return by_width()
        return lf, lpos, rf, rpos

    def fix_open_components(self, v: Value, ty, sector: Sector) -> Value:
        """The value with every open data component fixed to the canonical
        chart of its leaf type: a requirement recorded on the open lines
        (their eventual supplier is aligned onto it) and a face presented
        now. Charted components are returned as they are."""
        if isinstance(v, Promise) and v.value is not None:
            return self.fix_open_components(v.value, ty, sector)
        if isinstance(v, PairV) and isinstance(ty, Ten):
            return PairV(self.fix_open_components(v.fst, ty.left, sector),
                         self.fix_open_components(v.snd, ty.right, sector))
        if isinstance(v, Data) and v.frame is None and v.lines and ty is not None \
                and not isinstance(ty, (Ten, Arrow)):
            if self.adopted_frame(v.lines) is not None:
                return v
            return Data(v.lines, self.demand_face(ty, v.lines))
        if isinstance(v, Data) and v.frame is None and v.lines and isinstance(ty, Ten):
            wl = width(ty.left)
            return PairV(self.fix_open_components(Data(v.lines[:wl]), ty.left, sector),
                         self.fix_open_components(Data(v.lines[wl:]), ty.right, sector))
        return v

    @staticmethod
    def shared_projection_parent(left, right):
        if (isinstance(left, Projection) and isinstance(right, Projection)
                and left.parent is right.parent
                and left.positions + right.positions == tuple(range(left.parent.n_qubits))):
            return left.parent
        return None

    def _projection(self, v: Value):
        """Exactly the projection part of joint_frame, without building a frame.

        The only way a pair can yield a projection is by recovering the
        common parent of two projections. Other products, absent faces
        and functions cannot. Read adopted faces anew on every query.
        """
        while isinstance(v, Promise) and v.value is not None:
            v = v.value
        if isinstance(v, Data):
            face = self.producer_frame(v, None)
            return face if isinstance(face, Projection) else None
        if isinstance(v, PairV):
            left = self._projection(v.fst)
            if left is not None and isinstance(left.parent, Projection):
                return self.shared_projection_parent(left, self._projection(v.snd))
        return None

    def joint_frame(self, v: Value, sector: Sector):
        """the chart of a value as one face: a data value's own (or the one
        its face adopted); a pair's tensor product of its components'
        (independently owned factors); None while any component is open; the
        parent chart when the components are projections of one joint chart"""
        from compile.frames import tensor_frame, canonical_frame
        if isinstance(v, Promise) and v.value is not None:
            return self.joint_frame(v.value, sector)
        if isinstance(v, Data):
            return self.producer_frame(v, None)
        if isinstance(v, UnitV):
            return canonical_frame(Unit())
        if isinstance(v, PairV):
            lf, rf = self.joint_frame(v.fst, sector), self.joint_frame(v.snd, sector)
            parent = self.shared_projection_parent(lf, rf)
            if parent is not None:
                return parent
            if lf is None or rf is None or isinstance(lf, Projection) or isinstance(rf, Projection):
                return None
            if lf.n_qubits == 0:
                return rf
            if rf.n_qubits == 0:
                return lf
            # Splitting propagates the parent label to each component.
            # Do not recursively copy that whole history on every rejoin.
            return tensor_frame(lf, rf, label="joint operand")
        return None

    def port_from_lines(self, ty, lines: List[Line], *, local_to=None):
        """An abstract function's domain port over its bundle lines: a data
        leaf is cells neutral on the lines; an arrow in the domain reverses
        polarity -- its dom is a question the head supplies, its cod the
        answer port."""
        if isinstance(ty, Unit):
            return PortLeaf([])
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return PortPair(self.port_from_lines(ty.left, lines[:wl], local_to=local_to),
                            self.port_from_lines(ty.right, lines[wl:], local_to=local_to))
        if isinstance(ty, Arrow):
            wd = width(ty.dom)
            return PortArrow(self.value_from_lines(ty.dom, lines[:wd], local_to=local_to),
                             self.port_from_lines(ty.cod, lines[wd:], local_to=local_to),
                             ty=ty, captured=local_to is not None)
        cells = [Cell(l, label=l.label, local_to=local_to) for l in lines]
        for l, c in zip(lines, cells):
            if l.kind == "input":
                self.root_cells.append((l, c))
            self.owner[id(l)] = c
        self.all_cells.extend(cells)
        return PortLeaf(cells, ty=ty, fixed=True)

    def port_from_cells(self, ty, cells):
        """a hole's question port: flexible (its chart is the question's)"""
        if isinstance(ty, Unit):
            return PortLeaf([], ty=ty, fixed=False)
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return PortPair(self.port_from_cells(ty.left, cells[:wl]),
                            self.port_from_cells(ty.right, cells[wl:]))
        if isinstance(ty, Arrow):
            raise CutGraphRefusal("a higher-order question is not a first-order P")
        return PortLeaf(cells, ty=ty, fixed=False)

    # ---- the typed face match ----------------------------------------------
    def align_lines(self, lines: List[Line], src_frame, dst_frame, sector: Sector, where: str):
        """One exact basis permutation carrying the producer's chart onto the
        consumer's, on the lines (nothing when the charts agree); both charts
        over exactly these lines."""
        if src_frame is None or dst_frame is None or same_ordered_codes(src_frame.codes, dst_frame.codes):
            return
        from compile.align import align_permutation, AlignError
        from pytket.circuit import ToffoliBox
        if not (src_frame.n_qubits == dst_frame.n_qubits == len(lines)):
            raise CutGraphRefusal(
                f"{where}: the producer's chart ({src_frame.n_qubits} wires) and the "
                f"consumer's ({dst_frame.n_qubits} wires) have no common register")
        try:
            perm = align_permutation(src_frame, dst_frame)
        except AlignError as e:
            raise CutGraphRefusal(f"{where}: {e}") from None
        w = len(lines)

        def bits(v):
            return tuple(bool((v >> (w - 1 - b)) & 1) for b in range(w))
        self.emit(("op", ToffoliBox({bits(a): bits(b) for a, b in enumerate(perm)})), list(lines), sector)

    def to_face(self, lines: List[Line], src_frame, dst_frame, sector: Sector, where: str):
        """THE cut transport: the producer's lines, presenting `src_frame`,
        carried onto the consumer's face `dst_frame`, whatever the two spans.
        The common register holds both issued spans: a narrower side is
        extended by reserved lines held at |0> (the low wires of its chart;
        fresh lines on the producer's side, the consumer's own low wires on
        the consumer's), the words are paired in logical row order and the
        correspondence completed to one reversible basis permutation on the
        register (the existing alignment; nothing when the charts agree).
        Returns the MatchedCut: the register, the lines that now present
        `dst_frame`, the leftover lines (each at |0>) and the register's
        chart after the transport; a record that drew a permutation is kept
        (`transports`) so the receipts publish the faces actually connected."""
        from compile.frames import with_spectators
        lines = list(lines)
        if src_frame is None or dst_frame is None:
            raise CutGraphRefusal(f"{where}: a face without a chart cannot be transported")
        if isinstance(src_frame, Projection) or isinstance(dst_frame, Projection):
            raise CutGraphRefusal(
                f"{where}: a component of a correlated joint chart cannot be transported "
                f"componentwise (named refusal)")
        if src_frame.n_qubits != len(lines):
            raise CutGraphRefusal(
                f"{where}: the producer's chart spans {src_frame.n_qubits} wires on "
                f"{len(lines)} lines")
        ns, nd = src_frame.n_qubits, dst_frame.n_qubits
        if ns == nd:
            register, src, dst, placed, leftover = lines, src_frame, dst_frame, lines, []
        elif ns < nd:
            extra = [self.fresh(f"reserved:{where}[{i}]") for i in range(nd - ns)]
            register = lines + extra
            src = with_spectators(src_frame, nd, residual_name="reserved", role="residual")
            dst, placed, leftover = dst_frame, register, []
        else:
            register, src = lines, src_frame
            dst = with_spectators(dst_frame, ns, residual_name="reserved", role="residual")
            placed, leftover = lines[:nd], lines[nd:]
        moved = not same_ordered_codes(src.codes, dst.codes)
        physical = tuple(self.qline(sector, line) for line in register)
        self.align_lines(register, src, dst, sector, where)
        m = MatchedCut(src_frame=src_frame, dst_frame=dst_frame, register=register,
                       placed=placed, leftover=leftover, face=dst, moved=moved,
                       physical=physical, sector=sector)
        if moved and self.cut_stack:
            # the match belongs to the cut occurrence whose connection drew it
            self.cut_stack[-1].append(m)
        return m

    @contextlib.contextmanager
    def owning(self, owner):
        """The connections drawn inside belong to the cut occurrence `owner`
        (a list collecting its MatchedCuts); a deferred callback re-enters
        the occurrence that issued its requirement."""
        if owner is None:
            yield
            return
        self.cut_stack.append(owner)
        try:
            yield
        finally:
            self.cut_stack.pop()

    def current_owner(self):
        return self.cut_stack[-1] if self.cut_stack else None

    def producer_frame(self, v: Data, ty):
        """the chart a data value presents: its issued one, or -- for a value
        created open whose lines have since been supplied -- the chart its
        face adopted (a projection of it when the value is part of that
        face); None while still open"""
        if v.frame is not None:
            return v.frame
        return self.adopted_frame(v.lines)

    def adopted_frame(self, lines: List[Line]):
        """the chart adopted by the face whose open lines these were: one
        chart object over all of them, taken whole when the lines are its
        full register in order and as a projection otherwise"""
        if not lines:
            return None

        def entry(l):
            # an open face supplied by another open face: the chart is the
            # one the LAST face of the binding chain adopted
            while l is not None:
                e = self.adopted.get(id(l))
                if e is not None:
                    return e
                l = l.bound
            return None
        entries = [entry(l) for l in lines]
        if any(e is None for e in entries):
            return None
        frames = {id(e[0]) for e in entries}
        if len(frames) != 1:
            return None
        fr = entries[0][0]
        positions = [e[1] for e in entries]
        return self.frame_view(fr, positions)

    def frame_view(self, frame, positions):
        """An independently encoded tensor component keeps its own chart."""
        if positions == list(range(frame.n_qubits)):
            return frame
        if isinstance(frame.logical, Ten):
            left, lpos, right, rpos = self.split_frame(frame, frame.logical.left, frame.logical.right)
            for child, coords in ((left, lpos), (right, rpos)):
                if not isinstance(child, Projection) and set(positions).issubset(coords):
                    return self.frame_view(child, list(locate(coords, positions)))
        return Projection(frame, positions)

    def match_face(self, v: Data, leaf: PortLeaf, sector: Sector):
        """The one typed face match of a connection at a data leaf. A fixed
        consumer receives the producer's lines in its own (canonical) chart
        through the cut transport (`to_face`: the common register of the two
        spans, one basis permutation when the charts differ). A flexible
        consumer adopts the producer's chart. A producer whose lines are still
        open (placeholders) defers: the consumer's requirement is recorded on
        the open face and discharged when the producer is connected. Returns
        the lines that present the consumer's face."""
        from compile.frames import canonical_frame
        lines = list(v.lines)
        if not lines or leaf.ty is None:
            return lines
        open_lines = [l for l in lines if self.resolve(l).kind == "placeholder"]
        fr = self.producer_frame(v, leaf.ty)
        if leaf.fixed:
            if fr is None:
                if len(open_lines) != len(lines):
                    raise CutGraphRefusal(
                        f"connection into {leaf.ty}: the producer presents no chart")
                # the producer is an open face: its chart is not yet selected
                self.demand_face(leaf.ty, lines)
                return lines
            want = canonical_frame(leaf.ty)
            if isinstance(fr, Projection):
                raise CutGraphRefusal(
                    f"connection into {leaf.ty}: the producer is a component of a correlated "
                    f"joint chart and cannot be connected componentwise (named refusal)")
            return self.to_face(lines, fr, want, sector, f"connection into {leaf.ty}").placed
        # flexible: adopt the producer's chart
        leaf.frame = fr
        return lines

    def demand_face(self, ty, lines):
        """Require the canonical chart on this ordered group of incidences."""
        from compile.frames import canonical_frame
        # A frame retains its logical type. Reuse only that immutable fact,
        # never a placement, a producer's issued frame or a cut occurrence.
        frame = self._demand_frames.get(id(ty))
        if frame is None:
            frame = self._demand_frames[id(ty)] = canonical_frame(ty)
        self.remember_demand(FaceDemand(frame, tuple(map(self.resolve, lines)), self.current_owner()))
        return frame

    def remember_demand(self, demand: FaceDemand):
        # Multiple open-to-open paths can forward the very same requirement.
        # Both forwarding and settlement use exactly this triple. Keep its
        # first insertion on all its placeholders. Never merge different
        # owners, chart objects, projections or permutations. Retain the
        # objects behind the ids and avoid hashing an entire code table.
        key = (id(demand.frame), demand.lines, id(demand.owner))
        if key in self._recorded_demands:
            return
        self._recorded_demands[key] = demand
        for line in demand.lines:
            if line.kind == "placeholder":
                self.open_requirements.setdefault(id(line), []).append(demand)

    def pending_demands(self, phs):
        demands = {}
        for ph in phs:
            for line in (ph, self.resolve(ph)):
                for demand in self.open_requirements.get(id(line), ()):
                    demands[demand] = None
        return demands

    @staticmethod
    def same_chart(left, right):
        return left.n_qubits == right.n_qubits and same_ordered_codes(left.codes, right.codes)

    def match_open_supply(self, phs, lines, frame, ty, demands, sector, where):
        """Select the supplying incidences for the demanded typed views.
        Independent tensor groups match on their own wires. If the supplied
        encoding is joint, transport its whole relation before taking the
        two views; this keeps the sibling live through the match."""
        from compile.frames import canonical_frame, tensor_frame
        whole = tuple(range(len(phs)))
        demand = demands.get(whole)
        projected = any(indices != whole for indices in demands)
        if isinstance(frame, Projection) and (demands or len(lines) != len(phs)):
            raise CutGraphRefusal(
                f"{where}: a component of a correlated joint chart cannot supply an open "
                f"face that is demanded in a chart of its own (named refusal)")
        if demand is not None or (len(lines) != len(phs) and not projected):
            if demand is not None:
                want = demand.frame
            else:
                want = canonical_frame(ty) if ty is not None else None
            if want is None or want.n_qubits != len(phs):
                raise CutGraphRefusal(f"{where}: the open face names no chart for its incidences")
            if not self.same_chart(frame, want):
                with self.owning(demand.owner if demand is not None else None):
                    matched = self.to_face(lines, frame, want, sector, where)
                lines, frame = matched.placed, want
        if not projected:
            return lines, frame
        if not isinstance(ty, Ten):
            raise CutGraphRefusal(f"{where}: a projected demand has no tensor parent")
        wl = width(ty.left)
        left, lpos, right, rpos = self.split_frame(frame, ty.left, ty.right)
        if isinstance(left, Projection) or isinstance(right, Projection):
            want = canonical_frame(ty)
            matched = self.to_face(lines, frame, want, sector, where)
            lines = matched.placed
            left, lpos, right, rpos = self.split_frame(want, ty.left, ty.right)
        selected = [(phs[:wl], [lines[i] for i in lpos], left, ty.left),
                    (phs[wl:], [lines[i] for i in rpos], right, ty.right)]
        child_demands = [{}, {}]
        for indices, child in demands.items():
            if indices == whole:
                continue
            if all(i < wl for i in indices):
                child_demands[0][indices] = child
            elif all(i >= wl for i in indices):
                child_demands[1][tuple(i - wl for i in indices)] = child
            else:
                raise CutGraphRefusal(f"{where}: a demand crosses independent tensor children")
        (ls, lf), (rs, rf) = [
            self.match_open_supply(ph, group, fr, child_ty, reqs, sector, where)
            for (ph, group, fr, child_ty), reqs in zip(selected, child_demands)]
        return ls + rs, tensor_frame(lf, rf)

    def bind_open_face(self, phs: List[Line], lines: List[Line], frame, sector: Sector,
                       where: str, ty=None):
        """Satisfy the typed projected demands before recording any binding."""
        roots = [self.resolve(ph) for ph in phs]
        positions = {line: i for i, line in enumerate(roots)}
        positions.update((line, i) for i, line in enumerate(phs))
        lines = list(lines)
        demands = self.pending_demands(phs)
        if frame is None:
            if len(lines) != len(phs):
                raise CutGraphRefusal(f"{where}: open faces have different incidences")
            # The destination of an open-to-open cut inherits each demand on
            # exactly its group, including unsupplied coordinates of a view.
            for demand in demands:
                group = tuple(self.resolve(lines[positions[l]]) if l in positions
                              else self.resolve(l) for l in demand.lines)
                self.remember_demand(FaceDemand(demand.frame, group, demand.owner))
        else:
            by_view = {}
            for demand in demands:
                if not all(l in positions for l in demand.lines):
                    raise CutGraphRefusal(f"{where}: a typed demand is only partly supplied")
                view = tuple(positions[l] for l in demand.lines)
                known = by_view.setdefault(view, demand)
                if not self.same_chart(known.frame, demand.frame):
                    raise CutGraphRefusal(f"{where}: conflicting charts for one open face")
            if by_view or len(lines) != len(phs):
                lines, frame = self.match_open_supply(phs, lines, frame, ty, by_view, sector, where)
        if len(lines) != len(phs):
            raise CutGraphRefusal(f"{where}: the selected face has different incidences")
        for ph, line in zip(phs, lines):
            self.bind_placeholder(ph, line, sector)
        if frame is not None and not isinstance(frame, Projection):
            for i, ph in enumerate(phs):
                self.adopted[id(ph)] = (frame, i)
        return lines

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

            owner = self.current_owner()

            def on_settle(val, phs=phs, sec=sector, ty=v.ty, label=v.label, owner=owner):
                with self.owning(owner):
                    self.bind_open_face(phs, self.lines_of(val, sec), self.joint_frame(val, sec),
                                        sec, f"settlement of {label}", ty)
            v.waiting.append(on_settle)
            return phs
        if isinstance(v, Fun):
            return self.materialize(v, sector)
        raise CutGraphRefusal(f"no lines for {type(v).__name__}")

    def export(self, v: Value, sector: Sector, ty) -> List[Line]:
        """Place every result incidence on the public carrier in type order.

        A line can enter at a negative slot and leave at a positive slot.
        Keep the live line at the positive slot and put a spare at its
        consumed input slot. The polarity reverses at *every* arrow: for a
        returned function's argument function, its question is positive,
        even if the line is also the input of a function in the result.
        """
        lines = self.export_lines(v, sector, ty)
        positive = _carrier_polarities(ty)
        if len(lines) != len(positive):
            raise CutGraphRefusal(
                f"the result has {len(lines)} lines for a {len(positive)}-wide type")
        physical = [self.qline(sector, line) for line in lines]
        positions = {}
        for position, line in enumerate(physical):
            key = id(line)
            previous = positions.setdefault(key, position)
            if previous != position and positive[position]:
                if positive[previous]:
                    raise CutGraphRefusal("the result places one qubit in two positive slots")
                positions[key] = position
        return [line if positions[id(q)] == position else self.fresh("spare:export")
                for position, (line, q) in enumerate(zip(lines, physical))]

    def input_connections(self, positions):
        """Public argument positions changed by deliveries to abstract ports."""
        for original, cell in self.root_cells:
            if cell.line is None or id(self.resolve(original)) not in positions:
                continue
            line = self.resolve(cell.line)
            neutral = self.resolve(cell.neutral) if cell.neutral is not None else None
            if line is neutral:
                continue
            yield self.resolve(original), line
            if neutral is not None:
                yield line, neutral

    def expose_questions(self, ty, result: List[Line], offset: int) -> Dict[Line, int]:
        """Assign public inputs for questions passed on to argument ports.

        On the remaining curried spine an implicit argument has the same
        incoming address as an explicit binder. When its line terminates
        at another public port, that port is the *destination*. Its idle
        line occupies the displaced result slot. Do this before a pending
        question can inherit its destination's neutral line. Stop at the
        returned value (a stored tensor has its own internal layout).
        """
        if not isinstance(ty, Arrow):
            return {}
        destinations = {}
        for original, cell in self.root_cells:
            if cell.line is not None:
                line = self.resolve(cell.line)
                if line.kind == "placeholder":
                    destinations[line] = original
        pinned = {}
        j = 0
        while destinations and isinstance(ty, Arrow):
            for positive in _carrier_polarities(ty.dom, False):
                if not positive:
                    pending = self.resolve(result[j])
                    idle = destinations.pop(pending, None)
                    if idle is not None:
                        incoming = self.new_line("input", f"in[{offset + j}]")
                        self._bind_line(pending, incoming)
                        pinned[incoming] = offset + j
                        result[j] = idle
                j += 1
            ty = ty.cod
        return pinned

    def export_lines(self, v: Value, sector: Sector, ty) -> List[Line]:
        """Collect the body's incidences before resolving carrier aliases."""
        if isinstance(v, PairV):
            lt = ty.left if isinstance(ty, Ten) else None
            rt = ty.right if isinstance(ty, Ten) else None
            return self.export_lines(v.fst, sector, lt) + self.export_lines(v.snd, sector, rt)
        if isinstance(v, Promise) and v.value is not None:
            return self.export_lines(v.value, sector, ty)
        if isinstance(v, Data) and ty is not None:
            self.to_fixed_export(v, ty, sector)
            return list(v.lines)
        if isinstance(v, Fun):
            if v.closure is not None or v.call is not None or v.choice is not None:
                dom_ty = v.ty.dom
                phs = [self.placeholder(f"carrier:{v.label}[{i}]") for i in range(width(dom_ty))]
                arg = self.value_from_lines(dom_ty, phs)
                res = self.apply(v, arg, sector)
                shown = self.lines_of(arg, sector)
            else:
                shown = self.port_lines(v.dom_port, sector)
                res = v.result
            return shown + self.export_lines(res, sector, v.ty.cod if v.ty is not None else None)
        return self.lines_of(v, sector)

    def to_fixed_export(self, v: Data, ty, sector: Sector):
        """The export face of a data value is a chart on exactly width(ty)
        wires (the public carrier is positional; the issued chart is
        published with it); a value whose issued face spans other wires is
        carried onto the ABI's canonical chart through the cut transport and
        updated in place (leftover wires of a wider span are left at |0>)."""
        from compile.frames import canonical_frame
        fr = self.producer_frame(v, ty)
        if fr is None or not v.lines:
            return
        if isinstance(fr, Projection):
            raise CutGraphRefusal(
                "export: a component of a correlated joint chart cannot be published "
                "componentwise (named refusal)")
        want = canonical_frame(ty)
        if fr.n_qubits == want.n_qubits:
            # the issued chart spans the type's wires: it is published as the
            # result's chart (the ABI reads charts), no conversion drawn
            return
        m = self.to_face(list(v.lines), fr, want, sector, f"export of {ty}")
        v.lines = list(m.placed)
        v.frame = want

    def materialize(self, f: Fun, sector: Sector) -> List[Line]:
        """A function as a value on its public carrier [dom | cod]: fresh dom
        lines, the body run on them, then the result's lines. The carrier's
        positions are distinct qubits: a dom position whose line reaches the
        result (the body acted in place) shows a spare fresh line instead --
        the eager lambda's layout rule."""
        if f.closure is not None or f.call is not None or f.choice is not None:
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

    def typed_factors(self, v: Value, ty, sector: Sector) -> list:
        """The typed factors of a value on its carrier: (type, lines) per
        data leaf, in carrier order; a function's domain port contributes
        the cells' lines (the question lines through an arrow) and its
        result its leaves; a closure has no carrier of its own."""
        if isinstance(v, Promise):
            if v.value is None:
                return []
            return self.typed_factors(v.value, ty, sector)
        if isinstance(v, UnitV) or isinstance(ty, Unit):
            return []
        if isinstance(v, PairV) and isinstance(ty, Ten):
            left = self.typed_factors(v.fst, ty.left, sector)
            right = self.typed_factors(v.snd, ty.right, sector)
            if len(left) == len(right) == 1:
                parent = self.shared_projection_parent(left[0][2], right[0][2])
                if parent is not None:
                    return [(ty, left[0][1] + right[0][1], parent)]
            return left + right
        if isinstance(v, Data):
            if isinstance(ty, Ten):
                if v.frame is not None and v.frame.n_qubits == len(v.lines):
                    # a joint issued chart over a tensor: one factor, kept whole
                    return [(ty, list(v.lines), v.frame)]
                wl = width(ty.left)
                return (self.typed_factors(Data(v.lines[:wl]), ty.left, sector)
                        + self.typed_factors(Data(v.lines[wl:]), ty.right, sector))
            if not v.lines:
                return []
            if all(self.resolve(l).kind == "placeholder" for l in v.lines):
                # an open face (whatever chart a primitive fixed on it): no
                # presence until it is supplied
                return []
            return [(ty, list(v.lines), v.frame)]
        if isinstance(v, Fun):
            if v.call is not None:
                provider, answer, extra, _ = v.call
                return self.typed_factors(provider, Arrow(v.ty.dom, Ten(answer, extra)), sector)
            if v.closure is not None:
                # a closure's carrier is the resources it closes over: the
                # typed factors of the captured values its body names
                lam, env = v.closure
                out = []
                if v.captured_input is not None:
                    out.extend(self.typed_factors(v.captured_input, _input_domain(lam.body), sector))
                for nm, vty in sorted(_captured_types(lam).items()):
                    if nm in env:
                        out.extend(self.typed_factors(env[nm], vty, sector))
                return out
            if v.dom_port is None or not isinstance(ty, Arrow):
                return []
            return self.port_factors(v.dom_port, ty.dom, sector) + self.typed_factors(v.result, ty.cod, sector)
        return []

    def port_factors(self, port, ty, sector: Sector) -> list:
        if isinstance(port, PortLeaf):
            if any(isinstance(c, PlaceholderCell) for c in port.cells):
                # an open input: no physical presence until it is supplied
                return []
            lines = []
            for c in port.cells:
                ln = self.cell_line(c, sector)
                lines.append(ln if ln is not None else c.neutral)
            if any(l is None for l in lines) or isinstance(ty, Unit) or not lines:
                return []
            from compile.frames import canonical_frame
            # a fixed face's issued chart is the canonical chart of its type
            # (the public carrier); a flexible face's is the one it adopted
            fr = canonical_frame(ty) if port.fixed else port.frame
            if fr is None:
                return []
            if isinstance(ty, Ten):
                return self.typed_factors(Data(lines, fr), ty, sector)
            return [(ty, lines, fr)]
        if isinstance(port, PortPair) and isinstance(ty, Ten):
            return self.port_factors(port.left, ty.left, sector) + self.port_factors(port.right, ty.right, sector)
        if isinstance(port, PortArrow) and isinstance(ty, Arrow):
            return (self.typed_factors(port.question, ty.dom, sector)
                    + self.port_factors(port.answer, ty.cod, sector))
        return []

    def open_lines_of(self, v: Value) -> set:
        """the ids of the lines of a value that are open faces now (unbound
        placeholders), without creating any (promises are left alone)"""
        out = set()
        if isinstance(v, Data):
            out.update(id(l) for l in v.lines if self.resolve(l).kind == "placeholder")
        elif isinstance(v, PairV):
            out |= self.open_lines_of(v.fst) | self.open_lines_of(v.snd)
        elif isinstance(v, Fun) and v.result is not None:
            out |= self.open_lines_of(v.result)
        elif isinstance(v, Promise) and v.value is not None:
            out |= self.open_lines_of(v.value)
        return out

    def one_factor_per_line(self, factors: list, label: str) -> list:
        """A cut's factors with one presence per physical line: a factor
        whose lines are exactly those of an earlier factor with the same
        chart (or read open, before its chart was selected) is the same face
        read along a second typed path (an exit function whose result IS its
        argument: wiring) and is dropped. Any other overlap is left as read:
        the publisher refuses it when a receipt is requested; plain
        compilation never fails on receipt bookkeeping."""
        out, seen = [], []
        for ty, ls, fr in factors:
            ids = tuple(id(self.resolve(l)) for l in ls)
            chart = fr if fr is not None else self.adopted_frame(ls)

            def codes(c):
                return None if c is None else tuple(c.codes)
            dup = False
            for ids0, chart0 in seen:
                if ids == ids0 and (codes(chart) == codes(chart0) or chart is None or chart0 is None):
                    dup = True
                    break
            if dup:
                continue
            # a partial overlap is left to the publisher, which refuses it
            # when a receipt is requested; plain compilation never fails on
            # receipt bookkeeping
            seen.append((ids, chart))
            out.append((ty, ls, fr))
        return out

    def record_cut(self, term, kind: str, ingress: list, egress: list, sector: Sector):
        """An issued cut receipt. The ingress factors are read NOW, before the
        cut's connections move lines into the consumer's cells (the typed
        (value, type) pairs are resolved to factors at once); the egress
        (value, type) pairs are resolved once every promise they hold has
        settled, and both become charts once the qubits are assigned. A face
        that is open at the time of the cut (on either side) has no presence
        in the receipt: it is the cut's open side, placed by a later cut."""
        ing = []
        for v, ty in ingress:
            if ty is not None:
                ing.extend(self.typed_factors(v, ty, sector))
        open_now = set()
        for v, _ty in egress:
            open_now |= self.open_lines_of(v)
        self.cuts.append({"term": term, "kind": kind, "ingress": ing,
                          "egress": list(egress), "sector": sector, "open": open_now,
                          "transports": []})

    def export_frame(self, v: Value, ty, sector: Sector):
        """The chart of the exported result, component by component in type
        order: a leaf's issued chart where one was carried, the canonical
        chart otherwise (a function value on its [dom | cod] carrier)."""
        from compile.frames import canonical_frame, tensor_frame
        if isinstance(v, Promise) and v.value is not None:
            return self.export_frame(v.value, ty, sector)
        if isinstance(v, PairV) and isinstance(ty, Ten):
            return tensor_frame(self.export_frame(v.fst, ty.left, sector),
                                self.export_frame(v.snd, ty.right, sector))
        if isinstance(v, Data):
            fr = self.producer_frame(v, ty)
            if isinstance(fr, Projection):
                raise CutGraphRefusal(
                    "export: a component of a correlated joint chart cannot be published "
                    "componentwise (named refusal)")
            if fr is not None:
                if fr.n_qubits != width(ty):
                    raise CutGraphRefusal(
                        "export: the issued chart does not span the result's wires (the value "
                        "was not carried to its export face)")
                return fr
            # an open face left to the environment: canonical by the public ABI
            return canonical_frame(ty)
        return canonical_frame(ty)

    def port_lines(self, port, sector) -> List[Line]:
        if isinstance(port, _Delivery):
            raise CutGraphRefusal("capture: a specialized continuation escaped its supplier")
        if isinstance(port, PortLeaf):
            out = []
            for c in port.cells:
                ln = self.cell_line(c, sector)
                out.append(ln if ln is not None else c.neutral)
            return out
        if isinstance(port, PortPair):
            return self.port_lines(port.left, sector) + self.port_lines(port.right, sector)
        return self.lines_of(port.question, sector) + self.port_lines(port.answer, sector)

    def port_type(self, port):
        if isinstance(port, PortLeaf):
            return port.ty
        if isinstance(port, PortPair):
            lt, rt = self.port_type(port.left), self.port_type(port.right)
            return Ten(lt, rt) if lt is not None and rt is not None else None
        if isinstance(port, PortArrow):
            return port.ty
        return None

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
        fr = self.joint_frame(v, sector)
        lf, lpos, rf, rpos = self.split_frame(fr, ty_x, ty_y)
        return (self.value_from_lines(ty_x, [lines[p] for p in lpos], lf),
                self.value_from_lines(ty_y, [lines[p] for p in rpos], rf))

    # ---- connection and application -------------------------------------------
    def connect(self, v: Value, port, sector: Sector, *, defer=True):
        if isinstance(port, PortLeaf):
            if isinstance(v, Promise) and v.value is not None:
                v = v.value
            lines = self.lines_of(v, sector)
            data = v if isinstance(v, Data) else Data(lines, self.joint_frame(v, sector))
            if all(isinstance(c, PlaceholderCell) for c in port.cells) and port.cells:
                # an open face: the matched cut binds its placeholders (the
                # supply carried onto the chart its fixed consumer requires
                # when the spans differ), the face adopts the chart, and the
                # fixed consumers the open lines were handed to are served
                phs = [c.ph for c in port.cells]
                placed = self.bind_open_face(phs, lines, self.producer_frame(data, port.ty), sector,
                                             f"connection into the open face {port.ty}", port.ty)
                for l, c in zip(placed, port.cells):
                    self.deliver(l, c, sector)
                return
            placed = self.match_face(data, port, sector)
            if len(placed) != len(port.cells):
                raise CutGraphRefusal("connection: width mismatch at a leaf")
            for l, c in zip(placed, port.cells):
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
            fr = self.joint_frame(v, sector)
            lt, rt = self.port_type(port.left), self.port_type(port.right)
            if lt is None or rt is None:
                nl = self.port_width(port.left)
                lf, lpos, rf, rpos = self.split_frame(None, None, None) if fr is None else (None, None, None, None)
                if lf is None and lpos is None:
                    raise CutGraphRefusal("connection: a product port without types for its components")
            lf, lpos, rf, rpos = self.split_frame(fr, lt, rt)
            self.connect(Data([lines[p] for p in lpos], lf), port.left, sector)
            self.connect(Data([lines[p] for p in rpos], rf), port.right, sector)
            return
        if isinstance(port, PortArrow):
            # A function passed to a capture's negative port is a value.
            # Emitting its gates now would force the supply order on a
            # consumer that can still choose a different call order.
            if (defer and port.captured and isinstance(v, Fun)
                    and self._closed_code(v, local=True) is not None):
                if port in sector.callbacks:
                    raise CutGraphRefusal("captured callback supplied twice in one sector")
                sector.callbacks[port] = v
                return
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

            owner = self.current_owner()

            def on_settle(val, arg=arg, res_phs=res_phs, sec=sector, cod=cod, label=f.label, owner=owner):
                with self.owning(owner):
                    res = self.apply(val, arg, sec)
                    self.bind_open_face(res_phs, self.lines_of(res, sec), self.joint_frame(res, sec),
                                        sec, f"result of {label}", cod)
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
        if f.choice is not None:
            sectors = [Sector(sector.guard + word, parent=sector) for word, _ in f.choice]
            vals = [self.apply(value, arg, sec) for (_, value), sec in zip(f.choice, sectors)]
            return self.join_alternatives(sectors, vals, f.ty.cod, sector)
        if f.closure is not None:
            lam, env = f.closure
            env2 = dict(env)
            env2[lam.name] = arg
            return self.lower_value(lam.body, env2, sector, inp=f.captured_input)
        delivery = self._deliveries.get(f)
        if delivery is not None:
            delivery.supply(self, arg, sector)
        if not isinstance(f.dom_port, _Delivery):
            self.connect(arg, f.dom_port, sector)
        return f.result

    def settle_in(self, prom: Promise, value: Value, sector: Sector):
        """Settle in the declaring sector, or carry an imported settlement
        to the case exit. Local promises have no sibling-arm obligation."""
        if sector is prom.scope:
            prom.settle(value)
        else:
            sector.settled.append((prom, value))

    # ---- morphisms ---------------------------------------------------------
    def lower_on_input(self, term, v: Value, env, sector: Sector) -> Value:
        """Lower a morphism presentation on its own implicit input."""
        return self.lower_value(term, env, sector, inp=v)

    def _split_input(self, v: Value, lt, rt, sector: Sector) -> Tuple[Value, Value]:
        """Give independent consumers their own typed part of a product.
        A correlated encoding must first be transported as a whole."""
        left, right = self.split(v, lt, rt, sector)
        if self._projection(left) is None and self._projection(right) is None:
            return left, right
        from compile.frames import canonical_frame

        ty = Ten(lt, rt)
        frame = canonical_frame(ty)
        placed = self.to_face(
            self.lines_of(v, sector), self.joint_frame(v, sector),
            frame, sector, "tensor input",
        ).placed
        return self.split(self.value_from_lines(ty, placed, frame), lt, rt, sector)

    def _operand_inputs(self, t, inp: Optional[Value], sector: Sector) -> List[Optional[Value]]:
        """Partition this occurrence's input before lowering any of its children."""
        count = len(t.providers) + 1 if isinstance(t, HandleFamily) else 2
        inputs: List[Optional[Value]] = [None] * count
        if inp is None:
            return inputs
        _, layers = _input_product(t)
        for i, left, right in reversed(layers):
            if left is None:
                inputs[i] = inp
            else:
                inp, inputs[i] = self._split_input(inp, left, right, sector)
        return inputs

    def morph(self, m, v: Value, env, sector: Sector) -> Value:
        if isinstance(m, TwistTen):
            a, b = self.split(v, m.a, m.b, sector)
            return PairV(b, a)
        if isinstance(m, AssocTenL):
            xy, z = self.split(v, Ten(m.a, m.b), m.c, sector)
            x, y = self.split(xy, m.a, m.b, sector)
            return PairV(x, PairV(y, z))
        if isinstance(m, AssocTenR):
            x, yz = self.split(v, m.a, Ten(m.b, m.c), sector)
            y, z = self.split(yz, m.b, m.c, sector)
            return PairV(PairV(x, y), z)
        if isinstance(m, Id):
            return v
        if isinstance(m, GlobalPhase):
            self.emit(("phase", float(m.theta)), [], sector)
            return v
        if isinstance(m, Seq):
            first = self.lower_on_input(m.f, v, env, sector)
            return self.lower_on_input(m.g, first, env, sector)
        if isinstance(m, TenTerm):
            left, right = self._operand_inputs(m, v, sector)
            return PairV(self.lower_on_input(m.f, left, env, sector),
                         self.lower_on_input(m.g, right, env, sector))
        if isinstance(m, LetPair) and isinstance(m.pair, Id):
            raise CutGraphRefusal("a morphism-shaped let outside a coherent arm")
        from compile.to_pytket import _gate_shape
        from compile.frames import canonical_frame
        gs = _gate_shape(m)
        lines = self.lines_of(v, sector)
        dom = type_of(m)[0]
        # a primitive is a FIXED consumer of its operand: an open component
        # (a face whose chart is selected when it is supplied) is fixed here
        # to the canonical chart of its leaf type -- the supplier will be
        # aligned onto it -- so the operand presents one complete face
        operand = self.fix_open_components(v, dom, sector)
        in_frame = self.joint_frame(operand, sector)
        if isinstance(in_frame, Projection):
            raise CutGraphRefusal(
                f"{type(m).__name__}: the operand is a component of a correlated joint chart "
                f"(named refusal)")
        if in_frame is None and lines:
            raise CutGraphRefusal(f"{type(m).__name__}: the operand presents no chart")
        canonical_in = in_frame is None or (
            in_frame.n_qubits == width(dom) and same_ordered_codes(in_frame.codes, canonical_frame(dom).codes))
        if gs is not None and canonical_in:
            op, wires = gs
            self.emit(("gate", op, ()), [lines[w] for w in wires], sector)
            return self.value_from_lines(type_of(m)[1], lines, in_frame)
        # Reuse the ordinary emitter's structural certificate at a typed
        # cut. The address remains a physical control. Do not choose a
        # new chart or flatten an enclosing guarded decision.
        from compile.linear_wiring import steps_for
        from lang.terms import DatatypeControl
        if canonical_in and not sector.guard and isinstance(m, DatatypeControl):
            steps = steps_for(m)
            if steps:
                from pytket.circuit import OpType
                for tag, a, b in steps:
                    self.emit(("gate", OpType.CSWAP, ()),
                              [lines[tag], lines[a], lines[b]], sector)
                # The route changes the state on these lines, not its
                # interface. Keep the original components and their owners.
                return operand
        return self.leaf_block(m, lines, sector, in_frame=in_frame)

    def leaf_block(self, m, lines: List[Line], sector: Sector, in_frame=None) -> Value:
        """A first-order morphism compiled by the existing emitter; its gates
        are imported on the block's lines and its routing relabels them. The
        producer's chart (`in_frame`, when the value carries one) is
        connected to the leaf's certified ingress: equal charts need nothing,
        otherwise the alignment is one exact basis permutation on the block's
        lines before the leaf's gates (the shared presentation is kept when
        the leaf's ingress is flexible: a distributor reports the chart it
        receives)."""
        from compile.to_pytket import _local_block, _free_names
        if _free_names(m):
            raise CutGraphRefusal(
                f"a morphism with free variables ({type(m).__name__}) is not a leaf block")
        dom, cod = type_of(m)
        entry = self._leaf_cache.get(id(m))
        if entry is None:
            sub = _local_block(m, ordinary_leaf=True)
            # Reuse local instructions only. The attachment, ingress match,
            # phase, fresh lines and owning sector belong to each occurrence.
            placed = sub.placed
            if placed is not None and placed.complete(sub.circuit):
                commands = tuple(placed.steps)
            else:
                commands = tuple((cmd.op, tuple(q.index[0] for q in cmd.qubits))
                                 for cmd in sub.circuit.get_commands())
            entry = (m, sub, commands)
            self._leaf_cache[id(m)] = entry
        _, sub, commands = entry
        n = sub.circuit.n_qubits
        sub_in = sub.input_frame
        if sub_in is None:
            raise CutGraphRefusal(f"leaf {type(m).__name__}: the emitter issued no ingress chart")
        if in_frame is None and lines:
            raise CutGraphRefusal(f"leaf {type(m).__name__}: the operand presents no chart")
        # the leaf's certified ingress is a fixed consumer face: the cut
        # transport carries the producer's face onto it, whatever the two
        # spans (a narrower producer is extended by reserved |0> lines, a
        # wider one leaves its extra lines at |0> as leftovers)
        if lines:
            placed = self.to_face(lines, in_frame, sub_in, sector, f"leaf {type(m).__name__}").placed
        else:
            placed = []
        block = list(placed) + [self.fresh(f"leaf:{type(m).__name__}[{i}]")
                                for i in range(n - len(placed))]
        for op, qs in commands:
            self.emit(("op", op), [block[q] for q in qs], sector)
        if abs(float(sub.circuit.phase)) > 1e-12:
            self.emit(("phase", float(sub.circuit.phase) * math.pi), [], sector)
        out = [block[q] for q in sub.perm.new_to_old]
        fr = sub.output_frame
        if fr is None:
            raise CutGraphRefusal(f"leaf {type(m).__name__}: the emitter issued no egress chart")
        from compile.frames import apply_wire_perm
        # the leaf's chart is issued in its raw coordinates with the routing
        # pending; `out` lists the lines in routed order, so the chart over
        # `out` is the raw chart transported by that routing
        nto = list(sub.perm.new_to_old)
        out_fr = fr if nto == list(range(n)) else apply_wire_perm(fr, nto)
        # the whole issued egress is the value's face, whatever its span: a
        # distributor's shared layout may be wider or narrower than the
        # result type's canonical chart; a fixed consumer or the export takes
        # it through the cut transport
        return self.value_from_lines(cod, out[:out_fr.n_qubits], out_fr)

    # ---- source constructors ----------------------------------------------
    def lower_value(self, t, env: dict, sector: Sector, *, inp: Optional[Value] = None) -> Value:
        """Lower an expression in its bindings and, for a morphism, on its
        own input. A closure call or deferred callback has no ambient input."""
        if isinstance(t, (Var, FunVar)):
            if t.name not in env:
                raise CutGraphRefusal(f"unbound variable {t.name!r}")
            return env[t.name]
        if isinstance(t, Pair):
            left, right = self._operand_inputs(t, inp, sector)
            return PairV(self.lower_value(t.fst, env, sector, inp=left),
                         self.lower_value(t.snd, env, sector, inp=right))
        if isinstance(t, LetPair):
            pair_in, body_in = self._operand_inputs(t, inp, sector)
            v = self.lower_value(t.pair, env, sector, inp=pair_in)
            vx, vy = self.split(v, t.ty_x, t.ty_y, sector)
            env2 = dict(env)
            env2[t.x], env2[t.y] = vx, vy
            return self.lower_value(t.body, env2, sector, inp=body_in)
        if isinstance(t, Lam):
            return Fun(closure=(t, dict(env)), ty=Arrow(t.dom, t.cod), label=t.name,
                       captured_input=inp)
        if isinstance(t, Apply):
            head, arg = self._operand_inputs(t, inp, sector)
            f = self.lower_value(t.f, env, sector, inp=head)
            a = self.lower_value(t.arg, env, sector, inp=arg)
            receipt = ((isinstance(f, Fun) and f.dom_port is not None and f.ty is not None)
                       or (isinstance(f, Promise) and f.ty is not None))
            if not receipt:
                return self.apply(f, a, sector)
            # the ingress is read before the cut's connections draw anything;
            # the matches those connections draw belong to this occurrence
            ing = self.one_factor_per_line(
                self.typed_factors(f, f.ty, sector) + self.typed_factors(a, f.ty.dom, sector),
                "appcut ingress")
            owner = []
            with self.owning(owner):
                res = self.apply(f, a, sector)
            self.record_cut(t, "appcut", [], [(res, f.ty.cod)], sector)
            self.cuts[-1]["ingress"] = ing
            self.cuts[-1]["transports"] = owner
            return res
        if isinstance(t, Capture):
            return self.lower_capture(t, env, sector, inp=inp)
        if isinstance(t, HandleFamily):
            return self.lower_family(t, env, sector, inp=inp)
        if isinstance(t, CasePar):
            return self.lower_casepar(t, env, sector, inp=inp)
        if isinstance(t, Seq):
            from compile.caseplan import plan_of
            sealed = self._sealed_case_plans.get(id(t))
            if sealed is not None:
                return self.lower_case(sealed[1], env, sector, inp=inp, structural_closed_arms=True)
            plan = plan_of(t)
            if plan is not None:
                return self.lower_case(plan, env, sector, inp=inp)
            v = self.lower_value(t.f, env, sector, inp=inp)
            return self.lower_on_input(t.g, v, env, sector)
        if isinstance(t, Id) and isinstance(t.ty, Unit):
            return UnitV()
        dom, _cod = type_of(t)
        if isinstance(dom, Unit):
            return self.morph(t, UnitV(), env, sector)
        if inp is not None:
            return self.morph(t, inp, env, sector)
        raise CutGraphRefusal(f"{type(t).__name__} is not a value term here: {str(t)[:160]}")

    def lower_capture(self, t: Capture, env, sector, *, inp=None) -> Value:
        """d(X) for X : (P -o Q) -o R: X is applied to the hole, a function
        whose dom cells receive the question and whose cod placeholders are
        the continuation's input; the result is (P, Q -o R). X may be a lambda
        or any term of that type (an abstract function: the connection then
        delivers the hole's answer into X's answer port)."""
        X = self.lower_value(t.term, env, sector, inp=inp)
        x_ingress = self.typed_factors(X, Arrow(Arrow(t.p, t.q), t.r), sector)
        owner = []
        label = t.term.name if isinstance(t.term, Lam) else "hole"
        cells = [Cell(None, label=f"{label}.q[{i}]", local_to=sector) for i in range(width(t.p))]
        delivery = None
        if _operation_product(t.q):
            occurrence = self._occurrences.get(id(t), 0)
            self._occurrences[id(t)] = occurrence + 1
            key = (id(t), occurrence)
            delivery = _Delivery(key, sector, self._plans.get(key))
        specialized = delivery is not None and delivery.plan is not None
        if specialized:
            answer = delivery.value(self, t.q)
        else:
            cod_phs = [self.placeholder(f"{label}.a[{i}]") for i in range(width(t.q))]
            answer = self.value_from_lines(t.q, cod_phs, local_to=sector)
        hole = Fun(dom_port=self.port_from_cells(t.p, cells),
                   result=answer, ty=Arrow(t.p, t.q),
                   label=f"hole {label}")
        with self.owning(owner):
            r = self.apply(X, hole, sector)
        q_lines = [self.cell_line(c, sector) for c in cells]
        if any(l is None for l in q_lines):
            raise CutGraphRefusal(
                f"Capture: the captured computation never applies its hole "
                f"(no question delivered)")
        p_val = self.port_value(hole.dom_port, t.p, sector)
        # In the second pass the delivery itself is the typed sink. Its
        # argument is pure code, so it contributes no physical factors.
        sink = delivery if specialized else self.sink_for(answer, sector, t.q)
        k = Fun(dom_port=sink, result=r, ty=Arrow(t.q, t.r), label=f"continuation {label}")
        if delivery is not None:
            self._deliveries[k] = delivery
        out = PairV(p_val, k)
        self.record_cut(t, "capture:result", [], [(out, Ten(t.p, Arrow(t.q, t.r)))], sector)
        self.cuts[-1]["ingress"] = x_ingress
        self.cuts[-1]["transports"] = owner
        return out

    def port_value(self, port, ty, sector: Sector) -> Value:
        """the value a flexible port received: its cells' lines with the
        chart the face adopted"""
        if isinstance(port, PortLeaf):
            lines = [self.cell_line(c, sector) for c in port.cells]
            if isinstance(ty, Unit) or not lines:
                return UnitV()
            return Data(lines, port.frame)
        if isinstance(port, PortPair) and isinstance(ty, Ten):
            return PairV(self.port_value(port.left, ty.left, sector),
                         self.port_value(port.right, ty.right, sector))
        raise CutGraphRefusal("port_value: unsupported port shape")

    def sink_for(self, v: Value, sector, ty=None) -> object:
        """The port tree through which a later argument supplies a value the
        body already used (a hole's answer, a case exit's common argument):
        a data value binds its placeholders; a callable value is a
        function-shaped sink -- the argument function is applied to the
        question the body supplied (`question_value`: what the body
        delivered into the value's domain cells, and through an arrow in
        that domain, the function the body's operand must be) and its answer
        binds the placeholders. The polarity reverses at every arrow, so the
        signed type is followed recursively and never flattened."""
        if isinstance(v, Data):
            return PortLeaf([PlaceholderCell(l) for l in v.lines], ty=ty, fixed=False)
        if isinstance(v, UnitV):
            return PortLeaf([], ty=ty, fixed=False)
        if isinstance(v, PairV):
            lt = ty.left if isinstance(ty, Ten) else None
            rt = ty.right if isinstance(ty, Ten) else None
            return PortPair(self.sink_for(v.fst, sector, lt), self.sink_for(v.snd, sector, rt))
        if isinstance(v, Promise) and v.value is not None:
            return self.sink_for(v.value, sector, ty)
        if isinstance(v, Fun) and v.dom_port is not None:
            fty = ty if isinstance(ty, Arrow) else v.ty
            return PortArrow(self.question_value(v.dom_port, sector),
                             self.sink_for(v.result, sector, fty.cod if fty is not None else None),
                             ty=fty)
        raise CutGraphRefusal("a continuation's input of this shape is not supported")

    def question_value(self, port, sector) -> Value:
        """the value the body supplied through a port: the lines it delivered
        into the cells; through an arrow, the function the operand must be
        (its domain receives what the body's operand received, its result is
        what the body's operand answered)"""
        if isinstance(port, PortLeaf):
            lines = []
            for c in port.cells:
                ln = self.cell_line(c, sector)
                if ln is None:
                    raise CutGraphRefusal(
                        f"the port {c.label!r} received no delivery; its question is open")
                lines.append(ln)
            from compile.frames import canonical_frame
            fr = port.frame if not port.fixed else (canonical_frame(port.ty) if port.ty is not None else None)
            return Data(lines, fr)
        if isinstance(port, PortPair):
            return PairV(self.question_value(port.left, sector),
                         self.question_value(port.right, sector))
        if isinstance(port, PortArrow):
            if port in sector.callbacks:
                return sector.callbacks.pop(port)
            qty = port.ty.dom if port.ty is not None else None
            return Fun(dom_port=self.sink_for(port.question, sector, qty),
                       result=self.question_value(port.answer, sector),
                       ty=port.ty, label="question")
        raise CutGraphRefusal("unknown port")

    def lower_family(self, t: HandleFamily, env, sector, *, inp=None) -> Value:
        inputs = self._operand_inputs(t, inp, sector)
        ifaces, promises = [], []
        for i, (u, a_ty, b_ty, k_ty) in enumerate(zip(t.providers, t.a_tys, t.b_tys, t.k_tys)):
            prov = self.lower_value(u, env, sector, inp=inputs[i])
            prom = Promise(k_ty, sector, label=f"K_{i}")
            promises.append(prom)
            ifaces.append(Fun(call=(prov, b_ty, k_ty, prom), ty=Arrow(a_ty, b_ty),
                              label=f"interface {i}"))
        client = self.lower_value(t.client, env, sector, inp=inputs[-1])
        # the interface tuple and the extras tree follow the declared shapes
        # (the descriptor's association), not a fixed comb
        f_shape = t.client.dom if isinstance(t.client, Lam) else type_of(t.client)[1].dom
        provs = [f.call[0] for f in ifaces]
        ing = []
        for pv, a, b, k in zip(provs, t.a_tys, t.b_tys, t.k_tys):
            ing.extend(self.typed_factors(pv, Arrow(a, Ten(b, k)), sector))
        ing.extend(self.typed_factors(client, Arrow(f_shape, t.c_ty), sector))
        owner = []
        with self.owning(owner):
            c_val = self.apply(client, _shape_tree(f_shape, ifaces), sector)
        k_shape = type_of(t)[1].right
        out = PairV(c_val, _shape_tree(k_shape, promises))
        self.record_cut(t, "family", [], [(out, type_of(t)[1])], sector)
        self.cuts[-1]["ingress"] = ing
        self.cuts[-1]["transports"] = owner
        return out

    # ---- coherent case -------------------------------------------------------
    def _next_decision(self) -> int:
        self._decisions += 1
        return self._decisions

    def lower_casepar(self, t: CasePar, env, sector, *, inp=None) -> Value:
        """Package the certified case in the ordinary sink lambda."""
        from compile.caseplan import certify_casepar
        from compile.to_pytket import _all_names, _fresh_name

        plan = certify_casepar(t)
        b, a = plan.sum_ty, plan.c_ty
        case = Seq(t.case.f, t.case.g)
        self._sealed_case_plans[id(case)] = (case, plan)
        avoid = _all_names(case)
        sink, scrutinee, answer, returned_unit, result = (
            _fresh_name(f"casepar_{name}", avoid)
            for name in ("sink", "scrutinee", "answer", "unit", "result")
        )
        unit = Unit()
        sink_ty = Arrow(b, unit)
        # Calling or exporting the ordinary lambda supplies a typed sink.
        # Its unit return has no ports, so projecting the answer draws
        # no wiring or gates.
        continuation = LetPair(
            returned_unit, result, unit, a,
            Pair(Apply(Var(sink, sink_ty), Var(scrutinee, b)), Var(answer, a)),
            Var(result, a),
        )
        body = LetPair(scrutinee, answer, b, a, case, continuation)
        return self.lower_value(Lam(sink, sink_ty, a, body), env, sector, inp=inp)

    def lower_case(self, plan, env, sector, *, inp=None, structural_closed_arms=False) -> Value:
        """A certified Source case plan (compile.caseplan). The scrutinee's
        ISSUED chart gives the legal rows per summand leaf; the selector is
        read on the scrutinee wires whose bit is constant within every leaf
        and separates the leaves (tag-only controls), and otherwise on the
        complete legal row (exact controls); either way the guard reads the
        scrutinee's through path, disjoint from the arm's targets. One sector
        per selector word of each arm's leaves, under this case's decision
        occurrence; each arm is lowered over the same bindings and receives
        (context, summand payload) -- the certified encoding returns the
        payload untouched, so the lines it is handed return to the same
        wires; the exit joins the C results onto one slot, reconciles the
        port cells, settles the arms' extras once, and returns the
        scrutinee-through with its issued chart."""
        from compile.frames import canonical_frame
        v = self.lower_value(plan.head, env, sector, inp=inp)
        ctx_ty, sum_ty = plan.ctx_ty, plan.sum_ty
        if ctx_ty is None:
            # the context-free encoders: the whole operand is the scrutinee
            scr_v, ctx_v = v, None
        elif plan.sum_on_right:
            ctx_v, scr_v = self.split(v, ctx_ty, sum_ty, sector)
        else:
            scr_v, ctx_v = self.split(v, sum_ty, ctx_ty, sector)
        leaves = flatten_plus(sum_ty) if isinstance(sum_ty, Plus) else [sum_ty]
        tw, pw = tag_width(sum_ty), payload_width(sum_ty)
        if not isinstance(sum_ty, Plus):
            tw, pw = 0, width(sum_ty)
        decision = self._next_decision()
        res_sum_left, c_ty, sum_out_ty = plan.res_sum_left, plan.c_ty, plan.sum_out_ty
        # the certificate fixes the through path (sum_out_ty is sum_ty); the
        # scrutinee's ISSUED face is what passes through, whatever its span.
        # An OPEN scrutinee (a continuation's answer not yet supplied) is a
        # face the case must plan its guards on: the canonical chart is
        # recorded as this planner's DEMAND on the open lines, so the
        # eventual supplier is matched onto it before any line is bound
        scr_v = self.fix_open_components(scr_v, sum_ty, sector)
        scr_lines = self.lines_of(scr_v, sector)
        w_scr = len(scr_lines)
        scr_frame = self.joint_frame(scr_v, sector)
        if isinstance(scr_frame, Projection):
            raise CutGraphRefusal(
                "coherent case: the scrutinee is a component of a correlated joint chart (named refusal)")
        if scr_frame is None:
            raise CutGraphRefusal("coherent case: the scrutinee presents no chart")
        if scr_frame.n_qubits != w_scr:
            raise CutGraphRefusal(
                f"coherent case: the scrutinee's issued chart spans {scr_frame.n_qubits} wires on "
                f"{w_scr} lines")
        canonical_scr = same_ordered_codes(scr_frame.codes, canonical_frame(sum_ty).codes)
        if (structural_closed_arms and sum_ty == Plus(Unit(), Unit())
                and canonical_scr and len(scr_lines) == 1):
            answer = self.factor_consumer(plan, ctx_v, (scr_lines[0], decision), sector)
            if answer is not None:
                return PairV(scr_v, answer)
        leaf_rows: Dict[int, list] = {i: [] for i in range(len(leaves))}
        if scr_frame.sectors and scr_frame.n_qubits == w_scr:
            for sec_ in scr_frame.sectors:
                for i in sec_.tag_values:
                    leaf_rows.setdefault(i, []).extend(sec_.codes)
        else:
            # the rows of leaf i are its labels' codes in the frame's label order
            k = 0
            for i, leaf in enumerate(leaves):
                from compile.frames import semantic_dim
                d = semantic_dim(leaf)
                leaf_rows[i] = list(scr_frame.codes[k:k + d])
                k += d

        def bit(c, j):
            return (c >> (w_scr - 1 - j)) & 1
        # the selector: wires constant within each leaf; tag-only when they
        # separate the leaves, else the complete legal row
        const_wires = [j for j in range(w_scr)
                       if all(len({bit(c, j) for c in rows}) <= 1 for rows in leaf_rows.values() if rows)]
        words_of_leaf = {i: ({tuple(bit(rows[0], j) for j in const_wires)} if rows else set())
                         for i, rows in leaf_rows.items()}
        separates = len({w for ws in words_of_leaf.values() for w in ws}) == sum(1 for ws in words_of_leaf.values() if ws)
        if const_wires and separates:
            sel_wires = const_wires
            leaf_words = {i: sorted(ws) for i, ws in words_of_leaf.items()}
        else:
            sel_wires = list(range(w_scr))
            leaf_words = {i: sorted({tuple(bit(c, j) for j in sel_wires) for c in rows})
                          for i, rows in leaf_rows.items()}
        sel_lines = [scr_lines[j] for j in sel_wires]
        non_sel = [scr_lines[j] for j in range(w_scr) if j not in sel_wires]
        sectors, c_vals, pay_outs, pay_dsts = [], [], [], []
        for arm in plan.arms:
            if (arm.count > 1 or not canonical_scr) and not arm.forwards_payload:
                raise CutGraphRefusal(
                    f"coherent case: the arm over leaves [{arm.offset}, {arm.offset + arm.count}) "
                    f"acts on its payload, which is not presented in the arm's own chart there "
                    f"(a certified payload transport is not implemented; named refusal)")
            wsub = width(arm.sub_ty)
            if arm.forwards_payload:
                # the arm returns its payload untouched: it is handed the
                # scrutinee's lines (its canonical count when the issued span
                # is canonical; the whole issued span otherwise -- the lines
                # come back to the same wires either way)
                if w_scr == width(sum_ty):
                    pay_src = (non_sel + [l for l in scr_lines if l not in non_sel])[:wsub]
                else:
                    pay_src = list(scr_lines) if wsub else []
            else:
                # a raw arm on a single canonical leaf: the leaf's own payload wires
                pay_src = scr_lines[tw:tw + wsub]
            for i in range(arm.offset, arm.offset + arm.count):
                for wv in leaf_words.get(i, []):
                    word = tuple((sel_lines[j], wv[j], decision) for j in range(len(sel_wires)))
                    sec = Sector(sector.guard + word, parent=sector)
                    pay_v = (Data(list(pay_src), scr_frame) if w_scr != width(sum_ty) and wsub
                             else self.value_from_lines(arm.sub_ty, pay_src))
                    if ctx_v is None:
                        inp = pay_v
                    else:
                        inp = PairV(ctx_v, pay_v) if plan.sum_on_right else PairV(pay_v, ctx_v)
                    if structural_closed_arms and ctx_ty is None:
                        # The seal proves this arm is (Id, closed result).
                        # Keep callable results in their signed representation.
                        r = PairV(inp, self.lower_value(arm.term.snd, env, sec))
                    else:
                        r = self.lower_arm(arm.term, inp, env, sec)
                    out_ty = type_of(arm.term)[1]
                    if not isinstance(out_ty, Ten):
                        raise CutGraphRefusal("coherent case: an arm's result is not a pair")
                    a, b = self.split(r, out_ty.left, out_ty.right, sec)
                    pay_o, c_o = (a, b) if res_sum_left else (b, a)
                    sectors.append(sec)
                    c_vals.append(c_o)
                    pay_outs.append(pay_o)
                    pay_dsts.append(list(pay_src))
        if not sectors:
            raise CutGraphRefusal("coherent case: no legal row selects an arm")
        # the scrutinee-through: each arm's payload back on the wires it came
        # from (in the enclosing placement)
        for sec, pay_o, dst_lines in zip(sectors, pay_outs, pay_dsts):
            for src, dst in zip(self.lines_of(pay_o, sec), dst_lines):
                self.transport(src, dst, sec, sector)
        joined_c = self.join_alternatives(sectors, c_vals, c_ty, sector)
        scr_out = Data(list(scr_lines), scr_frame)
        return PairV(scr_out, joined_c) if res_sum_left else PairV(joined_c, scr_out)

    def _closed_code(self, value, *, local=False):
        """Check the free bindings, including implicit inputs. A choice
        contains references to the current graph's selectors. It can be
        forwarded locally, but cannot cross the discovery boundary. Never
        carry live data, abstract ports or unsettled promises as code."""
        if isinstance(value, UnitV):
            return ()
        if isinstance(value, PairV):
            left = self._closed_code(value.fst, local=local)
            right = self._closed_code(value.snd, local=local)
            return None if left is None or right is None else (left, right)
        if not isinstance(value, Fun):
            return None
        if local and value.choice is not None:
            return value
        if value.closure is None:
            return None
        key = value, local
        if key not in self._closed_values:
            lam, env = value.closure
            captures = tuple((n, self._closed_code(env.get(n), local=local))
                             for n in sorted(_captured_types(lam)))
            arg = self._closed_code(value.captured_input, local=local)
            static = (value.captured_input is None or arg is not None)
            static = static and all(code is not None for _, code in captures)
            self._closed_values[key] = _ClosedLambda(lam, captures, arg) if static else None
        return self._closed_values[key]

    def _join_callbacks(self, sectors, parent):
        """Keep the function choice intact up to its application.
        Each alternative supplies one value at this typed port. Use just
        the new guard suffix. Outer cases will contribute their own words
        and the final caller contributes the use-site guards."""
        ports = dict.fromkeys(p for sec in sectors for p in sec.callbacks)
        for port in ports:
            if not all(port in sec.callbacks for sec in sectors):
                # An alternative has a live signed operand. Complete the
                # closed arms on the same physical ports before this exit.
                for sec in sectors:
                    if port in sec.callbacks:
                        self.connect(sec.callbacks.pop(port), port, sec, defer=False)
                continue
            choices = []
            for sec in sectors:
                word = sec.guard[len(parent.guard):]
                self._reserve_reads(parent, word)
                choices.append((word, sec.callbacks.pop(port)))
            if port in parent.callbacks:
                raise CutGraphRefusal("captured callback supplied twice in one sector")
            parent.callbacks[port] = Fun(ty=port.ty, label="captured choice", choice=choices)

    def join_alternatives(self, sectors, c_vals, c_ty, sector):
        """Join the returned value, questions, and enclosing obligations."""
        self._join_callbacks(sectors, sector)
        boundary = CaseExit(sectors)
        joined_c = self.join(c_vals, boundary, c_ty)
        self.issue_joined_face(joined_c, sector)
        # calls settled inside the alternatives: one value for the enclosing
        # scope, joined like the result (a call settled in one alternative and
        # still owed in the other has no single settlement: named refusal)
        settlements, done = [], []
        while True:
            proms = []
            for sec in sectors:
                for prom, _v in sec.settled:
                    if prom not in proms and prom not in done:
                        proms.append(prom)
            if not proms:
                break
            for prom in proms:
                done.append(prom)
                vals = []
                for sec in sectors:
                    mine = [val for pr, val in sec.settled if pr is prom]
                    if len(mine) != 1:
                        raise CutGraphRefusal(
                            f"coherent case: the extra {prom.label} is settled in one "
                            f"alternative and not in the other (named refusal)")
                    vals.append(mine[0])
                joined = self.join(vals, boundary, prom.ty)
                self.issue_joined_face(joined, sector)
                settlements.append((prom, joined))
        self.reconcile_cells(boundary, sector)
        for fun, arg in boundary.sinks:
            # The first sector supplies the common contents, including
            # argument cells whose lifetime ends at this decision.
            fun.dom_port = self.sink_for(arg, sectors[0], fun.ty.dom)
        for prom, val in settlements:
            self.settle_in(prom, val, sector)
        return joined_c

    def factor_consumer(self, plan, ctx, guard, sector):
        """case b { k f0 ... | k f1 ... } = k (choose b f0 f1) ...

        Only the closed, linear wiring arguments vary. Each application
        sees one occurrence of the original decision. The caller owns the
        selector through face, and still delivers it to its sink once.
        """
        if not (isinstance(ctx, Fun) and ctx.closure is not None and
                plan.sum_on_right and plan.res_sum_left and len(plan.arms) == 2):
            return None
        # Complete the shared client on its existing inputs. Further
        # selector sinks are through ports, but a later operand could
        # change the placement of negative ports at the public boundary.
        # Leave those clients to the ordinary completed-arm join.
        from typing_.check import _has_arrow
        out = plan.c_ty
        while isinstance(out, Arrow):
            if not (isinstance(out.dom, Arrow) and isinstance(out.dom.cod, Unit)
                    and not _has_arrow(out.dom.dom)):
                return None
            out = out.cod

        def arguments(arm):
            t = arm.term
            if not (isinstance(t, LetPair) and isinstance(t.body, Pair) and
                    t.x != t.y and isinstance(t.body.fst, Var) and t.body.fst.name == t.y):
                return []
            expr = t.body.snd
            args = []
            while isinstance(expr, Apply):
                args.append(expr.arg)
                expr = expr.f
            if not isinstance(expr, (Var, FunVar)) or expr.name != t.x:
                return []
            return args[::-1]

        def choose(zero, one):
            if isinstance(zero, Pair) and isinstance(one, Pair):
                left = choose(zero.fst, one.fst)
                right = choose(zero.snd, one.snd)
                if left is not None and right is not None:
                    return PairV(left, right)
                return None
            if not (isinstance(zero, Lam) and isinstance(one, Lam)
                    and zero.dom == zero.cod == one.dom == one.cod):
                return None
            from compile.linear_wiring import permutation
            if permutation(zero) is None or permutation(one) is None:
                return None
            tag, decision = guard
            ty = Arrow(zero.dom, zero.cod)
            return Fun(ty=ty, label="selected wiring", choice=[
                (((tag, bit, decision),), Fun(closure=(term, {}), ty=ty))
                for bit, term in enumerate((zero, one))])

        a, b = map(arguments, plan.arms)
        if not a or len(a) != len(b):
            return None
        inputs = [choose(x, y) for x, y in zip(a, b)]
        if any(v is None for v in inputs):
            return None
        for arg in inputs:
            ctx = self.apply(ctx, arg, sector)
        return ctx


    def lower_arm(self, arm, inp: Value, env, sec: Sector) -> Value:
        """A Source alternative over its leaf: `let (a, b) = <input> in body`,
        a lambda, or a morphism of the leaf's pair."""
        if isinstance(arm, LetPair) and isinstance(arm.pair, Id):
            vx, vy = self.split(inp, arm.ty_x, arm.ty_y, sec)
            env2 = dict(env)
            env2[arm.x], env2[arm.y] = vx, vy
            return self.lower_value(arm.body, env2, sec)
        if isinstance(arm, Lam):
            env2 = dict(env)
            env2[arm.name] = inp
            return self.lower_value(arm.body, env2, sec)
        return self.lower_on_input(arm, inp, env, sec)

    def join(self, vals, boundary: CaseExit, ty) -> Value:
        """The sectors' values as one value on the first sector's carrier:
        data lines of the other sectors are transported (controlled swaps
        under their words) onto the first sector's lines; a function is
        completed on a common argument carrier (placeholders) in every
        sector -- its full connected boundary, captured dependencies and
        provider cuts included -- and the results joined in turn; the
        exported function is open: its domain port is the sink of that
        common argument, its result the joined result."""
        sectors = boundary.sectors
        vs = [v.value if isinstance(v, Promise) and v.value is not None else v for v in vals]
        v0 = vs[0]
        if isinstance(v0, UnitV):
            return v0
        if isinstance(ty, Ten):
            parts = [self.split(v, ty.left, ty.right, sec) for v, sec in zip(vs, sectors)]
            # A genuinely joint first-order presentation must meet the other
            # arm at its whole typed face, even if its callers can project it.
            if not any(self._projection(child) is not None
                       for pair in parts for child in pair):
                return PairV(self.join([left for left, _ in parts], boundary, ty.left),
                             self.join([right for _, right in parts], boundary, ty.right))
        if isinstance(v0, Fun) or any(isinstance(v, Fun) for v in vs):
            if not all(isinstance(v, Fun) for v in vs):
                raise CutGraphRefusal("coherent case: the alternatives' results have different shapes")
            return self.join_functions(vs, boundary)
        # the common typed boundary of the arm results: the first sector's
        # issued face on the widest issued span (reserved |0> lines extend a
        # narrower first arm); every other arm is carried onto that face by
        # the cut transport under its own word, on its own lines, and then
        # transported onto the common qubits -- its extra coordinates stay at
        # |0> as the join's residual
        from compile.frames import with_spectators
        # Any open result the join reads has a demand at its certified result
        # type. A later supply must meet it before the guarded join runs.
        vs = [self.fix_open_components(v, ty, sec) if self.joint_frame(v, sec) is None else v
              for v, sec in zip(vs, sectors)]
        lines0 = list(self.lines_of(vs[0], sectors[0]))
        frames = [self.joint_frame(v, sec) for v, sec in zip(vs, sectors)]
        others = [self.lines_of(v, sec) for v, sec in zip(vs[1:], sectors[1:])]
        n_common = max([len(lines0)] + [len(ls) for ls in others])
        if n_common > len(lines0):
            if frames[0] is None or isinstance(frames[0], Projection):
                raise CutGraphRefusal(
                    "coherent case: the alternatives' results have different widths and the "
                    "first presents no chart to extend (named refusal)")
            lines0 = lines0 + [self.fresh(f"reserved:join[{i}]") for i in range(n_common - len(lines0))]
            frames[0] = with_spectators(frames[0], n_common, residual_name="reserved", role="residual")
        common = frames[0]
        for lines, sec, fr in zip(others, sectors[1:], frames[1:]):
            lines = list(lines)
            differs = (len(lines) != n_common
                       or (fr is not None and common is not None and not same_ordered_codes(fr.codes, common.codes)))
            if differs:
                if fr is None or common is None:
                    raise CutGraphRefusal(
                        "coherent case: the alternatives' results have different widths and present "
                        "no charts to match (named refusal)")
                lines = list(self.to_face(lines, fr, common, sec, "coherent case: join").placed)
            for src, dst in zip(lines, lines0):
                self.transport(src, dst, sec, sectors[0])
        out = Data(lines0)
        if common is not None and all(f is not None for f in frames):
            out.frame = common
        return out

    def issue_joined_face(self, value, sector):
        """Publish the chart after a coherent join, at the scope that sees it.
        Each arm's own transport still records its sector and physical wires;
        its chart is an intermediate view, not an enclosing cut's egress."""
        owner = self.current_owner()
        frame = self.joint_frame(value, sector) if owner is not None else None
        if frame is None or isinstance(frame, Projection):
            return
        physical = tuple(self.qline(sector, line) for line in self.lines_of(value, sector))
        owner.append(JoinedFace(physical, frame, sector))

    def join_functions(self, funs, boundary: CaseExit) -> Value:
        if all(f is funs[0] for f in funs):
            return funs[0]
        ty = next((f.ty for f in funs if f.ty is not None), None)
        if ty is None:
            raise CutGraphRefusal("coherent case: a function leaving the block has no recorded type")
        label = funs[0].label or "exit"
        phs = [self.placeholder(f"exit:{label}[{i}]") for i in range(width(ty.dom))]
        boundary.arguments.update(phs)
        for ph in phs:
            self.exit_inputs[ph] = ExitInput(ph, boundary.sectors[0].parent)
        arg = self.value_from_lines(ty.dom, phs)
        results = [self.apply(f, arg, sec) for f, sec in zip(funs, boundary.sectors)]
        joined = self.join(results, boundary, ty.cod)
        out = Fun(dom_port=None, result=joined, ty=ty, label=f"exit {label}")
        # the sink reads the cells' common contents: filled after the exit
        # reconciles them
        boundary.sinks.append((out, arg))
        return out

    def reconcile_cells(self, boundary: CaseExit, sector: Sector):
        """Join the deliveries to each port. Only imports go back to the
        parent. Ownership uses the original endpoint identity, even when
        that endpoint is now bound to another physical line."""
        sectors = boundary.sectors
        s0 = sectors[0]
        cells = dict.fromkeys(c for sec in sectors for c in sec.touched)
        pending = []
        for c in cells:
            common = self.cell_line(c, s0)
            if common is None:
                # a cell created inside another arm (a hole's question): no
                # position of the common boundary
                continue
            for sec in sectors[1:]:
                mine = self.cell_line(c, sec)
                if mine is not None and mine is not common:
                    self.transport(mine, common, sec, s0)
            if isinstance(c, ExitInput) and sector is c.scope:
                # The transports above precede the previously suspended
                # question chain. Bind it once on the common carrier.
                pending.append((c.port, common))
            elif c.neutral not in boundary.arguments and common is not self.cell_line(c, sector):
                self.set_cell(c, common, sector)

        # The chosen carrier is the first arm's *placed* carrier.
        # The parent needs it before it connects any suspended input.
        sector.adopt_placement(s0)
        # Finish both face permutations before connecting them. In a
        # concrete function a path can connect an input to an output.
        # Early binding would fold the already planned output permutation
        # into the remaining input transports.
        for port, line in pending:
            self.bind_placeholder(port, line, sector)

    def transport(self, src: Line, dst: Line, sec: Sector, s0: Sector):
        """In sector `sec`, the line `src` must end on the qubit where `dst`
        sits in `s0`: a controlled SWAP under `sec`'s tag words."""
        p_src = self.qline(sec, src)
        p_dst = self.qline(s0, dst)
        if p_src is p_dst:
            return
        guard = self._guard(sec)
        cmd = Command(("swap",), [p_src, p_dst], guard)
        self._record(cmd)
        sec.moves.append((p_src, p_dst))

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
                # a merged command sits on the timelines of both occurrences
                # it replaced; on one chain it is one event, at the first.
                # Any other command met twice on a chain is a real cycle (a
                # gate whose two ports were made one qubit) and stays twice
                # for the verifier to refuse.
                if not (item.merged and any(x is item for x in out)):
                    out.append(item)
            elif item[0] == "guard":
                cmd, t = item[1], item[2]
                if any(g is t for g, _b, _o in cmd.guard) \
                        and not (cmd.merged and any(x is cmd for x in out)):
                    out.append(cmd)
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
        """two guards can hold together (no decision's word differs; the same
        line at two decision occurrences is two decisions)"""
        d1 = _guard_word(g1)
        d2 = _guard_word(g2)
        return all(d2.get(k, b) == b for k, b in d1.items())

    @staticmethod
    def within(g_cmd, g_sector) -> bool:
        """the command's sector lies within the given sector"""
        d = _guard_word(g_cmd)
        return all(d.get((id(t), o)) == b for t, b, o in g_sector)

    @staticmethod
    def _supply_windows(chains, supplies):
        """A later arm prepares an earlier placeholder. In this interval
        the expanded timeline is only recording order. Scheduling reverses
        the edges from the pending chain to its guarded preparation."""
        for ph_id, guard, stop in supplies:
            if ph_id in chains:
                start, end = chains[ph_id]
                if start < end < stop:
                    yield start, end, stop, guard

    def _command_dependencies(self, roots: List[Line], *, unconditional_only=False):
        succ: Dict[int, set] = {
            cmd.seq: set() for cmd in self.commands
            if cmd is not None and (not unconditional_only or not cmd.guard)
        }
        for r in roots:
            seq, chains, supplies = [], {}, []
            self.expand(r, seq, chains, supplies, set(), unconditional_only=unconditional_only)
            if unconditional_only or (not supplies and all(not c.guard for c in seq)):
                # Adjacent unconditional events give the full transitive
                # order on this chain. A repeated event is a self-loop.
                order = [cmd.seq for cmd in seq if not cmd.guard]
                for a, b in zip(order, order[1:]):
                    succ[a].add(b)
                continue
            # A guard is a read. Two reads of the same decision add no
            # order on this wire. Their target lines may require opposite
            # orders on the positive and negative parts of a signed cut.
            # Retain order around every write, across decision occurrences,
            # and for repeated incidences of the very same command.
            reads = []
            for cmd in seq:
                writes = any(self.resolve(line) is r for line in cmd.phys)
                reads.append(set() if writes else {
                    occ for line, _bit, occ in cmd.guard if self.resolve(line) is r
                })
            # A stable read-only selector with distinct commands and no
            # supplies contributes no edges. Avoid quadratic enumeration.
            if (not supplies and reads and set.intersection(*reads)
                    and len({cmd.seq for cmd in seq}) == len(seq)):
                continue
            pairs = _ordered_pairs(seq, reads)
            if not supplies:
                for a, b in pairs:
                    succ[seq[a].seq].add(seq[b].seq)
                continue
            edges = set(pairs)
            for start, end, idx, guard in self._supply_windows(chains, supplies):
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

    def schedule(self, roots: List[Line], *, merge=True) -> List[Command]:
        # Expand read groups once, before either scheduling or merging.
        # The early unconditional verifier ignores these guarded events.
        for line in set(self._guard_sources.values()):
            timeline = []
            for entry in line.timeline:
                if isinstance(entry, tuple) and entry[0] == "reads":
                    timeline.extend(entry[1])
                else:
                    timeline.append(entry)
            line.timeline = timeline
        if merge:
            self.merge_partners(roots)
        order = self._sort_commands(self._command_dependencies(roots))
        commands = [self.commands[seq] for seq in order]
        return self.hoist_common(commands) if merge else commands

    @staticmethod
    def _cmd_key(c: Command, resolve):
        kind = c.op[0]
        if kind == "gate":
            what = (c.op[1], tuple(c.op[2]))
        elif kind == "op":
            op = c.op[1]
            try:
                what = (op.type, tuple(float(x) for x in op.params))
            except Exception:  # noqa: BLE001 -- a box without a parameter list
                what = ("box", id(op))
        elif kind == "phase":
            what = (c.op[1],)
        else:
            what = ()
        return (kind, what, tuple(id(resolve(q)) for q in c.phys))

    def merge_partners(self, roots: List[Line]):
        """Shared-call hoisting on the recorded graph, before the order is
        chosen: two identical commands (same gate, same resolved qubits)
        under tag words that differ only in their last bit are one command
        under the common word when, on every chain holding both, everything
        between them lies in a sector disjoint from the later one's (and so
        commutes with it) and no guarded supply intervenes. The merged command
        keeps the earlier position; its occurrences as a guard on the
        released tag disappear, so a command the exported value applies to
        the tag itself is no longer controlled by its own target."""
        def live():
            return [c for c in self.commands if c is not None and c.guard
                    and c.op[0] in ("gate", "op", "phase")]
        while True:
            chains = []
            deferred = set()
            for r in roots:
                seq, ch, sup = [], {}, []
                self.expand(r, seq, ch, sup, set())
                chains.append((seq, [idx for _ph, _g, idx in sup]))
                # Removing a guard can change which commands prepare the
                # pending chain, even if the two copies are consecutive.
                # Leave these commands to hoist_common after scheduling.
                for start, _, stop, _ in self._supply_windows(ch, sup):
                    deferred.update(c.seq for c in seq[start:stop])
            groups: Dict[tuple, list] = {}
            for c in live():
                if c.seq in deferred:
                    continue
                t, b, o = c.guard[-1]
                prefix = tuple((id(self.resolve(g)), o2, bb) for g, bb, o2 in c.guard[:-1])
                groups.setdefault((self._cmd_key(c, self.resolve), prefix,
                                   (id(self.resolve(t)), o)), []).append(c)
            merged = False
            for key, cs in groups.items():
                zeros = [c for c in cs if c.guard[-1][1] == 0]
                ones = [c for c in cs if c.guard[-1][1] == 1]
                for c0 in zeros:
                    for c1 in ones:
                        if self._window_ok(c0, c1, chains):
                            self._merge(c0, c1)
                            merged = True
                            break
                    if merged:
                        break
                if merged:
                    break
            if not merged:
                return

    def _window_ok(self, c0: Command, c1: Command, chains) -> bool:
        """the later of the two may move up to the earlier's position: on
        every chain holding both, everything between them lies in a sector
        disjoint from the LATER one's (so commutes with it) and no guarded
        supply intervenes; the merged command then takes the earlier's slot
        on each chain (`_merge`)"""
        for seq, supplies in chains:
            i = next((k for k, x in enumerate(seq) if x is c0), None)
            j = next((k for k, x in enumerate(seq) if x is c1), None)
            if i is None or j is None:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            late = seq[hi]
            if any(lo < idx <= hi for idx in supplies):
                return False
            for k in range(lo + 1, hi):
                x = seq[k]
                if x is c0 or x is c1:
                    continue
                if self.compatible(x.guard, late.guard):
                    return False
        return True

    def _merge(self, c0: Command, c1: Command):
        """one command under the common word, at the EARLIER of the two
        occurrences on every timeline (the later one was shown to commute up
        to it); a guard occurrence on the released tag disappears"""
        m = Command(c0.op, list(c0.phys), list(c0.guard[:-1]), min(c0.seq, c1.seq), merged=True)

        def is_occ(e, c):
            return e is c or (isinstance(e, tuple) and e[0] == "guard" and e[1] is c)
        for ln in self.lines:
            out, placed = [], False
            for e in ln.timeline:
                if is_occ(e, c0) or is_occ(e, c1):
                    if placed:
                        continue
                    placed = True
                    if e is c0 or e is c1:
                        out.append(m)
                    else:
                        out.append(("guard", m, e[2]))
                else:
                    out.append(e)
            ln.timeline = out
        self.commands[c0.seq] = None
        self.commands[c1.seq] = None
        self.commands[m.seq] = m

    def hoist_common(self, order: List[Command]) -> List[Command]:
        """Shared-call hoisting (an optimization the architecture permits):
        two identical commands on the same qubits under tag words that differ
        only in the last bit are one command under the common guard -- the
        same connections, order and phase, drawn once -- provided the later
        one can be moved up to the earlier: every command between them that
        touches those qubits (or the tag) lies in a sector disjoint from the
        later one's, and so commutes with it. The pairing is greedy in
        schedule order (a peephole, not an optimal alignment)."""
        # Match sibling guards by decision and original line. Intervening
        # touches are physical, including aliases from continuation cuts.
        if not any(c.guard for c in order):
            return order

        buckets = {}
        own = [None] * len(order)
        partners = [None] * len(order)
        touched = [set() for _ in order]

        def index(i, c):
            touched[i] = {id(self.resolve(q)) for q in c.phys}
            touched[i].update(id(self.resolve(t)) for t, _, _ in c.guard)
            if not c.guard:
                return
            key = self._cmd_key(c, self.resolve)
            word = tuple((id(t), bit, occ) for t, bit, occ in c.guard)
            t, bit, occ = word[-1]
            other = word[:-1] + ((t, 1 - bit, occ),)
            own[i] = buckets.setdefault((key, word), [])
            partners[i] = buckets.setdefault((key, other), [])
            insort(own[i], i)

        def unindex(i):
            positions = own[i]
            positions.pop(bisect_left(positions, i))
            own[i] = partners[i] = None
            touched[i].clear()

        for i, c in enumerate(order):
            index(i, c)

        # Keep positions fixed. A merge can enable a pair earlier in
        # schedule order. Restart the same greedy search, updating only
        # the two affected entries. A blocker before the first matching
        # sibling also blocks every later sibling.
        removed = set()
        while True:
            for i, matches in enumerate(partners):
                if not matches or matches[-1] <= i:
                    continue
                j = matches[bisect_right(matches, i)]
                c = order[i]
                if any(touched[i] & touched[k] and (
                    self.compatible(order[k].guard, order[j].guard)
                    or self.compatible(order[k].guard, c.guard)
                ) for k in range(i + 1, j)):
                    continue
                unindex(i)
                unindex(j)
                removed.add(j)
                order[i] = Command(c.op, list(c.phys), list(c.guard[:-1]), c.seq)
                index(i, order[i])
                break
            else:
                if removed:
                    order[:] = [c for i, c in enumerate(order) if i not in removed]
                return order


class SignedPorts(Lowering):
    """Connect a public result to a typed consumer on its own carrier.

    The root cells record *both* directions of each cut. An output may
    itself ask a question, even inside a tensor or under another arrow.
    A structural regrouping moves values with their ports still attached.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.through = []

    def _offer(self, v, ty, lines, sector):
        self.connect(v, self.port_from_lines(ty, lines), sector)

    def export(self, v, sector, ty):
        # The input positions of an output arrow belong to its consumer.
        # Applying the function to that port (even for a plain returned
        # variable) accounts for all reversals under nested arrows.
        self.bundle = [self.new_line("input", f"out[{i}]") for i in range(width(ty))]
        self._offer(v, ty, self.bundle, sector)
        self.connections = {}
        for dst, src in self.through + [(line, cell.line) for line, cell in self.root_cells]:
            dst, src = self.resolve(dst), self.resolve(src)
            if dst in self.connections or src in self.connections:
                raise CutGraphRefusal("signed port is not linear")
            self.connections[dst] = src
            self.connections[src] = dst
        return [self.connections.get(line, line) for line in self.bundle]

    def input_connections(self, positions):
        # The return as well as the argument owns ports. Use both ends of
        # every connection so a permutation of the result reindexes its
        # inputs (including displaced idle channels) and its outputs together.
        return self.connections.items()

    def expose_questions(self, ty, result, offset):
        return {ln: offset + i for i, ln in enumerate(self.bundle)}

    def export_frame(self, v, ty, sector):
        from compile.frames import canonical_frame
        return canonical_frame(ty)


def _carrier_polarities(ty, positive=True):
    if isinstance(ty, Arrow):
        return _carrier_polarities(ty.dom, not positive) + _carrier_polarities(ty.cod, positive)
    if isinstance(ty, Ten):
        return _carrier_polarities(ty.left, positive) + _carrier_polarities(ty.right, positive)
    return [positive] * width(ty)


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


def _captured_types(lam) -> dict:
    """the types of the variables a lambda's body names freely"""
    from compile.to_pytket import _free_names, _subterms
    free = set(_free_names(lam))
    out = {}

    def walk(t):
        if isinstance(t, (Var, FunVar)) and t.name in free and t.name not in out:
            out[t.name] = t.ty
        for sub in _subterms(t):
            walk(sub)
    walk(lam.body)
    return out


def _seq_chain(t):
    if isinstance(t, Seq):
        return _seq_chain(t.f) + _seq_chain(t.g)
    return [t]


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def root_domains(term):
    """Domains of the exposed lambda spine, excluding returned functions."""
    domains = []
    while isinstance(term, Lam):
        domains.append(term.dom)
        term = term.body
    return tuple(domains)


def _elaborate(term, public_domains, explain, plans=None, factory=Lowering):
    low = factory(explain=explain, plans=plans)
    root = Sector()
    dom_ty, out_ty = type_of(term)
    # Freeze the calling convention before beta exposes any additional
    # lambdas. Their ports are part of the result, not extra root inputs.
    root_is_lam = bool(public_domains)
    if root_is_lam:
        # boundary exposure: a curried spine of lambdas at the root exposes
        # every binder on the public carrier in order ([dom_1 | dom_2 | ... |
        # cod]); the innermost body is the program
        inputs, env, body = [], {}, term
        for domain in public_domains:
            if not isinstance(body, Lam) or body.dom != domain:
                raise CutGraphRefusal("rewriting changed a public binder")
            lines = [low.new_line("input", f"in[{len(inputs) + i}]") for i in range(width(body.dom))]
            inputs.extend(lines)
            env[body.name] = low.value_from_lines(body.dom, lines)
            out_ty = body.cod
            body = body.body
        result = low.lower_value(body, env, root)
    else:
        # A morphism-shaped program consumes its domain in place.
        # Each independent subterm receives its own typed input.
        inputs = [low.new_line("input", f"in[{i}]") for i in range(width(dom_ty))]
        inp = low.value_from_lines(dom_ty, inputs)
        result = low.lower_on_input(term, inp, {}, root)
    res_lines = low.export(result, root, out_ty)
    return low, root, inputs, dom_ty, out_ty, result, res_lines


def render_commands(low, n, commands, *, materialize=False):
    """Render one scheduled interval. No gate may be factored across an
    intervening coherent change of the control register."""
    from pytket.circuit import Circuit, OpType, Op, QControlBox
    from compile.guarded_basis import emit_guarded_operation

    from compile.exchange_blocks import PlacedExchanges, factor_binary
    circ = Circuit(n)
    exchanges = PlacedExchanges(circ)

    def qidx(ln):
        return low.resolve(ln).qubit

    native1 = {OpType.X: OpType.CX, OpType.Z: OpType.CZ, OpType.H: OpType.CH,
               OpType.Y: OpType.CY, OpType.SWAP: OpType.CSWAP, OpType.CX: OpType.CCX,
               OpType.Rz: OpType.CRz, OpType.U1: OpType.CU1, OpType.Ry: OpType.CRy,
               OpType.Rx: OpType.CRx, OpType.S: OpType.CS, OpType.Sdg: OpType.CSdg}
    for cmd in commands:
        qs = [qidx(l) for l in cmd.phys]
        ctrls = [(qidx(t), b) for t, b, _o in cmd.guard]
        kind = cmd.op[0]
        if kind == "gate":
            op = Op.create(cmd.op[1], list(cmd.op[2]))
        elif kind == "swap":
            op = Op.create(OpType.SWAP)
        elif kind != "phase":
            op = cmd.op[1]
        # Leaf imports can carry a certified basis permutation under its
        # own controls. Keep those controls visible when adding a case guard.
        if (kind == "op" and op.type in (OpType.ToffoliBox, OpType.QControlBox)
                and ctrls and len({wire for wire, _ in ctrls}) == len(ctrls)
                and emit_guarded_operation(circ, op, qs, tuple(ctrls))):
            continue
        zeros = [q for q, b in ctrls if b == 0]
        for q in zeros:
            exchanges.native(circ, OpType.X, (q,))
        if kind == "phase":
            theta = cmd.op[1]
            if not ctrls:
                circ.add_phase(theta / math.pi)
            else:
                tq = [q for q, _b in ctrls]
                if len(tq) == 1:
                    exchanges.native(circ, OpType.U1, tq, theta / math.pi)
                elif len(tq) == 2:
                    exchanges.native(circ, OpType.CU1, tq, theta / math.pi)
                else:
                    exchanges.gate(circ, QControlBox(Op.create(OpType.U1, [theta / math.pi]),
                                                     len(tq) - 1), tq)
        else:
            cq = [q for q, _b in ctrls]
            if not ctrls and op.type == OpType.CSWAP:
                exchanges.emit(circ, *qs)
            elif len(ctrls) == 1 and op.type == OpType.SWAP:
                exchanges.emit(circ, cq[0], *qs)
            elif not ctrls:
                exchanges.gate(circ, op, qs)
            elif len(ctrls) == 1 and op.type in native1:
                exchanges.native(circ, native1[op.type], cq + qs, *op.params)
            elif len(ctrls) == 2 and op.type == OpType.X:
                exchanges.native(circ, OpType.CCX, cq + qs)
            else:
                exchanges.gate(circ, QControlBox(op, len(ctrls)), cq + qs)
        for q in reversed(zeros):
            exchanges.native(circ, OpType.X, (q,))

    return factor_binary(circ, fixed=materialize, placed=exchanges)


def compile_cutgraph(term, *, materialize=False, explain=False, artifacts=None,
                     public_domains=None, _factory=None):
    """Lower a closed program through the typed cut graph and emit it. When
    `artifacts` is a list, the issued cut receipts (capture results, family
    cuts, applications of open functions) are appended to it as Artifacts
    carrying their derived boundary charts in the coordinates of the circuit
    returned."""
    from backends.wiring import finish_wiring

    if public_domains is None:
        public_domains = root_domains(term)
    root_is_lam = bool(public_domains)
    if _factory is None:
        result_ty = type_of(term)[1]
        for _ in public_domains:
            result_ty = result_ty.cod
        # A curried result already exposes its arguments through the
        # existing question spine. A tensor can hold functions at any
        # depth. Give the whole result a typed consumer in that case.
        _factory = (SignedPorts if root_is_lam and isinstance(result_ty, Ten)
                    and has_arrow(result_ty) else Lowering)
    graph = _elaborate(term, public_domains, explain, factory=_factory)
    # Positive callbacks can be used before their suppliers are visited.
    # Specialize only when every delivery is closed. Mixed and open banks
    # continue on the ordinary signed ports. At most one replay, independent
    # of the number of callbacks. Verify the actual deliveries before emission.
    plans = {d.key: d.rows for d in graph[0]._deliveries.values() if d.valid and d.rows}
    if plans:
        graph = _elaborate(term, public_domains, explain, plans, _factory)
        checked = {d.key: d.rows for d in graph[0]._deliveries.values()
                   if d.valid and d.plan is not None}
        if checked != plans:
            raise CutGraphRefusal("capture: supplied callbacks changed during elaboration")
    low, root, inputs, dom_ty, out_ty, result, res_lines = graph
    n_in = len(inputs)
    questions = low.expose_questions(out_ty, res_lines, n_in) if root_is_lam else {}
    # Only the remaining open inputs may use a port's own idle line.
    # This includes continuations stored inside a returned value.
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

    # Keep the root inputs first. Implicit questions reserve their public
    # positions even on a gate-free path. Remaining live lines take the
    # unreserved positions in creation order.
    reached = set(map(id, questions))
    for ln in res_q:
        reached.add(id(ln))
    for c in low.commands:
        for ln in c.phys:
            reached.add(id(low.resolve(ln)))
        for t, _b, _o in c.guard:
            reached.add(id(low.resolve(t)))
    used = [low.resolve(ln) for ln in inputs]
    seen = set(map(id, used))
    for ln in low.lines:
        r = low.resolve(ln)
        if id(r) in reached and id(r) not in seen:
            seen.add(id(r))
            used.append(r)
    n_out = len(res_q)
    # a closed lambda root is laid out on the public carrier [dom | cod]; a
    # morphism-shaped root (a term with a domain, compiled in place as the
    # ordinary emitter does) keeps its register at max(width in, width out)
    # with the result at the front
    if root_is_lam:
        n = max(len(used), n_in + n_out)
    else:
        n = max(len(used), n_in, n_out)
    reserved = set(questions.values())
    available = (i for i in range(n) if i not in reserved)
    for ln in used:
        ln.qubit = questions[ln] if ln in questions else next(available)
    circ = render_commands(low, n, low.schedule(used), materialize=materialize)

    new_to_old = [None] * n
    placed = set()
    res_base = n_in if root_is_lam else 0
    # Place the result and the recorded public connections before filling
    # unused positions. A live question must never be inferred from the
    # order of the remaining wires.
    pos_of = {id(low.resolve(ln)): i for i, ln in enumerate(inputs)}

    def place(pos, q):
        if q is not None and q not in placed and new_to_old[pos] is None:
            new_to_old[pos] = q
            placed.add(q)
    for j, ln in enumerate(res_q):
        place(res_base + j, ln.qubit)
    if root_is_lam:
        for destination, source in low.input_connections(pos_of):
            pos = pos_of.get(id(destination))
            if pos is not None:
                place(pos, source.qubit)
    rest = (q for q in range(n) if q not in placed)
    for pos in range(n):
        if new_to_old[pos] is None:
            new_to_old[pos] = next(rest)
    circ, p, movement = finish_wiring(circ, WirePerm(n, new_to_old), fixed=materialize)
    new_to_old = p.new_to_old
    # The published charts, in the coordinates of the circuit returned
    # (ARCHITECTURE.md section 5): the result's issued chart on its carrier
    # positions, the inputs' canonical charts before it (a closed arrow
    # value: I ingress), spectators on the remaining positions; a pending
    # route is applied to the output chart so that U(G) E^- = E^+ M holds
    # on the raw circuit, and materializing the route leaves it unchanged.
    from compile.code_layout import tensor_codes
    from compile.frames import (canonical_frame, with_spectators, apply_wire_perm,
                                tensor_frame, Frame, FTensor, SelectedBoundary,
                                chart_of_frame, DERIVED)
    from compile.to_pytket import Compiled
    res_fr = low.export_frame(result, out_ty, root)
    if root_is_lam:
        dom_fr = canonical_frame(public_domains[0])
        for d in public_domains[1:]:
            dom_fr = tensor_frame(dom_fr, canonical_frame(d))
        fout = Frame(logical=type_of(term)[1], n_qubits=n_in + n_out,
                     codes=tensor_codes(dom_fr.codes, n_in, res_fr.codes, n_out),
                     expr=FTensor(dom_fr.expr, res_fr.expr), label="cutgraph carrier")
    else:
        fout = res_fr
    fin = canonical_frame(Unit() if root_is_lam else dom_ty)
    if fin.n_qubits < n:
        fin = with_spectators(fin, n, residual_name="fn_layout", role="residual")
    if fout.n_qubits < n:
        fout = with_spectators(fout, n, residual_name="fn_layout", role="residual")
    if not materialize and new_to_old != list(range(n)):
        old_to_new = [0] * n
        for pos, q in enumerate(new_to_old):
            old_to_new[q] = pos
        fout = apply_wire_perm(fout, old_to_new, label="cutgraph carrier (raw)")
    sb = SelectedBoundary(ingress=chart_of_frame(fin, "ambient"),
                          egress=chart_of_frame(fout, "ambient"),
                          origin="cutgraph:export", authority=DERIVED)
    if artifacts is not None:
        from compile.frames import BoundaryChart
        from compile.to_pytket import Artifact
        old_to_new = [0] * n
        for pos, q in enumerate(movement.new_to_old):
            old_to_new[q] = pos

        def factors_to_chart(factors, label, transported, relations=()):
            """the ambient chart of the cut's factors on their qubits: the
            product of the factors' ISSUED codes, placed (a factor is (type,
            lines, chart) or a residual (None, lines, code set)); a factor
            whose lines have no qubit (an open face never supplied) is left
            out. A through relation spanning an explicit result and its
            residual is joined on their shared coordinates, in row order."""
            codes, wires, tys = [0], [], []
            for (ty, lines, fr), relational in [(factor, False) for factor in factors] + [
                    (relation, True) for relation in relations]:
                qs = [low.resolve(l).qubit for l in lines]
                if any(q is None for q in qs) or not qs:
                    continue
                if transported:
                    qs = [old_to_new[q] for q in qs]
                shared = set(qs).intersection(wires)
                if (shared and not relational) or len(set(qs)) != len(qs):
                    raise CutGraphRefusal(
                        f"{label}: two factors of one cut claim one qubit ({qs})")
                if fr is None:
                    # an open face at the time of the cut: the chart it adopted
                    # when it was supplied is the face's actual presentation
                    fr = low.adopted_frame(lines)
                    if fr is None:
                        raise CutGraphRefusal(f"{label}: a factor of type {ty} presents no chart")
                    if isinstance(fr, Projection):
                        fr = tuple(fr.codes)
                    elif fr.n_qubits != len(qs):
                        raise CutGraphRefusal(f"{label}: the adopted chart does not span the factor")
                wires.extend(q for q in qs if q not in shared)
                fc = fr.codes if not isinstance(fr, (set, frozenset, tuple, list)) else tuple(fr)
                if not isinstance(fr, (set, frozenset, tuple, list)) and fr.n_qubits != len(qs):
                    raise CutGraphRefusal(f"{label}: a chart of {fr.n_qubits} wires on {len(qs)} lines")
                wd = len(qs)
                placed = [sum((((c >> (wd - 1 - j)) & 1) << (n - 1 - qs[j])) for j in range(wd)) for c in fc]
                if shared:
                    mask = sum(1 << (n - 1 - q) for q in shared)
                    rows = {}
                    for b in placed:
                        rows.setdefault(b & mask, []).append(b)
                    if {a & mask for a in codes} != rows.keys():
                        raise CutGraphRefusal(f"{label}: result and through relation disagree on their shared rows")
                    codes = [a | b for a in codes for b in rows[a & mask]]
                else:
                    codes = [a | b for a in codes for b in placed]
                tys.append(ty)
            return BoundaryChart(n_qubits=n, codes=tuple(codes), label=label, space="ambient",
                                 support_wires=tuple(sorted(set(wires)))), tys
        for idx, cut in enumerate(low.cuts):
            sec = cut["sector"]
            ing = list(cut["ingress"])
            egr = []
            open_now = cut.get("open", set())
            for v, ty in cut["egress"]:
                if ty is not None:
                    for fac in low.typed_factors(v, ty, sec):
                        if fac[0] is not None and all(id(l) in open_now for l in fac[1]):
                            continue        # an open face of this cut, placed later
                        egr.append(fac)
            # Each scope exports an issued face for an actual matched group.
            # A guarded intermediate view belongs to its arm; the parent
            # receipt uses the common chart issued at that region's exit.
            through = list(ing)
            for match in cut["transports"]:
                if match.sector is not sec:
                    continue
                replaced = set(map(low.resolve, match.physical))
                owners = [i for i, (_ty, ls, _fr) in enumerate(through)
                          if replaced.intersection(map(low.resolve, ls))]
                if not owners:
                    continue
                if any(not set(map(low.resolve, through[i][1])) <= replaced for i in owners):
                    if isinstance(match, JoinedFace) and len(owners) == 1:
                        _, lines, frame = through[owners[0]]
                        parent_lines = list(map(low.resolve, lines))
                        matched_lines = list(map(low.resolve, match.physical))
                        if frame is not None and replaced <= set(parent_lines):
                            positions = list(locate(parent_lines, matched_lines))
                            if Projection(frame, positions).codes == tuple(match.face.codes):
                                # The cut reissues this projection in place.
                                # Keeping the parent also keeps its siblings'
                                # ordered relation to the matched component.
                                continue
                    raise CutGraphRefusal(
                        f"{cut['kind']} egress: a component of an issued group was "
                        f"transported without its relation (named refusal)")
                through[owners[0]] = (match.face.logical, match.physical, match.face)
                for i in reversed(owners[1:]):
                    through.pop(i)

            egr_q = {low.resolve(l).qubit for _ty, ls, _fr in egr for l in ls}
            residual_relations = []
            for ty, ls, fr in through:
                qs = [low.resolve(l).qubit for l in ls]
                if all(q not in egr_q for q in qs):
                    egr.append((ty, ls, fr))
                    egr_q.update(qs)
                elif fr is not None and any(q not in egr_q for q in qs):
                    keep = [j for j, q in enumerate(qs) if q not in egr_q]
                    used = [j for j, q in enumerate(qs) if q in egr_q]
                    if isinstance(fr, Projection):
                        parent = fr.parent
                        keep_pos, used_pos = ([fr.positions[j] for j in ks] for ks in (keep, used))
                    else:
                        parent, keep_pos, used_pos = fr, keep, used
                    spare = Projection(parent, keep_pos)
                    result = Projection(parent, used_pos)
                    if len(spare.codes) * len(result.codes) == len(fr.codes):
                        # Only a certified independent residual may be
                        # multiplied with the declared result chart.
                        egr.append((None, [ls[j] for j in keep], spare))
                    else:
                        residual_relations.append((None, ls, fr))
                    egr_q.update(qs)
            chart_in, tys_in = factors_to_chart(ing, f"{cut['kind']} ingress", False)
            chart_out, tys_out = factors_to_chart(
                egr, f"{cut['kind']} egress", True, residual_relations)

            def cut_frame(chart, tys, label):
                """the cut's own face as a Frame: its factors' types, its
                chart's codes over the register (None when a residual carries
                no type)"""
                if any(t is None for t in tys):
                    return None
                logical = Unit()
                for t in tys:
                    logical = t if isinstance(logical, Unit) else Ten(logical, t)
                try:
                    return Frame(logical=logical, n_qubits=n, codes=tuple(chart.codes), label=label)
                except ValueError:
                    return None
            cut_id = ("cutgraph", idx, cut["kind"])
            fr_in = cut_frame(chart_in, tys_in, f"{cut['kind']} ingress")
            fr_out = cut_frame(chart_out, tys_out, f"{cut['kind']} egress")

            def face(chart, fr, polarity):
                """the cut's face at one polarity: an exhaustive (atomic)
                presentation of its own chart on its placement"""
                from compile.frames import CutFace
                wires = tuple(chart.support_wires)
                k = len(wires)
                # the face's own coordinates: its rows gathered on its wires
                codes = tuple(sum((((c >> (n - 1 - wq)) & 1) << (k - 1 - j)) for j, wq in enumerate(wires))
                              for c in chart.codes)
                return CutFace(factor_ids=(f"{cut_id}:{polarity}",), polarity=polarity,
                               cut_id=cut_id, origin_cut=cut_id, codes=codes,
                               placement=wires, labels=tuple(range(len(codes))),
                               n_labels=len(codes), interface_wires=wires,
                               alphabet=codes, fibre_sizes=tuple([1] * len(codes)),
                               role="main", logical=fr.logical if fr is not None else None,
                               whole_chart=True)

            def interface(fr, chart, polarity):
                """the cut's interface embedding on its placement, from its own
                face (None when the face carries no typed frame)"""
                if fr is None:
                    return None
                from compile.frames import interface_from_frame
                try:
                    return interface_from_frame(fr, tuple(chart.support_wires), n, cut_id=cut_id,
                                                polarity=polarity, where=f"{cut['kind']} {polarity}: ")
                except Exception:  # noqa: BLE001 -- a face the embedding record cannot restrict
                    return None
            artifacts.append(Artifact(
                term=cut["term"], occurrence=idx + 1, offset=0,
                input_frame=fr_in, output_frame=fr_out,
                ingress_face=face(chart_in, fr_in, "ingress"),
                egress_face=face(chart_out, fr_out, "egress"),
                ingress_interface=interface(fr_in, chart_in, "ingress"),
                egress_interface=interface(fr_out, chart_out, "egress"),
                perm_at_exit=tuple(p.new_to_old),
                ingress_wires=tuple(chart_in.support_wires),
                egress_wires=tuple(chart_out.support_wires),
                cut_id=cut_id,
                selected_boundary=SelectedBoundary(ingress=chart_in, egress=chart_out,
                                                   origin=f"cutgraph:{cut['kind']}",
                                                   authority=DERIVED)))
    log = low.log if explain else None
    return Compiled(circuit=circ, perm=p, fixed_outputs=materialize, log=log, input_frame=fin, output_frame=fout,
                    selected_boundary=sb)
