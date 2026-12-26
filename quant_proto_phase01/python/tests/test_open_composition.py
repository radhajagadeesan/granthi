"""An open call's question survives beside a result passed to another cut."""
import pytest
from pytket import OpType

from compile.to_pytket import compile, compile_with_artifacts
from lang.terms import Apply, DatatypeControl, Id, Inverse, Lam, LetPair, Pair, Seq, Var
from lang.types import Arrow, Plus, Q, Ten, Unit

BIT = Plus(Unit(), Unit())
CELL = Q()
FN = Arrow(CELL, CELL)


def view(tail):
    """Expose one of two qubits, carrying an arbitrary spectator."""
    bank = Ten(CELL, CELL)
    state = Ten(BIT, Ten(bank, tail))
    context = Ten(BIT, Ten(CELL, tail))
    exposed = Ten(CELL, context)
    swap = Lam("w", bank, bank, LetPair(
        "a", "b", CELL, CELL, Var("w", bank), Pair(Var("b", CELL), Var("a", CELL))))
    choose = DatatypeControl("bit", 2, BIT, bank, (Id(bank), Apply(swap, Id(bank))))
    layer = Lam("s", state, state, LetPair(
        "b", "ys", BIT, state.right, Var("s", state),
        LetPair("xs", "tail", bank, tail, Var("ys", state.right),
            LetPair("bit", "pair", BIT, bank,
                Seq(Pair(Var("b", BIT), Var("xs", bank)), choose),
                Pair(Var("bit", BIT), Pair(Var("pair", bank), Var("tail", tail)))))))
    return Lam("input", state, exposed, LetPair(
        "c", "v", BIT, state.right, Apply(layer, Var("input", state)),
        LetPair("z", "r", bank, tail, Var("v", state.right),
            LetPair("x", "y", CELL, CELL, Var("z", bank),
                Pair(Var("x", CELL), Pair(Var("c", BIT),
                    Pair(Var("y", CELL), Var("r", tail))))))))


def visits(tail, count):
    expose = view(tail)
    ty = expose.dom
    body = Var("input", ty)
    for j in range(count):
        body = LetPair("here", "rest", CELL, expose.cod.right, Apply(expose, body),
            Seq(Pair(Apply(Var(f"f{j}", FN), Var("here", CELL)),
                     Var("rest", expose.cod.right)), Inverse(Apply(expose, Id(ty)))))
    body = Lam("input", ty, ty, body)
    for j in reversed(range(count)):
        body = Lam(f"f{j}", FN, Arrow(body.dom, body.cod), body)
    return body


def origins(result, bit, control):
    """A permutation on each sector. Checking wire origins checks every column."""
    wires = list(range(result.circuit.n_qubits))
    assert float(result.circuit.phase) % 2 == 0
    for command in result.circuit.get_commands():
        *ctl, x, y = [q.index[0] for q in command.qubits]
        if command.op.type == OpType.CSWAP:
            assert [wires[i] for i in ctl] == [control]
            if not bit:
                continue
        else:
            assert command.op.type == OpType.SWAP
        wires[x], wires[y] = wires[y], wires[x]
    return [wires[i] for i in result.physical_perm.new_to_old]


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("calls", [1, 2, 3, 4])
def test_open_calls_keep_each_other_out_of_the_result(materialize, calls):
    program = visits(CELL, calls)
    result, _ = compile_with_artifacts(program, materialize=materialize, rewrite=False)
    for bit in (0, 1):
        selected = 2 * calls + 1 + bit
        # Slot 2*j is the question to f_j, 2*j+1 its answer. The
        # selected input enters the first question. Each following
        # question receives the preceding answer. Pin the displaced
        # neutral lines too, in the order for the zero-control sector.
        base = 2 * calls
        prefix = [selected]
        for j in range(1, calls):
            prefix.extend([2 * j, 2 * j - 1])
        prefix.extend([base + 4, base + 5, 0, base + 6, base + 7])
        bank = list(range(2 * calls, 2 * calls + 4))
        bank[bit + 1] = 2 * calls - 1
        assert origins(result, bit, 2 * calls) == prefix + bank


def test_wide_open_call_chain_does_not_enumerate_the_boundary():
    tail = CELL
    for _ in range(7):
        tail = Ten(tail, tail)
    result = compile(visits(tail, 4), rewrite=False)
    assert result.circuit.n_gates == result.circuit.n_gates_of_type(OpType.CSWAP) == 2
    for bit in (0, 1):
        bank = list(range(8, 139))
        bank[1 + bit] = 7
        assert origins(result, bit, 8)[-len(bank):] == bank


def test_binary_pullbacks_preserve_the_explicit_join_order(monkeypatch):
    from compile import frames

    def boundaries(program):
        from .test_lam_direct_boundary import _context_block
        _, artifacts = _context_block(program, materialize=False)
        return {(a.occurrence, side): tuple(chart.codes)
                for a in artifacts if a.selected_boundary is not None
                for side in ("ingress", "egress")
                if (chart := getattr(a.selected_boundary, side)) is not None}

    program = visits(CELL, 4)
    compact = boundaries(program)
    assert compact
    # Disable only the proof of a complete word to force explicit joins.
    monkeypatch.setattr(frames, "_word_on", lambda *args: None)
    assert compact == boundaries(program)
