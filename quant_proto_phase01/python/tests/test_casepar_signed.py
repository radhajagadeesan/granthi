"""A nested selector denotes one signed permutation at each word.

Give each wire a distinct symbol. Running the compiled swaps on those
symbols checks the whole carrier, including arbitrary spectator inputs.
"""
from itertools import product

import pytest
from pytket.circuit import OpType

from compile.cutgraph import Lowering, Sector
from compile.to_pytket import compile
from lang.terms import Apply, CasePar, DistR, Id, Lam, LetPair, Pair, PlusMap, S, Seq, UndistL, Var
from lang.types import Arrow, Plus, Q, Ten, Unit
from typing_.check import assert_well_typed

I = Unit()
BIT = Plus(I, I)
SINK = Arrow(BIT, I)
F = Arrow(Q(), Q())


def _tree(cell, orders, decorate=False):
    """Source encoder for a binary decision tree returning three cells."""
    bank = Ten(cell, Ten(cell, cell))
    depth = len(orders).bit_length() - 1
    assert len(orders) == 1 << depth
    contexts = [bank]
    results = [bank]
    for _ in range(depth):
        contexts.append(Ten(BIT, contexts[-1]))
        results.append(Arrow(SINK, results[-1]))

    def node(ctx, height, word):
        if not height:
            a, b, c = [Var(f"{letter}{word}", cell) for letter in "abc"]
            x, y, z = [(a, b, c)[j] for j in orders[word]]
            if decorate:
                # First slot receives S before the call, second after.
                arg = Var(f"u{word}", Q())
                x = Lam(arg.name, Q(), Q(), Apply(x, Seq(arg, S(0, Q()))))
                arg = Var(f"v{word}", Q())
                y = Lam(arg.name, Q(), Q(), Seq(Apply(y, arg), S(0, Q())))
            rest = Var(f"rest{word}", Ten(cell, cell))
            return LetPair(a.name, rest.name, cell, rest.ty, ctx,
                           LetPair(b.name, c.name, cell, cell, rest, Pair(x, Pair(y, z))))
        rest = contexts[height-1]
        value = results[height-1]
        tag = Var(f"tag{height}_{word}", BIT)
        data = Var(f"ctx{height}_{word}", rest)
        arm_ty = Ten(rest, I)

        def arm(bit):
            child = Var(f"child{height}_{word}_{bit}", rest)
            payload = Var(f"payload{height}_{word}_{bit}", I)
            return LetPair(child.name, payload.name, rest, I, Id(arm_ty),
                           Pair(payload, node(child, height-1, 2*word+bit)))

        arms = PlusMap(arm_ty, arm_ty, arm(0), arm(1))
        case = Seq(Pair(data, tag), Seq(DistR(rest, I, I), Seq(arms, UndistL(I, I, value))))
        return LetPair(tag.name, data.name, BIT, rest, ctx, CasePar(BIT, value, case))

    root = Var("bank", contexts[-1])
    term = Lam(root.name, root.ty, results[-1], node(root, depth, 0))
    assert_well_typed(term)
    return term


def _routed(r, bits):
    circ = r.circuit
    assert float(circ.phase) % 2 == 0
    assert all(a == b for a, b in circ.implicit_qubit_permutation().items())
    wires = list(range(circ.n_qubits))
    values = list(bits)
    for cmd in circ.get_commands():
        op = cmd.op
        qs = [q.index[0] for q in cmd.qubits]
        if op.type == OpType.X:
            values[wires[qs[0]]] ^= 1
            continue
        if op.type == OpType.QControlBox:
            assert op.get_op().type == OpType.SWAP
            controls = tuple(op.get_control_state_bits())
        elif op.type == OpType.CSWAP:
            controls = (1,)
        else:
            assert op.type == OpType.SWAP
            controls = ()
        assert len(qs) == len(controls) + 2
        if tuple(values[wires[q]] for q in qs[:-2]) == controls:
            a, b = qs[-2:]
            wires[a], wires[b] = wires[b], wires[a]
    assert tuple(values) == bits
    return [wires[i] for i in r.perm.new_to_old]


def _check(r, signs, orders):
    depth = len(orders).bit_length() - 1
    n = depth + 3 * len(signs)
    assert r.circuit.n_qubits == 2*n
    base = orders[0]
    for bits, perm in zip(product((0, 1), repeat=depth), orders):
        # The first sector fixes the public output layout. Answers follow
        # the selected order. Questions go back from output slot to input
        # cell, expressed on the same fixed carrier on both sides.
        negative = [base[perm.index(i)] for i in base]
        want = list(range(n, 2*n)) + list(range(depth))
        for slot in range(3):
            for lane, sign in enumerate(signs):
                src = (perm if sign == '+' else negative)[slot]
                want.append(depth + len(signs)*src + lane)
        assert _routed(r, bits) == want, (bits, perm, signs)


E, X, Y, R, BACK, Z = ("012", "102", "021", "120", "201", "210")


@pytest.mark.parametrize("cell, signs", [
    (F, "-+"),
    (Arrow(F, Q()), "+-+"),
    (Arrow(Arrow(F, Q()), F), "-+--+"),
    (Ten(F, Arrow(Ten(Q(), F), Q())), "-+-+-+"),
    (Arrow(F, F), "+--+"),
])
@pytest.mark.parametrize("words", [
    (E, E, X, E),
    (R, Y, X, BACK),
    (R, BACK, X, E, Z, R, Y, X),
])
@pytest.mark.parametrize("materialize,rewrite", product((False, True), repeat=2))
def test_signed_decision_tree(cell, signs, words, materialize, rewrite):
    orders = [tuple(map(int, w)) for w in words]
    term = _tree(cell, orders)
    _check(compile(term, materialize=materialize, rewrite=rewrite), signs, orders)


@pytest.mark.parametrize("materialize,rewrite", product((False, True), repeat=2))
def test_signed_phase(materialize, rewrite):
    from test_source_continuations_bridge import _basis_image
    orders = [tuple(map(int, w)) for w in (E, Y, X, R)]
    term = _tree(F, orders, decorate=True)
    compiled = compile(term, materialize=materialize, rewrite=rewrite)
    assert compiled.circuit.n_qubits == 16
    for tag, perm in enumerate(orders):
        for word in range(64):
            bits = [(word >> j) & 1 for j in reversed(range(6))]
            row = tag
            for i in range(3):
                row = (row << 2) | (bits[2*perm.index(i)] << 1) | bits[2*perm[i]+1]
            phase = 1j ** (bits[0] + bits[2*perm[1]+1])
            result = _basis_image(compiled, ((tag << 6) | word) << 8)
            assert result.keys() == {row}, (tag, word, result, row)
            assert abs(result[row] - phase) < 1e-12


def test_sector_placement_rebinds_after_an_exchange():
    low = Lowering()
    root = Sector()
    tag, a, b = [low.fresh(name) for name in ("selector", "a", "b")]
    branch = Sector(((tag, 1),), parent=root)
    ph = low.placeholder("open")
    low.swap_places(ph, b, branch)
    assert low.qline(branch, b) is ph
    low.bind_placeholder(ph, a, root)
    assert low.qline(branch, b) is a
    assert low.qline(branch, ph) is low.qline(branch, a) is b
    assert low.qline(root, a) is a


def test_guarded_supply_keeps_displaced_input_separate_from_port_output():
    low = Lowering()
    root = Sector()
    tag, x, y, z = [low.fresh(name) for name in ("selector", "x", "y", "z")]
    left, right = [Sector(((tag, bit),), parent=root) for bit in (0, 1)]
    port, alias = low.placeholder("port"), low.placeholder("alias")
    low.bind_placeholder(alias, port, root)
    low.bind_placeholder(port, x, left)
    low.bind_placeholder(port, y, right)
    # The output of the port is on x in either arm. In the right arm it
    # carries y, while the input formerly on x has moved to y.
    assert low.qline(left, alias) is low.qline(right, alias) is x
    assert low.qline(right, x) is y
    low.swap_places(alias, z, right)
    assert low.qline(right, port) is low.qline(right, y) is z
    assert low.qline(right, x) is y
    assert low.qline(left, port) is x
    assert len(low.commands) == 2
