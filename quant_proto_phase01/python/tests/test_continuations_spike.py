"""Continuation family, slice 1 (Python-side spike): Capture and HandleFamily
through RETAINED FRAGMENTS -- composition through a computation's internal
open ports, not whole-circuit append.

Every unitary expectation below is built independently from the gate
matrices (numpy), compared EXACTLY (rtol=0, phase included) on the data
wires, with the rest of the register required to stay |0>. Gate lists are
pinned too, so a dropped or duplicated provider/continuation gate cannot
pass as wiring.

Spec: docs/handoff bundle `granthi_continuations_implementation_2026-12-07`
(paper: d_{P,Q,R}, resume(p (x) k) = λh. k (h p), e_n), plus the user's
H-Z-H acceptance case: for a = λh. H (h (H x)),
    let (p,k) = d(a) in k (Z p)   must be   x -> H -> Z -> H  (= X x).
"""
import numpy as np
import pytest
from pytket import Circuit

from lang.types import Q, Arrow, Ten, Unit, Plus
from lang.terms import (Lam, Apply, Var, Seq, H, S, Z, CX, Pair, LetPair,
                        Capture, HandleFamily, CaseExpr)
from compile.to_pytket import compile, UnsupportedFrame
from compile.frames import ProvenanceError
from typing_.check import TypeCheckError

q = Q()
QQ = Arrow(q, q)
qq = Ten(q, q)
X_TY = Arrow(QQ, q)                 # (Q -o Q) -o Q
MODES = [False, True]
ATOL = 1e-12

H_M = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
Z_M = np.diag([1.0 + 0j, -1.0 + 0j])
S_M = np.diag([1.0 + 0j, 1j])
X_M = np.array([[0, 1], [1, 0]], complex)
I2 = np.eye(2, dtype=complex)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
CX_M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)


# --- oracle helpers ---------------------------------------------------------

def ops_of(r):
    return [(c.op.get_name(), [qb.index[0] for qb in c.qubits])
            for c in r.circuit.get_commands()]


def op_on(r, in_wires, out_positions):
    """The compiled artifact's action from basis states on `in_wires`
    (physical wires at entry; every other wire |0>) to `out_positions`
    (logical positions after the pending permutation). Every other output
    position must be exactly |0>, otherwise the data leaked or a junk wire
    carries state -- that is asserted, not ignored."""
    n = r.circuit.n_qubits
    perm = list(r.perm.new_to_old)
    k_in, k_out = len(in_wires), len(out_positions)
    M = np.zeros((2 ** k_out, 2 ** k_in), complex)
    for b in range(2 ** k_in):
        c = Circuit(n)
        for j, w in enumerate(in_wires):
            if (b >> (k_in - 1 - j)) & 1:
                c.X(w)
        c.append(r.circuit)
        sv = c.get_statevector()
        for idx, amp in enumerate(sv):
            if abs(amp) < 1e-14:
                continue
            # bit of physical wire w in big-endian index idx
            bit = lambda w: (idx >> (n - 1 - w)) & 1
            pos_bits = [bit(perm[j]) for j in range(n)]
            for j in range(n):
                if j not in out_positions and pos_bits[j]:
                    raise AssertionError(
                        f"amplitude {amp} on a non-result position {j} "
                        f"(input {b:0{k_in}b})")
            o = 0
            for j in out_positions:
                o = (o << 1) | pos_bits[j]
            M[o, b] += amp
    return M


def assert_op(r, in_wires, out_positions, expected):
    got = op_on(r, in_wires, out_positions)
    np.testing.assert_allclose(got, expected, atol=ATOL, rtol=0.0)


def is_permutation_matrix(W):
    return (np.allclose(np.abs(W) * (1 - np.abs(W)), 0, atol=ATOL)
            and np.allclose(W, W.real, atol=ATOL)
            and np.allclose(np.abs(W).sum(axis=0), 1.0, atol=ATOL)
            and np.allclose(np.abs(W).sum(axis=1), 1.0, atol=ATOL))


# --- fixtures ---------------------------------------------------------------

def a_hxh():
    """a = λh. H (h (H x)) : ((Q -o Q) -o Q), x free."""
    return Lam("h", QQ, q, Seq(Apply(Var("h", QQ), Seq(Var("x", q), H(0, q))),
                                H(0, q)))


def gate_lam(g):
    return Lam("y", q, q, Seq(Var("y", q), g(0, q)))


# ===========================================================================
# A. Capture of a CONCRETE computation: the retained fragment
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_hzh_acceptance_case_is_exactly_X(materialize):
    """let (p,k) = d(λh. H(h(H x))) in k (Z p)  ==  X x.

    The two H gates belong to the captured computation; the consumer's Z
    must land BETWEEN them. An append-as-a-block implementation puts both
    H before or after Z and gives Z, not X."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q))))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [0]), ("H", [0])]
    assert r.circuit.phase == 0.0
    assert_op(r, [0], [0], X_M)


def test_capture_emits_no_gate_of_its_own():
    """Gate count = gates of the captured body + gates of the consumer."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q))))
    r = compile(t, env={"x": [0]})
    assert r.circuit.n_gates == 3


@pytest.mark.parametrize("materialize", MODES)
def test_continuation_applied_to_another_wire_and_question_returned(materialize):
    """let (p,k) = d(a) in (k (Z y), p): the downstream H follows Z on y's
    line; the upstream H stays on x's line, which leaves as p."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Pair(Apply(Var("k", QQ), Seq(Var("y", q), Z(0, q))),
                     Var("p", q)))
    r = compile(t, env={"x": [0], "y": [1]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [1]), ("H", [1])]
    # |x y> -> |HZ y> (x) |H x>
    assert_op(r, [0, 1], [0, 1], SWAP @ np.kron(H_M, H_M @ Z_M))


@pytest.mark.parametrize("materialize", MODES)
def test_continuation_returned_unapplied_is_a_real_bundle(materialize):
    """let (p,k) = d(a) in (Z p, k): nobody applies k, so its downstream H
    is forced onto k's own [Q | R] carrier at the root -- the layout an
    eager lambda value has: the argument enters on the Q wire and H(arg)
    leaves at the R position. No gate is lost."""
    t = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                Pair(Seq(Var("p", q), Z(0, q)), Var("k", QQ)))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert sorted(gates) == sorted([("H", [0]), ("Z", [0]), ("H", [1])])
    assert gates.index(("H", [0])) < gates.index(("Z", [0]))
    # result positions: 0 = Z H x ; 1,2 = k's [Q | R]: R reads H(carrier in)
    assert_op(r, [0, 1], [0, 2], np.kron(Z_M @ H_M, H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_unequal_widths_gates_on_both_sides_of_the_hole(materialize):
    """P = Q(x)Q, Q = Q, R = Q.
    a = λh. let (u,v) = x in S (h (CX (u,v)));  consumer:
    let (p,k) = d(a) in let (p1,p2) = p in (k (Z p1), p2).
    CX is upstream of the hole, S downstream; Z acts on ONE of the two
    question lines in between; the other question line leaves as p2."""
    a = Lam("h", Arrow(qq, q), q,
            LetPair("u", "v", q, q, Var("x", qq),
                    Seq(Apply(Var("h", Arrow(qq, q)),
                              Seq(Pair(Var("u", q), Var("v", q)),
                                  CX(0, 1, qq))),
                        S(0, q))))
    t = LetPair("p", "k", qq, QQ, Capture(qq, q, q, a),
                LetPair("p1", "p2", q, q, Var("p", qq),
                        Pair(Apply(Var("k", QQ), Seq(Var("p1", q), Z(0, q))),
                             Var("p2", q))))
    r = compile(t, env={"x": [0, 1]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("CX", [0, 1]), ("Z", [0]), ("S", [0])]
    assert_op(r, [0, 1], [0, 1], np.kron(S_M @ Z_M, I2) @ CX_M)


@pytest.mark.parametrize("gate,gate_m", [(Z, Z_M), (S, S_M), (H, H_M)])
@pytest.mark.parametrize("materialize", MODES)
def test_resumption_composite_at_instances(gate, gate_m, materialize):
    """resume(d a) h0 == a h0 for h0 = λy. g y: both give H g H on x.

    (λh. k (h p)) h0 is β-reduced by the normalizer to k (h0 p), so the
    equation is checked on the retained-fragment path exactly."""
    resumed = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                      Apply(Lam("h", QQ, q,
                                Apply(Var("k", QQ),
                                      Apply(Var("h", QQ), Var("p", q)))),
                            gate_lam(gate)))
    direct = Apply(a_hxh(), gate_lam(gate))
    r1 = compile(resumed, env={"x": [0]}, materialize=materialize)
    r2 = compile(direct, env={"x": [0]}, materialize=materialize)
    want = H_M @ gate_m @ H_M
    assert_op(r1, [0], [0], want)
    assert_op(r2, [0], [0], want)
    assert [g for g, _ in ops_of(r1) if g != "SWAP"] == \
        [g for g, _ in ops_of(r2) if g != "SWAP"]


@pytest.mark.parametrize("materialize", MODES)
def test_capture_of_a_resumption_with_a_concrete_continuation(materialize):
    """d(resume(p (x) k)) for k = λq. S q:
    let (p',k') = d(λh. k (h p)) in k' (Z p')  ==  S Z p."""
    t = LetPair("p2", "k2", q, QQ,
                Capture(q, q, q,
                        Lam("h", QQ, q,
                            Apply(gate_lam(S), Apply(Var("h", QQ),
                                                     Var("p", q))))),
                Apply(Var("k2", QQ), Seq(Var("p2", q), Z(0, q))))
    r = compile(t, env={"p": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("Z", [0]), ("S", [0])]
    assert_op(r, [0], [0], S_M @ Z_M)


# ===========================================================================
# B. Capture of a NEUTRAL computation: empty fragment, pure wiring
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_neutral_capture_is_pure_wiring_with_the_readout_pairing(materialize):
    """λa. let (p,k) = d(a) in k p : (((Q-oQ)-oQ)-oQ).

    No gate, zero phase, a permutation. In the Lam-value layout
    [a.P | a.Q | a.R | result] the handoff's readout pairing says the
    answer position a.Q reads the question input a.P and the result reads
    a.R (identity strategy): new_to_old[1] == 0 and new_to_old[3] == 2."""
    t = Lam("a", X_TY, q,
            LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                    Apply(Var("k", QQ), Var("p", q))))
    r = compile(t, materialize=materialize)
    assert r.circuit.n_qubits == 4
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []
    assert r.circuit.phase == 0.0
    n = r.circuit.n_qubits
    W = np.zeros((2 ** n, 2 ** n), complex)
    for c in range(2 ** n):
        circ = Circuit(n)
        for w in range(n):
            if (c >> (n - 1 - w)) & 1:
                circ.X(w)
        circ.append(r.circuit)
        W[:, c] = circ.get_statevector()
    assert is_permutation_matrix(W)
    if not materialize:
        perm = list(r.perm.new_to_old)
        assert perm[1] == 0 and perm[3] == 2, perm


def test_neutral_capture_has_no_fragment_and_no_extra_wire():
    """A variable has nothing to retain: the register is exactly the
    4-wire carrier of the Lam value (the root carrier guard admits it)."""
    t = Lam("a", X_TY, q,
            LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                    Apply(Var("k", QQ), Var("p", q))))
    r = compile(t)
    assert r.circuit.n_qubits == 4 and r.circuit.n_gates == 0


# ===========================================================================
# C. Refusals
# ===========================================================================

def test_capture_refuses_a_higher_order_result():
    a = Lam("h", QQ, QQ, Lam("w", q, q, Seq(Apply(Var("h", QQ), Var("w", q)),
                                           H(0, q))))
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(LetPair("p", "k", q, Arrow(q, QQ), Capture(q, q, QQ, a),
                        Pair(Var("p", q), Var("k", Arrow(q, QQ)))))


def test_capture_refuses_a_higher_order_question():
    a = Lam("h", Arrow(QQ, q), q, Apply(Var("h", Arrow(QQ, q)), gate_lam(H)))
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(LetPair("p", "k", QQ, QQ, Capture(QQ, q, q, a),
                        Apply(Var("k", QQ), Apply(Var("p", QQ), Var("x", q)))),
                env={"x": [0]})


def test_capture_refuses_a_wrongly_shaped_computation():
    with pytest.raises(TypeCheckError, match="Capture"):
        compile(Capture(q, q, q, gate_lam(H)))


def test_capture_refuses_a_hole_passed_to_another_function():
    """λh. g h applies the hole nowhere directly: no recorded question
    port, so the fragment has no P. Refused by name, not miscompiled."""
    a = Lam("h", QQ, q, Apply(Var("g", X_TY), Var("h", QQ)))
    with pytest.raises(UnsupportedFrame, match="exactly once and directly"):
        compile(LetPair("p", "k", q, QQ, Capture(q, q, q, a),
                        Apply(Var("k", QQ), Var("p", q))),
                env={"g": [0, 1, 2]})


def test_nested_elimination_of_a_continuation_result_is_refused_not_guessed():
    """A LetPair over a LetPair whose producer is a continuation node goes
    through the tensor-splice authority, which has no equal-dimension
    correspondence for a retained carrier yet. Pinned as a refusal."""
    inner = LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                    Pair(Seq(Var("p", q), Z(0, q)), Var("k", QQ)))
    outer = LetPair("c", "k", q, QQ, inner, Apply(Var("k", QQ), Var("c", q)))
    with pytest.raises(ProvenanceError, match="different dimensions"):
        compile(outer, env={"x": [0]})


# ===========================================================================
# D. HandleFamily (e_n)
# ===========================================================================

def provider(g_b, g_k):
    """u = λa. (g_b a, λz. g_k z) : Q -o (Q (x) (Q -o Q))."""
    return Lam("a", q, Ten(q, QQ),
               Pair(Seq(Var("a", q), g_b(0, q)), gate_lam(g_k)))


U_HS = provider(H, S)
CLIENT_FX = Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q)))


@pytest.mark.parametrize("materialize", MODES)
def test_e1_call_then_apply_the_extra(materialize):
    """let (c,k) = e_1(u, λf. f x) in k c  ==  S (H x), both gates once."""
    t = LetPair("c", "k", q, QQ,
                HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX),
                Apply(Var("k", QQ), Var("c", q)))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("H", [0]), ("S", [0])]
    assert_op(r, [0], [0], S_M @ H_M)


@pytest.mark.parametrize("materialize", MODES)
def test_e1_result_returned_keeps_the_extra_as_a_real_bundle(materialize):
    """e_1(u, λf. f x) : Q (x) (Q -o Q). H on x; the extra's S is forced
    onto its carrier: input on the K-dom wire, S(input) at the K-cod
    position (position 2 of [C | K.dom | K.cod])."""
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX)
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert [g for g, _ in gates] == ["H", "S"]
    assert gates[0][1] == [0]
    # An eager lambda value's argument enters on the LINE that exits at its
    # cod position (the dom position holds a junk wire); the entry wire of
    # that line is read off the pending permutation of the unmaterialized
    # compile (materializing only appends the swap network).
    k_in = compile(t, env={"x": [0]}).perm.new_to_old[2]
    assert_op(r, [0, k_in], [0, 2], np.kron(H_M, S_M))


@pytest.mark.parametrize("materialize", MODES)
def test_e1_direct_agrees_with_the_capture_derived_expression(materialize):
    """e_1(u (x) a) = let x' (x) k = d(a) in let b (x) y = u x' in k b (x) y
    (handoff section 2). Compared with the extra applied to the result in
    both forms, so the equation is tested on gates, not on wiring alone."""
    direct = LetPair("c", "k", q, QQ,
                     HandleFamily((q,), (q,), (QQ,), q, (U_HS,), CLIENT_FX),
                     Apply(Var("k", QQ), Var("c", q)))
    derived = LetPair("xx", "k", q, QQ, Capture(q, q, q, CLIENT_FX),
                      LetPair("b", "y", q, QQ, Apply(U_HS, Var("xx", q)),
                              Apply(Var("y", QQ),
                                    Apply(Var("k", QQ), Var("b", q)))))
    r1 = compile(direct, env={"x": [0]}, materialize=materialize)
    r2 = compile(derived, env={"x": [0]}, materialize=materialize)
    assert_op(r1, [0], [0], S_M @ H_M)
    assert_op(r2, [0], [0], S_M @ H_M)
    assert r1.circuit.phase == r2.circuit.phase == 0.0


U1 = provider(H, S)          # extra K1 = S
U2 = provider(Z, H)          # extra K2 = H
FTREE = Ten(QQ, QQ)
KTREE = Ten(QQ, QQ)


def client2(first, second):
    """λfs. let (f1,f2) = fs in <second> (<first> x)."""
    return Lam("fs", FTREE, q,
               LetPair("f1", "f2", QQ, QQ, Var("fs", FTREE),
                       Apply(Var(second, QQ),
                             Apply(Var(first, QQ), Var("x", q)))))


@pytest.mark.parametrize("materialize", MODES)
def test_e2_second_call_depends_on_the_first_result(materialize):
    """f2 (f1 x) with u1 = (H, S), u2 = (Z, H): C = Z H x; both extras
    forced onto their carriers (S then H, once each)."""
    t = HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2), client2("f1", "f2"))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    on_x = [g for g, w in gates if w == [0]]
    assert on_x == ["H", "Z"]
    assert sorted(g for g, w in gates if w != [0]) == ["H", "S"]
    # [C | K1.dom K1.cod | K2.dom K2.cod]: each extra's argument enters on
    # the line exiting at its cod position (see the e1 test above).
    pend = compile(t, env={"x": [0]}).perm.new_to_old
    assert_op(r, [0, pend[2], pend[4]], [0, 2, 4],
              np.kron(np.kron(Z_M @ H_M, S_M), H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_e2_extras_are_applied_in_provider_order_after_the_split(materialize):
    """let (c,ks) = e_2 in let (k1,k2) = ks in k2 (k1 c)  ==  H S Z H x."""
    t = LetPair("c", "ks", q, KTREE,
                HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                             client2("f1", "f2")),
                LetPair("k1", "k2", QQ, QQ, Var("ks", KTREE),
                        Apply(Var("k2", QQ), Apply(Var("k1", QQ), Var("c", q)))))
    r = compile(t, env={"x": [0]}, materialize=materialize)
    assert [(g, w) for g, w in ops_of(r) if g != "SWAP"] == \
        [("H", [0]), ("Z", [0]), ("S", [0]), ("H", [0])]
    assert_op(r, [0], [0], H_M @ S_M @ Z_M @ H_M)


def test_e2_reversing_the_call_order_does_not_swap_the_extras():
    """f1 (f2 x) vs f2 (f1 x): C changes (H Z vs Z H) but K1 stays the
    S-extra at positions [1,2] and K2 the H-extra at [3,4]."""
    def extras_by_position(r):
        perm = list(r.perm.new_to_old)
        gates = dict((w[0], g) for g, w in ops_of(r) if w != [0])
        return gates[perm[2]], gates[perm[4]]    # K1.cod, K2.cod
    r_fwd = compile(HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                                 client2("f1", "f2")), env={"x": [0]})
    r_rev = compile(HandleFamily((q, q), (q, q), (QQ, QQ), q, (U1, U2),
                                 client2("f2", "f1")), env={"x": [0]})
    assert extras_by_position(r_fwd) == ("S", "H")
    assert extras_by_position(r_rev) == ("S", "H")
    pf, pr = r_fwd.perm.new_to_old, r_rev.perm.new_to_old
    assert_op(r_fwd, [0, pf[2], pf[4]], [0, 2, 4],
              np.kron(np.kron(Z_M @ H_M, S_M), H_M))
    assert_op(r_rev, [0, pr[2], pr[4]], [0, 2, 4],
              np.kron(np.kron(H_M @ Z_M, S_M), H_M))


@pytest.mark.parametrize("materialize", MODES)
def test_interface_passed_as_a_value_to_an_abstract_function(materialize):
    """λf. (g x) f with g abstract: f is never called by the client, so the
    provider is materialized as f's own [A | B] carrier (H once, on the
    carrier's A line) and its extra is exported (S once). Pure wiring
    otherwise."""
    g_ty = Arrow(q, Arrow(QQ, q))
    cl = Lam("f", QQ, q, Apply(Apply(Var("g", g_ty), Var("x", q)), Var("f", QQ)))
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), cl)
    r = compile(t, env={"g": [0, 1, 2, 3], "x": [4]}, materialize=materialize)
    assert sorted(g for g, _ in ops_of(r) if g != "SWAP") == ["H", "S"]
    assert r.circuit.phase == 0.0


@pytest.mark.parametrize("materialize", MODES)
def test_abstract_provider_concrete_client_is_pure_wiring(materialize):
    t = HandleFamily((q,), (q,), (q,), q, (Var("u", Arrow(q, qq)),), CLIENT_FX)
    r = compile(t, env={"u": [0, 1, 2], "x": [3]}, materialize=materialize)
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []


@pytest.mark.parametrize("materialize", MODES)
def test_concrete_provider_abstract_client_runs_the_provider_once(materialize):
    t = HandleFamily((q,), (q,), (QQ,), q, (U_HS,), Var("cl", X_TY))
    r = compile(t, env={"cl": [0, 1, 2]}, materialize=materialize)
    assert sorted(g for g, _ in ops_of(r) if g != "SWAP") == ["H", "S"]


@pytest.mark.parametrize("materialize", MODES)
def test_all_abstract_family_is_pure_wiring(materialize):
    t = HandleFamily((q,), (q,), (q,), q, (Var("u", Arrow(q, qq)),),
                     Var("cl", X_TY))
    r = compile(t, env={"u": [0, 1, 2], "cl": [3, 4, 5]}, materialize=materialize)
    assert [g for g, _ in ops_of(r) if g != "SWAP"] == []
    assert r.circuit.phase == 0.0


def test_coherent_client_calling_the_interface_on_a_case_result():
    """λf. f (case s of inl l => l | inr r => H r) with A = Q (+) Q: the
    interface is called once on the coherent result; the extra is
    higher-order and exported."""
    sq = Plus(q, q)
    u = Lam("a", sq, Ten(sq, QQ), Pair(Var("a", sq), gate_lam(S)))
    cl = Lam("f", Arrow(sq, sq), sq,
             Apply(Var("f", Arrow(sq, sq)),
                   CaseExpr(Var("s", sq), "l", "r", q, q, Var("l", q),
                            Seq(Var("r", q), H(0, q)))))
    t = LetPair("c", "k", sq, QQ,
                HandleFamily((sq,), (sq,), (QQ,), sq, (u,), cl),
                Pair(Var("c", sq), Var("k", QQ)))
    r = compile(t, env={"s": [0, 1]})
    names = sorted(g for g, _ in ops_of(r) if g != "SWAP")
    assert "S" in names                      # the extra, once, forced
    assert names.count("S") == 1


def test_coherent_client_calling_the_interface_inside_a_branch_is_refused():
    """An interface call INSIDE a coherent branch makes the branch depend on
    a function-typed free variable, which the existing Case typing refuses
    before HandleFamily runs. Pinned: refused, not miscompiled."""
    sq = Plus(q, q)
    cl = Lam("f", QQ, q,
             CaseExpr(Var("s", sq), "l", "r", q, q,
                      Apply(Var("f", QQ), Var("l", q)),
                      Apply(Var("f", QQ), Seq(Var("r", q), H(0, q)))))
    with pytest.raises(TypeCheckError):
        compile(HandleFamily((q,), (q,), (QQ,), q, (U_HS,), cl),
                env={"s": [0, 1]})


def test_family_typing_refusals():
    with pytest.raises(TypeCheckError, match="higher-order"):
        compile(HandleFamily((QQ,), (q,), (q,), q,
                             (Lam("a", QQ, Ten(q, q),
                                  Pair(Apply(Var("a", QQ), Var("x", q)),
                                       Var("y", q))),),
                             Lam("f", Arrow(QQ, q), q,
                                 Apply(Var("f", Arrow(QQ, q)), gate_lam(H)))),
                env={"x": [0], "y": [1]})
    with pytest.raises(TypeCheckError, match="ground client result"):
        compile(HandleFamily((q,), (q,), (q,), QQ,
                             (Lam("a", q, qq, Pair(Var("a", q), Var("y", q))),),
                             Lam("f", QQ, QQ, Lam("w", q, q,
                                                   Apply(Var("f", QQ),
                                                         Var("w", q))))),
                env={"y": [1]})
    with pytest.raises(TypeCheckError, match="provider 0 has type"):
        compile(HandleFamily((q,), (q,), (q,), q, (gate_lam(H),), CLIENT_FX),
                env={"x": [0]})
    with pytest.raises(TypeCheckError, match="client has type"):
        compile(HandleFamily((q,), (q,), (QQ,), q, (U_HS,), gate_lam(H)),
                env={"x": [0]})


def test_higher_order_extra_not_written_as_a_pair_component_is_refused():
    """A provider whose higher-order extra is not the second component of a
    syntactic pair cannot be retained in this slice: refused by name."""
    u = Lam("a", q, Ten(q, QQ),
            LetPair("b", "k", q, QQ, Pair(Seq(Var("a", q), H(0, q)),
                                          gate_lam(S)),
                    Pair(Var("b", q), Var("k", QQ))))
    # the normalizer substitutes the pair, so wrap the extra in a Seq to keep
    # the body from being a syntactic Pair(., Lam)
    u2 = Lam("a", q, Ten(q, QQ),
             Seq(Pair(Seq(Var("a", q), H(0, q)), gate_lam(S)),
                 __import__("lang.terms", fromlist=["Id"]).Id(Ten(q, QQ))))
    with pytest.raises(UnsupportedFrame, match="second component"):
        compile(HandleFamily((q,), (q,), (QQ,), q, (u2,), CLIENT_FX),
                env={"x": [0]})
    del u


# ===========================================================================
# E. Application and capture + continuation connect the same ports
# ===========================================================================

@pytest.mark.parametrize("materialize", MODES)
def test_neutral_capture_and_direct_application_agree_on_H(materialize):
    """λa. let (p,k) = d(a) in k (H p)   ==   λa. a (λy. H y)   (inverse law).

    Before the ordinary application's exit published its recorded operand
    order, from |0000> the first put the Hadamard amplitude on |0100> and
    the second on |1000>: two valid permutations that disagreed about which
    port receives the answer. Both now deliver it at a.Q."""
    cap = Lam("a", X_TY, q,
              LetPair("p", "k", q, QQ, Capture(q, q, q, Var("a", X_TY)),
                      Apply(Var("k", QQ), Seq(Var("p", q), H(0, q)))))
    app = Lam("a", X_TY, q, Apply(Var("a", X_TY), gate_lam(H)))
    r1 = compile(cap, materialize=materialize)
    r2 = compile(app, materialize=materialize)
    n = 4
    assert r1.circuit.n_qubits == r2.circuit.n_qubits == n

    def full(r):
        W = np.zeros((2 ** n, 2 ** n), complex)
        for c in range(2 ** n):
            circ = Circuit(n)
            for w in range(n):
                if (c >> (n - 1 - w)) & 1:
                    circ.X(w)
            circ.append(r.circuit)
            sv = circ.get_statevector()
            perm = list(r.perm.new_to_old)
            out = np.zeros_like(sv)
            for idx, amp in enumerate(sv):
                o = 0
                for j in range(n):
                    o |= ((idx >> (n - 1 - perm[j])) & 1) << (n - 1 - j)
                out[o] += amp
            W[:, c] = out
        return W

    np.testing.assert_allclose(full(r1), full(r2), atol=ATOL, rtol=0.0)


# ===========================================================================
# G. The closed unary slice: Capture -> LetPair -> Apply with issued faces
# ===========================================================================

def _block_swap(w):
    n = 2 * w
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = ((idx & ((1 << w) - 1)) << w) | (idx >> w)
        M[o, idx] = 1.0
    return M


def _lambda_operator(U):
    """Independent pin of the closed-function carrier chart for λx:T. U x
    (the acceptance pack's `lambda_operator`): blockswap @ (U (x) I)."""
    w = U.shape[0].bit_length() - 1
    return _block_swap(w) @ np.kron(U, np.eye(U.shape[0], dtype=complex))


def _full_operator_once(r):
    """The full register operator with the pending permutation applied once
    (new position j reads old position perm[j]); phase included."""
    n = r.circuit.n_qubits
    U = r.circuit.get_unitary()
    perm = list(r.perm.new_to_old)
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - perm[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M @ U


def _closed_hzh():
    """λx. let (p,k) = d(λh. H(h(H x))) in k (Z p)  :  Q -o Q."""
    return Lam("x", q, q,
               LetPair("p", "k", q, QQ, Capture(q, q, q, a_hxh()),
                       Apply(Var("k", QQ), Seq(Var("p", q), Z(0, q)))))


@pytest.mark.parametrize("materialize", MODES)
def test_closed_hzh_slice_two_wires_issued_faces_and_carrier_oracle(materialize):
    from compile.to_pytket import compile_with_artifacts
    from compile.frames import faces_to_indices
    r, arts = compile_with_artifacts(_closed_hzh(), materialize=materialize)
    # exactly the two public wires of the Q -o Q carrier, no fn_layout residual
    assert r.circuit.n_qubits == 2
    assert not [pt for pt in list(r.input_ports or []) + list(r.output_ports or [])
                if pt.name == "fn_layout"]
    # the three original gates, in order, on the live line (x at wire 0)
    gates = [(g, w) for g, w in ops_of(r) if g != "SWAP"]
    assert gates == [("H", [0]), ("Z", [0]), ("H", [0])]
    assert r.circuit.phase == 0.0
    # p resolves through the typed result record against the FINAL artifact:
    # the record references the issued face by (occurrence, side, factor),
    # and the artifact's face and chart are transported together when the
    # pending routing is materialized -- the same factor resolves to the live
    # line's coordinate in both views (0 deferred, 1 after the swap network).
    cap = [a for a in arts if isinstance(a.term, Capture)]
    assert len(cap) == 1
    cr = cap[0].continuation_result
    assert cr is not None and cr.logical == Ten(q, QQ)
    assert cr.placed_type == q and cr.retained_type == QQ
    sb = cap[0].selected_boundary
    assert sb.origin == "capture:result" and sb.is_derived
    live_egress = 1 if materialize else 0
    assert cr.resolve_placed(cap[0], "test: ") == (live_egress,)
    face = cap[0].letpair_egress_face
    assert tuple(face.factor_ids) == (cr.placed_factor_id,)
    assert face.check_against(sb.egress, cap[0].cut_id, "test: ")
    assert faces_to_indices(sb.egress, face, "test") == (0,)
    # k is a handle: no wire allocated before its application
    assert all(w < 0 for w in cr.handle_key)
    # the application publishes its ACTUAL result face
    app = [a for a in arts if isinstance(a.term, Apply)
           and a.selected_boundary is not None
           and getattr(a.selected_boundary, "origin", "") == "appcut:retained"]
    assert len(app) == 1
    face = app[0].letpair_egress_face
    assert face is not None and face.logical == q
    aidx = faces_to_indices(app[0].selected_boundary.egress, face, "test")
    assert [w for i in aidx for w in
            app[0].selected_boundary.egress.route.placements[i]] == [live_egress]
    assert app[0].selected_boundary.is_derived
    # the full two-wire operator, routing applied once, phase included,
    # equals the existing closed-function carrier oracle for λx. X x
    np.testing.assert_allclose(_full_operator_once(r), _lambda_operator(X_M),
                               atol=ATOL, rtol=0.0)
    if not materialize:
        assert list(r.perm.new_to_old) == [1, 0]
