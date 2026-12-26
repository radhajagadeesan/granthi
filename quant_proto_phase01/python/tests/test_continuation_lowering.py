"""Every program the public typing rules admit for capture and the family
compiles, and compiles to the circuit of its continuation-free equivalent.

The reference is the plain program the continuation program denotes.
The two terms may share signed port placement. Independent application
oracles live in test_open_signed_calls. For example,
λh. S (g h) captured and resumed on H is S (g (λy. H y)); the family over
u = λa. v (H a) is the split of v (H x); a coherent client is the coherent
case of the arms with the extras carried additively. Both permutation modes;
exact operators (phase included) on the full carrier; the pending routing
compared where the plain program is pure wiring.

The cases are the cut-lowering handoff's evidence list and the former
named refusals of LIMITATIONS.md section 12, as positive regressions.
"""
import numpy as np
import pytest

from lang.types import Q, Arrow, Ten, Unit, Plus, width
from lang.terms import (Lam, Apply, Var, Seq, H, S, Z, X, CX, Pair, LetPair, Id,
                        Capture, HandleFamily, DistR, PlusMap, UndistL)
from compile.to_pytket import compile, _substitute
from typing_.check import type_of

q = Q()
qq = Ten(q, q)
QQ = Arrow(q, q)
XT = Arrow(QQ, q)
TAG = Plus(Unit(), Unit())
MODES = [False, True]
ATOL = 1e-12

H_M = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
Z_M = np.diag([1.0 + 0j, -1.0 + 0j])
S_M = np.diag([1.0 + 0j, 1j])
SWAP_M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)


def seq(*ts):
    acc = ts[0]
    for t in ts[1:]:
        acc = Seq(acc, t)
    return acc


def ops(r):
    return [(c.op.get_name(), [x.index[0] for x in c.qubits]) for c in r.circuit.get_commands()]


def gates(r):
    return [(g, w) for g, w in ops(r) if g != "SWAP"]


def perm_matrix(new_to_old):
    n = len(new_to_old)
    M = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - new_to_old[j])) & 1:
                o |= 1 << (n - 1 - j)
        M[o, idx] = 1.0
    return M


def full(r):
    return perm_matrix(list(r.perm.new_to_old)) @ r.circuit.get_unitary()


def embed(n, M, wires):
    k = len(wires)
    rest = [w for w in range(n) if w not in wires]
    order = list(wires) + rest
    big = np.kron(M, np.eye(2 ** (n - k), dtype=complex))
    P = np.zeros((2 ** n, 2 ** n), complex)
    for idx in range(2 ** n):
        o = 0
        for j in range(n):
            if (idx >> (n - 1 - j)) & 1:
                o |= 1 << (n - 1 - order[j])
        P[o, idx] = 1.0
    return P @ big @ P.conj().T


def assert_same_circuit(cont, plain, materialize, *, env=None, where=""):
    """The continuation program and its plain equivalent: same wire count,
    same gates on the same lines, the same operator on the result positions.
    The continuation program is lowered through the typed cut graph, the
    plain one by the ordinary emitter; the two lay their SPENT lines (the
    input-side positions after the data has moved on) out by their own
    conventions, so those positions may be permuted between them."""
    r_c = compile(cont, env=env, materialize=materialize)
    r_p = compile(plain, env=env, materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits, where
    assert gates(r_c) == gates(r_p), where
    body = cont
    while isinstance(body, Lam):
        body = body.body
    n_out = width(type_of(body)[1])
    n = r_c.circuit.n_qubits
    A, R = full(r_c), full(r_p)
    if np.allclose(A, R, atol=ATOL, rtol=0.0):
        return r_c
    assert _reorder_input_side(A, R, n, n - n_out) is not None, \
        f"{where}: the operators differ beyond the order of spent lines"
    return r_c


def assert_same_circuit_operator(cont, plain, materialize, *, where=""):
    """Like assert_same_circuit without the gate-list pin: the two programs
    may draw a shared command once or once per sector."""
    r_c = compile(cont, materialize=materialize)
    r_p = compile(plain, materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits, where
    body = cont
    while isinstance(body, Lam):
        body = body.body
    n_out = width(type_of(body)[1])
    n = r_c.circuit.n_qubits
    A, R = full(r_c), full(r_p)
    if not np.allclose(A, R, atol=ATOL, rtol=0.0):
        assert _reorder_input_side(A, R, n, n - n_out) is not None, \
            f"{where}: the operators differ beyond the order of spent lines"
    return r_c


def _reorder_input_side(A, R, n, n_in):
    """A position permutation of the first n_in output positions with
    A == P R, or None (the result positions n_in.. are fixed)."""
    import itertools
    idx = np.arange(1 << n)
    bits = [(idx >> (n - 1 - j)) & 1 for j in range(n)]
    for sigma in itertools.permutations(range(n_in)):
        nto = list(sigma) + list(range(n_in, n))
        rows = np.zeros(1 << n, dtype=np.int64)
        for j in range(n):
            rows |= bits[nto[j]] << (n - 1 - j)
        PR = np.empty_like(R)
        PR[rows] = R
        if np.allclose(A, PR, atol=ATOL, rtol=0.0):
            return nto
    return None


# ============================================================================
# 1. Capture: forwarded holes and nested captures
# ============================================================================

def _closed(binders, body):
    for name, ty in reversed(binders):
        _dom, cod = type_of(body) if False else (None, None)
        body = Lam(name, ty, type_of(body)[1], body)
    return body


def _lam(name, ty, body):
    return Lam(name, ty, type_of(body)[1], body)


@pytest.mark.parametrize("materialize", MODES)
def test_forwarded_hole_resumed_equals_the_neutral_capture(materialize):
    """λg. let (p,k) = d(λh. S (g h)) in k (H p)  ==  λg. let (p,k) = d g in
    S (k (H p)), the neutral capture (itself pinned equal to the direct
    application λg. g (λy. H y) by the readout test), and the same routing
    as that direct application with S added on g's result line.

    The plain λg. S (g (λy. H y)) is not usable as the oracle: the ordinary
    emitter refuses a Seq whose producer applies an abstract function to a
    lambda value (one ingress state against four egress states) -- an
    ordinary-Apply limitation independent of continuations."""
    g = Var("g", XT)
    captured = Lam("h", QQ, q, Seq(Apply(g, Var("h", QQ)), S(0, q)))
    cont = _lam("g", XT, LetPair("p", "k", q, QQ, Capture(q, q, q, captured),
                                 Apply(Var("k", QQ), Seq(Var("p", q), H(0, q)))))
    neutral = _lam("g", XT, LetPair("p", "k", q, QQ, Capture(q, q, q, g),
                                    Seq(Apply(Var("k", QQ), Seq(Var("p", q), H(0, q))), S(0, q))))
    r = assert_same_circuit(cont, neutral, materialize, where="forwarded hole")
    direct = compile(_lam("g", XT, Apply(g, Lam("y", q, q, Seq(Var("y", q), H(0, q))))),
                     materialize=materialize)
    assert list(r.perm.new_to_old) == list(direct.perm.new_to_old)
    assert gates(r) == gates(direct) + [("S", [2])]


@pytest.mark.parametrize("materialize", MODES)
def test_forwarded_hole_as_a_value_is_the_neutral_capture_plus_s_on_the_result(materialize):
    """λg. d(λh. S (g h)) uses the same three ports as λg. d g: identical
    wiring, and exactly one S on g's result line."""
    g = Var("g", XT)
    cont = _lam("g", XT, Capture(q, q, q, Lam("h", QQ, q, Seq(Apply(g, Var("h", QQ)), S(0, q)))))
    neutral = _lam("g", XT, Capture(q, q, q, g))
    r_c = compile(cont, materialize=materialize)
    r_n = compile(neutral, materialize=materialize)
    assert r_c.circuit.n_qubits == r_n.circuit.n_qubits == 6
    assert gates(r_n) == []
    assert [g_ for g_, _ in gates(r_c)] == ["S"]
    assert list(r_c.perm.new_to_old) == list(r_n.perm.new_to_old)
    assert [w for g_, w in ops(r_c) if g_ == "SWAP"] == [w for g_, w in ops(r_n) if g_ == "SWAP"]
    # S acts on g's result line: wire 2 of the carrier [g.P, g.Q, g.R | p, k.Q, k.R]
    (s_wire,) = [w for g_, w in gates(r_c)]
    assert s_wire == [2]


@pytest.mark.parametrize("materialize", MODES)
def test_nested_capture_wires_as_x_and_s_y(materialize):
    """λx. λy. let (p,k) = d(λh. S (h x)) in let (p',k') = d(λh'. k (h' p)) in
    (p', k' y)  ==  λx. λy. (x, S y)."""
    inner = Capture(q, q, q, Lam("h", QQ, q, Seq(Apply(Var("h", QQ), Var("x", q)), S(0, q))))
    outer = Capture(q, q, q, Lam("h2", QQ, q, Apply(Var("k", QQ), Apply(Var("h2", QQ), Var("p", q)))))
    body = LetPair("p", "k", q, QQ, inner,
                   LetPair("p2", "k2", q, QQ, outer,
                           Pair(Var("p2", q), Apply(Var("k2", QQ), Var("y", q)))))
    cont = _lam("x", q, _lam("y", q, body))
    plain = _lam("x", q, _lam("y", q, Pair(Var("x", q), Seq(Var("y", q), S(0, q)))))
    assert_same_circuit(cont, plain, materialize, where="nested capture")


@pytest.mark.parametrize("materialize", MODES)
def test_retained_hole_connected_to_an_abstract_function_by_ports(materialize):
    """λx. λy. λg. let (p,k) = d(λh. (h x) y) in (p, k g)  ==  λx. λy. λg. (x, g y)."""
    hty = Arrow(q, QQ)
    cont = _lam("x", q, _lam("y", q, _lam("g", QQ,
                LetPair("p", "k", q, Arrow(QQ, q),
                        Capture(q, QQ, q, Lam("h", hty, q, Apply(Apply(Var("h", hty), Var("x", q)), Var("y", q)))),
                        Pair(Var("p", q), Apply(Var("k", Arrow(QQ, q)), Var("g", QQ)))))))
    plain = _lam("x", q, _lam("y", q, _lam("g", QQ, Pair(Var("x", q), Apply(Var("g", QQ), Var("y", q))))))
    assert_same_circuit(cont, plain, materialize, where="hole to abstract g")


# ============================================================================
# 2. Providers whose result is computed, higher-order B and K
# ============================================================================

V1 = Lam("z", q, Ten(q, QQ), Pair(Seq(Var("z", q), Z(0, q)), Lam("w", q, q, Seq(Var("w", q), H(0, q)))))
V1_TY = Arrow(q, Ten(q, QQ))


def _u_of(v, v_ty):
    """u = λa. v (H a): a provider whose result is computed by another function."""
    return Lam("a", q, v_ty.cod, Apply(v, Seq(Var("a", q), H(0, q))))


@pytest.mark.parametrize("materialize", MODES)
def test_computed_provider_with_a_higher_order_extra(materialize):
    """u = λa. v (H a) with v = λz. (Z z, λw. H w): let (c,k) = e(u, λf. f x)
    in (c, k y)  ==  (Z (H x), H y), exactly."""
    fam = HandleFamily((q,), (q,), (QQ,), q, (_u_of(V1, V1_TY),), Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q))))
    prog = _data_program(["x", "y"], [q, q],
                         LetPair("c", "k", q, QQ, fam, Pair(Var("c", q), Apply(Var("k", QQ), Var("y", q)))))
    r = compile(prog, materialize=materialize)
    np.testing.assert_allclose(full(r), carrier(data_map(2, [(H_M, (0,)), (Z_M, (0,)), (H_M, (1,))])),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_computed_provider_with_an_abstract_result_function(materialize):
    """The same client with v abstract: compiles to pure wiring plus the one
    H of u's prefix on x, on the complete type carrier."""
    v = Var("v", V1_TY)
    fam = HandleFamily((q,), (q,), (QQ,), q, (_u_of(v, V1_TY),), Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q))))
    cont = _lam("v", V1_TY, _data_program(["x", "y"], [q, q],
                LetPair("c", "k", q, QQ, fam, Pair(Var("c", q), Apply(Var("k", QQ), Var("y", q))))))
    r = compile(cont, materialize=materialize)
    assert r.circuit.n_qubits == width(type_of(cont)[1])
    assert [g_ for g_, _ in gates(r)] == ["H"]
    assert r.circuit.phase == 0.0
    assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits))


@pytest.mark.parametrize("materialize", MODES)
def test_computed_provider_with_a_higher_order_answer(materialize):
    """u = λa. v (H a) with v = λz. (λw. Z w, S z): e(u, λf. (f x) y) ==
    (Z y, S (H x)) as C ⊗ K, exactly."""
    v_ty = Arrow(q, Ten(QQ, q))
    v = Lam("z", q, Ten(QQ, q), Pair(Lam("w", q, q, Seq(Var("w", q), Z(0, q))), Seq(Var("z", q), S(0, q))))
    fty = Arrow(q, QQ)
    fam = HandleFamily((q,), (QQ,), (q,), q, (_u_of(v, v_ty),),
                       Lam("f", fty, q, Apply(Apply(Var("f", fty), Var("x", q)), Var("y", q))))
    prog = _data_program(["x", "y"], [q, q], fam)
    r = compile(prog, materialize=materialize)
    # result (C, K) = (Z y, S H x): output order [y, x]
    np.testing.assert_allclose(full(r), carrier(data_map(2, [(H_M, (0,)), (S_M, (0,)), (Z_M, (1,))], out=(1, 0))),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_computed_provider_with_a_product_answer(materialize):
    """u = λa. v (H a) with v = λz. ((H z, λw. Z w), c): e(u, λf. let (b,kk) =
    f x in kk b) == (Z (H (H x)), c) = (Z x, c), exactly; inputs [x, c]."""
    bt = Ten(q, QQ)
    v_ty = Arrow(q, Ten(bt, q))
    v = Lam("z", q, Ten(bt, q), Pair(Pair(Seq(Var("z", q), H(0, q)), Lam("w", q, q, Seq(Var("w", q), Z(0, q)))),
                                     Var("c", q)))
    fty = Arrow(q, bt)
    fam = HandleFamily((q,), (bt,), (q,), q, (_u_of(v, v_ty),),
                       Lam("f", fty, q, LetPair("b", "kk", q, QQ, Apply(Var("f", fty), Var("x", q)),
                                                Apply(Var("kk", QQ), Var("b", q)))))
    prog = _data_program(["x", "c"], [q, q], fam)
    r = compile(prog, materialize=materialize)
    np.testing.assert_allclose(full(r), carrier(data_map(2, [(H_M, (0,)), (H_M, (0,)), (Z_M, (0,))])),
                               atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_abstract_provider_result_as_the_extra_source(materialize):
    """u = λa. w a with w : Q ⊸ (Q ⊗ (Q ⊸ Q)) abstract (no pair literal):
    let (c,k) = e(u, λf. f x) in (c, k y) compiles to pure wiring on the
    complete carrier (the extra is w's own result port)."""
    w_ty = Arrow(q, Ten(q, QQ))
    u = Lam("a", q, Ten(q, QQ), Apply(Var("w", w_ty), Var("a", q)))
    fam = HandleFamily((q,), (q,), (QQ,), q, (u,), Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q))))
    cont = _lam("w", w_ty, _data_program(["x", "y"], [q, q],
                LetPair("c", "k", q, QQ, fam, Pair(Var("c", q), Apply(Var("k", QQ), Var("y", q))))))
    r = compile(cont, materialize=materialize)
    assert gates(r) == [] and r.circuit.phase == 0.0
    assert r.circuit.n_qubits == width(type_of(cont)[1])
    assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits))


# ============================================================================
# 3. Coherent arms: every arm in its own dependency order
# ============================================================================

def source_case(ctx, tag_var, arms, res_ty):
    """The Source.case lowering over a shared context: ctx = [(name, ty)],
    arms = two functions of the projected context variables, result res_ty.
    Pipeline ci; (DistR; (PlusMap; UndistL)) as Source.case emits it."""
    names = [n for n, _ in ctx]
    tys = [t for _, t in ctx]
    ctx_ty = tys[0]
    for t in tys[1:]:
        ctx_ty = Ten(ctx_ty, t)
    arm_in = Ten(ctx_ty, Unit())

    def destructure(src, syms, stys, body):
        if len(syms) == 1:
            return _substitute(body, syms[0], src)
        lt = stys[0]
        for t in stys[1:-1]:
            lt = Ten(lt, t)
        tmp = "ctxl%" + syms[-1]
        return LetPair(tmp, syms[-1], lt, stys[-1], src,
                       destructure(Var(tmp, lt), syms[:-1], stys[:-1], body))

    def arm(fn):
        locals_ = [Var(n + "%arm", t) for n, t in ctx]
        body = fn(*locals_)
        inner = destructure(Var("bctx", ctx_ty), [v.name for v in locals_], tys,
                            Pair(Var("barm", Unit()), body))
        return LetPair("bctx", "barm", ctx_ty, Unit(), Id(arm_in), inner)

    pipeline = Seq(Var("ci", Ten(ctx_ty, TAG)),
                   Seq(DistR(ctx_ty, Unit(), Unit()),
                       Seq(PlusMap(arm_in, arm_in, arm(arms[0]), arm(arms[1])),
                           UndistL(Unit(), Unit(), res_ty))))
    ctx_val = Var(names[0], tys[0])
    for n, t in ctx[1:]:
        ctx_val = Pair(ctx_val, Var(n, t))
    return Apply(Lam("ci", Ten(ctx_ty, TAG), Ten(TAG, res_ty), pipeline),
                 Pair(ctx_val, Var(tag_var, TAG)))


def gate_provider(g, extra):
    """λz. (G z, extra): the extra is the context line itself."""
    return Lam("z", q, qq, Pair(Seq(Var("z", q), g(0, q)), Var(extra, q)))


def data_map(n, gates_, out=None):
    U = np.eye(2 ** n, dtype=complex)
    for M, wires in gates_:
        U = embed(n, M, list(wires)) @ U
    if out is not None:
        U = perm_matrix(list(out)) @ U
    return U


def carrier(U):
    w = U.shape[0].bit_length() - 1
    return perm_matrix(list(range(w, 2 * w)) + list(range(w))) @ np.kron(U, np.eye(2 ** w, dtype=complex))


def _data_program(in_names, in_tys, body):
    """λin. let (a, (b, (c, ...))) = in in body, a closed data circuit."""
    ty = in_tys[-1]
    for t in reversed(in_tys[:-1]):
        ty = Ten(t, ty)
    cur = Var("in", ty)
    out = body
    rest_ty = ty
    binds = []
    for i, (n, t) in enumerate(zip(in_names[:-1], in_tys[:-1])):
        rest_ty = rest_ty.right
        binds.append((n, "rest%" + str(i), t, rest_ty, cur))
        cur = Var("rest%" + str(i), rest_ty)
    out = _substitute(out, in_names[-1], cur)
    for n, rn, t, rt, src in reversed(binds):
        out = LetPair(n, rn, t, rt, src, out)
    return Lam("in", ty, type_of(out)[1], out)


CTRL_SWAP = np.eye(8, dtype=complex)
CTRL_SWAP[4:, 4:] = SWAP_M


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_arms_read_the_shared_argument_from_different_components(materialize):
    """case b {0 → (f x, y); 1 → (f y, x)} with u = λz. (H z, ku):
    a tag-controlled exchange of x and y, then one provider run on the first
    component; the extra leaves once. Inputs [b, x, y, ku]."""
    client = Lam("f", QQ, Ten(TAG, qq),
                 source_case([("f", QQ), ("x", q), ("y", q)], "b",
                             [lambda f, x, y: Pair(Apply(f, x), y),
                              lambda f, x, y: Pair(Apply(f, y), x)], qq))
    fam = HandleFamily((q,), (q,), (q,), Ten(TAG, qq), (gate_provider(H, "ku"),), client)
    prog = _data_program(["b", "x", "y", "ku"], [TAG, q, q, q], fam)
    r = compile(prog, materialize=materialize)
    U = data_map(4, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,))])
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("providers", ["concrete", "opaque"])
@pytest.mark.parametrize("materialize", MODES)
def test_coherent_arms_call_two_providers_in_opposite_orders(providers, materialize):
    """case b {0 → g (f x); 1 → f (g x)} with f = H, g = Z: diag(ZH, HZ) ⊗ I₄
    at [b, x, Ku, Kv]; the extras keep their provider order."""
    if providers == "concrete":
        provs = (gate_provider(H, "ku"), gate_provider(Z, "kv"))
    else:
        provs = (Var("u", Arrow(q, qq)), Var("v", Arrow(q, qq)))
    client = Lam("fs", Ten(QQ, QQ), Ten(TAG, q),
                 LetPair("f", "g", QQ, QQ, Var("fs", Ten(QQ, QQ)),
                         source_case([("f", QQ), ("g", QQ), ("x", q)], "b",
                                     [lambda f, g, x: Apply(g, Apply(f, x)),
                                      lambda f, g, x: Apply(f, Apply(g, x))], q)))
    fam = HandleFamily((q, q), (q, q), (q, q), Ten(TAG, q), provs, client)
    if providers == "concrete":
        prog = _data_program(["b", "x", "ku", "kv"], [TAG, q, q, q], fam)
        r = compile(prog, materialize=materialize)
        U = np.zeros((16, 16), complex)
        U[:8, :8] = np.kron(Z_M @ H_M, np.eye(4))
        U[8:, 8:] = np.kron(H_M @ Z_M, np.eye(4))
        np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)
    else:
        # opaque providers: pure wiring; the two sectors pair the same typed
        # ports (compared structurally) and specialize to the concrete case
        prog = _lam("u", Arrow(q, qq), _lam("v", Arrow(q, qq), _data_program(["b", "x"], [TAG, q], fam)))
        r = compile(prog, materialize=materialize)
        assert r.circuit.phase == 0.0
        assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits))


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_arms_use_the_interface_through_an_abstract_function(materialize):
    """case b {0 → j f; 1 → S (j f)} with j : (Q ⊸ Q) ⊸ Q abstract and
    u = λz. (H z, ku): both arms hand f to j's domain once; S only in sector 1.
    Equals the plain coherent case over j (λz. H z) with ku carried."""
    client = Lam("f", QQ, Ten(TAG, q),
                 source_case([("f", QQ), ("j", XT)], "b",
                             [lambda f, j: Apply(j, f),
                              lambda f, j: Seq(Apply(j, f), S(0, q))], q))
    fam = HandleFamily((q,), (q,), (q,), Ten(TAG, q), (gate_provider(H, "ku"),), client)
    cont = _lam("j", XT, _data_program(["b", "ku"], [TAG, q], fam))
    r = compile(cont, materialize=materialize)
    assert r.circuit.n_qubits == width(type_of(cont)[1])
    names = [g_ for g_, _ in gates(r)]
    # S acts on j's result under tag 1 only; the provider's H runs on j's
    # question line in both sectors (once under each tag, or once unguarded
    # when the lowering hoists the common command); nothing else
    assert names.count("CS") == 1 and "S" not in names
    assert names.count("CH") + 2 * names.count("H") == 2
    assert r.circuit.phase == 0.0
    assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits))
    # the same operator as the plain coherent case over j with the provider's
    # lambda as the operand and ku carried beside the result
    plain = _lam("j", XT, _data_program(["b", "ku"], [TAG, q], Pair(
        source_case([("j", XT)], "b",
                    [lambda j: Apply(j, Lam("z", q, q, Seq(Var("z", q), H(0, q)))),
                     lambda j: Seq(Apply(j, Lam("z", q, q, Seq(Var("z", q), H(0, q)))), S(0, q))], q),
        Var("ku", q))))
    assert_same_circuit_operator(cont, plain, materialize, where="interface through an abstract head")


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_arms_call_two_providers_in_the_same_order(materialize):
    """Both arms f (g x) with f = H, g = Z: H Z on x in both sectors, the
    extras in provider order; inputs [b, x, ku, kv]."""
    client = Lam("fs", Ten(QQ, QQ), Ten(TAG, q),
                 LetPair("f", "g", QQ, QQ, Var("fs", Ten(QQ, QQ)),
                         source_case([("f", QQ), ("g", QQ), ("x", q)], "b",
                                     [lambda f, g, x: Apply(f, Apply(g, x)),
                                      lambda f, g, x: Apply(f, Apply(g, x))], q)))
    fam = HandleFamily((q, q), (q, q), (q, q), Ten(TAG, q), (gate_provider(H, "ku"), gate_provider(Z, "kv")), client)
    prog = _data_program(["b", "x", "ku", "kv"], [TAG, q, q, q], fam)
    r = compile(prog, materialize=materialize)
    U = data_map(4, [(Z_M, (1,)), (H_M, (1,))])
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_arm_calls_the_provider_in_one_sector_only(materialize):
    """case b {0 → (f x, y); 1 → (x, f y)}: H on x under tag 0, H on y under
    tag 1; the extra leaves once."""
    client = Lam("f", QQ, Ten(TAG, qq),
                 source_case([("f", QQ), ("x", q), ("y", q)], "b",
                             [lambda f, x, y: Pair(Apply(f, x), y),
                              lambda f, x, y: Pair(x, Apply(f, y))], qq))
    fam = HandleFamily((q,), (q,), (q,), Ten(TAG, qq), (gate_provider(H, "ku"),), client)
    prog = _data_program(["b", "x", "y", "ku"], [TAG, q, q, q], fam)
    r = compile(prog, materialize=materialize)
    U = np.zeros((16, 16), complex)
    U[:8, :8] = np.kron(np.kron(H_M, np.eye(2)), np.eye(2))
    U[8:, 8:] = np.kron(np.kron(np.eye(2), H_M), np.eye(2))
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


# ============================================================================
# 5. The common boundary contract (the cut-lowering handoff's repair list)
# ============================================================================
#
# Constant-and-yank: the case d and the eliminations e_n supply FIXED typed
# port pairings, so every connection is made at the cut while the ports are
# still open and the ordinary emitter draws the resulting circuit. An extra
# applied after the case is applied inside each alternative to the same
# shared context; an extra that escapes unapplied leaves as its own
# [in | out] carrier; a spent port keeps its original codes; a nested
# capture connects to the enclosing handler's recorded ports.

from compile.to_pytket import compile_with_artifacts
from compile.frames import (JoinRoute, ChartFactor, FactorSource, SourcePortRef,
                            BoundaryChart, relational_product, scatter_code)

X_M = np.array([[0, 1], [1, 0]], complex)
CX_M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
D3 = Plus(Plus(Unit(), Unit()), Unit())
KQ = Arrow(q, q)
TQ = Ten(TAG, q)
TQQ = Ten(TAG, qq)


def assert_same_operator(cont, plain, materialize, *, env=None, where=""):
    """Same wire count, same gates as a multiset, same exact operator on the
    full carrier (the pending routing may differ on leftover lines)."""
    r_c = compile(cont, env=env, materialize=materialize)
    r_p = compile(plain, env=env, materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits, where
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0, err_msg=where)
    return r_c


def _components_client(k_ty):
    """λf. case b {0 → (f x, y); 1 → (f y, x)}: the shared argument from
    different components."""
    return Lam("f", QQ, TQQ,
               source_case([("f", QQ), ("x", q), ("y", q)], "b",
                           [lambda f, x, y: Pair(Apply(f, x), y),
                            lambda f, x, y: Pair(Apply(f, y), x)], qq))


U_HS = Lam("z", q, Ten(q, KQ), Pair(Seq(Var("z", q), H(0, q)),
                                    Lam("t", q, q, Seq(Var("t", q), S(0, q)))))


def _case_ref():
    """The plain coherent case the components client denotes with u = H."""
    return source_case([("x", q), ("y", q)], "b",
                       [lambda x, y: Pair(Seq(x, H(0, q)), y),
                        lambda x, y: Pair(Seq(y, H(0, q)), x)], qq)


@pytest.mark.parametrize("materialize", MODES)
def test_d3_family_balances_both_polarities_with_typed_spent_ports(materialize):
    """λu g. let%handle f = u in H (g f) with u : D3 ⊸ (Q ⊗ Q) and
    g : (D3 ⊸ Q) ⊸ Q abstract: the ports the family consumed leave its
    boundary with their ORIGINAL codes (a D3 slot keeps three codes on two
    wires), so ingress and egress both count 144 states, and the one H sits
    on g's result port."""
    u_ty, g_ty = Arrow(D3, qq), Arrow(Arrow(D3, q), q)
    client = Lam("f", Arrow(D3, q), q,
                 Seq(Apply(Var("g", g_ty), Var("f", Arrow(D3, q))), H(0, q)))
    fam = HandleFamily((D3,), (q,), (q,), q, (Var("u", u_ty),), client)
    prog = _lam("u", u_ty, _lam("g", g_ty, fam))
    r = compile(prog, materialize=materialize)
    assert r.circuit.n_qubits == width(type_of(prog)[1]) == 10
    # one H, on g's answer line (position 8 of the carrier reads it)
    assert [g_ for g_, _ in gates(r)] == ["H"]
    if not materialize:
        (h_q,) = gates(r)[0][1]
        assert r.perm.new_to_old[8] == h_q          # C is g's result port
    # the same wiring as the client without the H: the H is the only
    # difference, on the result line
    plain = _lam("u", u_ty, _lam("g", g_ty, HandleFamily(
        (D3,), (q,), (q,), q, (Var("u", u_ty),),
        Lam("f", Arrow(D3, q), q, Apply(Var("g", g_ty), Var("f", Arrow(D3, q)))))))
    r0 = compile(plain, materialize=materialize)
    assert gates(r0) == [] and list(r0.perm.new_to_old) == list(r.perm.new_to_old)


@pytest.mark.parametrize("materialize", MODES)
def test_one_extra_applied_after_the_coherent_case(materialize):
    """let (c, k) = (let%handle f = u in case b {0 → (f x, y); 1 → (f y, x)})
    in (c, k w) with u = λz. (H z, λt. S t): CSWAP(b; x, y), H on the
    answer, S on w. Inputs [b, x, y, w]."""
    fam = HandleFamily((q,), (q,), (KQ,), TQQ, (U_HS,), _components_client(KQ))
    body = LetPair("c", "k", TQQ, KQ, fam,
                   Pair(Var("c", TQQ), Apply(Var("k", KQ), Var("w", q))))
    prog = _data_program(["b", "x", "y", "w"], [TAG, q, q, q], body)
    r = compile(prog, materialize=materialize)
    U = data_map(4, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (S_M, (3,))])
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_two_extras_consumed_after_the_case(materialize):
    """f applies H with extra X, g applies Z with extra S; arms g (f x) and
    f (g x); the extras act on later inputs y and z. The exact operator on
    [b, x, y, z] is diag(ZH, HZ) ⊗ X ⊗ S."""
    f_prov = Lam("z", q, Ten(q, KQ), Pair(Seq(Var("z", q), H(0, q)),
                                          Lam("t", q, q, Seq(Var("t", q), X(0, q)))))
    g_prov = Lam("z", q, Ten(q, KQ), Pair(Seq(Var("z", q), Z(0, q)),
                                          Lam("t", q, q, Seq(Var("t", q), S(0, q)))))
    FG = Ten(QQ, QQ)
    client = Lam("fg", FG, TQ, LetPair("f", "g", QQ, QQ, Var("fg", FG),
                 source_case([("f", QQ), ("g", QQ), ("x", q)], "b",
                             [lambda f, g, x: Apply(g, Apply(f, x)),
                              lambda f, g, x: Apply(f, Apply(g, x))], q)))
    fam = HandleFamily((q, q), (q, q), (KQ, KQ), TQ, (f_prov, g_prov), client)
    KK = Ten(KQ, KQ)
    body = LetPair("c", "ks", TQ, KK, fam,
                   LetPair("kf", "kg", KQ, KQ, Var("ks", KK),
                           Pair(Var("c", TQ), Pair(Apply(Var("kf", KQ), Var("y", q)),
                                                   Apply(Var("kg", KQ), Var("z", q))))))
    prog = _data_program(["b", "x", "y", "z"], [TAG, q, q, q], body)
    r = compile(prog, materialize=materialize)
    U0 = np.zeros((16, 16), complex)
    U0[:8, :8] = np.kron(Z_M @ H_M, np.eye(4))
    U0[8:, 8:] = np.kron(H_M @ Z_M, np.eye(4))
    U = embed(4, S_M, [3]) @ embed(4, X_M, [2]) @ U0
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_escaping_extra_returned_is_its_own_carrier(materialize):
    """let (c, k) = (family over the components client) in (c, k): the
    unapplied extra leaves as the [in | out] carrier of λt. S t beside the
    coherent case -- the circuit of the plain (case, λt. S t)."""
    fam = HandleFamily((q,), (q,), (KQ,), TQQ, (U_HS,), _components_client(KQ))
    cont = _data_program(["b", "x", "y"], [TAG, q, q],
                         LetPair("c", "k", TQQ, KQ, fam, Pair(Var("c", TQQ), Var("k", KQ))))
    plain = _data_program(["b", "x", "y"], [TAG, q, q],
                          Pair(_case_ref(), Lam("t", q, q, Seq(Var("t", q), S(0, q)))))
    r = assert_same_operator(cont, plain, materialize, where="escaping extra")
    # the extra is re-hosted after the block and drawn ONCE at its export
    assert [g for g, _ in gates(r) if g in ("S", "CS")] == ["S"]


@pytest.mark.parametrize("materialize", MODES)
def test_escaping_extra_handed_to_an_abstract_function(materialize):
    """(c, r k) with r : (Q ⊸ Q) ⊸ Q abstract: the extra's carrier is
    spliced into r's domain port -- the circuit of (case, r (λt. S t))."""
    RT = Arrow(KQ, q)
    fam = HandleFamily((q,), (q,), (KQ,), TQQ, (U_HS,), _components_client(KQ))
    cont = _data_program(["r", "b", "x", "y"], [RT, TAG, q, q],
                         LetPair("c", "k", TQQ, KQ, fam,
                                 Pair(Var("c", TQQ), Apply(Var("r", RT), Var("k", KQ)))))
    plain = _data_program(["r", "b", "x", "y"], [RT, TAG, q, q],
                          Pair(_case_ref(), Apply(Var("r", RT),
                                                  Lam("t", q, q, Seq(Var("t", q), S(0, q))))))
    assert_same_operator(cont, plain, materialize, where="extra to abstract r")


@pytest.mark.parametrize("materialize", MODES)
def test_correlated_provider_extra_applied_after_the_case(materialize):
    """u = λz. let (z', a') = CX(z, a) in (H z', λw. CX(a', w)) at
    K = Q ⊸ (Q ⊗ Q), the components client, then k w after the case:
    CSWAP(b; x, y), CX(x, a), H(x), CX(a, w) on [b, x, y, a, w], output
    [b, answer, other, a', w']."""
    KQQ = Arrow(q, qq)
    u = Lam("z", q, Ten(q, KQQ),
            LetPair("z2", "a2", q, q, Seq(Pair(Var("z", q), Var("a", q)), CX(0, 1, qq)),
                    Pair(Seq(Var("z2", q), H(0, q)),
                         Lam("w", q, qq, Seq(Pair(Var("a2", q), Var("w", q)), CX(0, 1, qq))))))
    fam = HandleFamily((q,), (q,), (KQQ,), TQQ, (u,), _components_client(KQQ))
    body = LetPair("c", "k", TQQ, KQQ, fam,
                   Pair(Var("c", TQQ), Apply(Var("k", KQQ), Var("w", q))))
    prog = _data_program(["b", "x", "y", "a", "w"], [TAG, q, q, q, q], body)
    r = compile(prog, materialize=materialize)
    U = data_map(5, [(CTRL_SWAP, (0, 1, 2)), (CX_M, (1, 3)), (H_M, (1,)), (CX_M, (3, 4))])
    np.testing.assert_allclose(full(r), carrier(U), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("provider", ["abstract", "concrete"])
@pytest.mark.parametrize("materialize", MODES)
def test_capture_inside_the_handler_connects_to_its_recorded_ports(provider, materialize):
    """let%handle f = u in let (p, k) = d(λh. f (h x)) in k p  ==
    let%handle f = u in f x: the retained computation calls the enclosing
    interface, whose provider runs when the value is connected."""
    if provider == "abstract":
        u, ins, tys = Var("u", Arrow(q, qq)), ["x"], [q]
    else:
        u, ins, tys = gate_provider(H, "ku"), ["x", "ku"], [q, q]
    hole = Lam("h", QQ, q, Apply(Var("f", QQ), Apply(Var("h", QQ), Var("x", q))))
    nested = Lam("f", QQ, q, LetPair("p", "k", q, QQ, Capture(q, q, q, hole),
                                     Apply(Var("k", QQ), Var("p", q))))
    direct = Lam("f", QQ, q, Apply(Var("f", QQ), Var("x", q)))

    def prog(client):
        body = _data_program(ins, tys, HandleFamily((q,), (q,), (q,), q, (u,), client))
        return _lam("u", Arrow(q, qq), body) if provider == "abstract" else body
    r = assert_same_operator(prog(nested), prog(direct), materialize, where="capture in handler")
    if provider == "concrete":
        assert gates(r) == gates(compile(prog(direct), materialize=materialize))


def _placement_parts():
    M = Lam("m", TQ, TQ, LetPair("mb", "mx", TAG, q, Var("m", TQ),
                                 source_case([("mx", q)], "mb",
                                             [lambda v: v, lambda v: Seq(v, X(0, q))], q)))
    cap = Capture(q, TQ, Ten(TQ, q),
                  Lam("h", Arrow(q, TQ), Ten(TQ, q), Pair(Apply(Var("h", Arrow(q, TQ)), Var("x", q)),
                                                           Var("z", q))))
    arg = Pair(Var("b", TAG), Var("w", q))
    return M, cap, arg


@pytest.mark.parametrize("order", ["k-first", "p-first"])
@pytest.mark.parametrize("materialize", MODES)
def test_retained_application_to_a_coherent_value_beside_the_question(order, materialize):
    """let (p, k) = d(λh. (h x, z)) in (k (M arg), p) and (p, k (M arg)) with
    M a coherent case: the live question and the relational argument keep
    separate supports; the circuits are ((M arg, z), x) and (x, (M arg, z))."""
    M, cap, arg = _placement_parts()
    KT = Arrow(TQ, Ten(TQ, q))
    ka = Apply(Var("k", KT), Apply(M, arg))
    if order == "k-first":
        body, plain = Pair(ka, Var("p", q)), Pair(Pair(Apply(M, arg), Var("z", q)), Var("x", q))
    else:
        body, plain = Pair(Var("p", q), ka), Pair(Var("x", q), Pair(Apply(M, arg), Var("z", q)))
    ins, tys = ["x", "z", "b", "w"], [q, q, TAG, q]
    cont = _data_program(ins, tys, LetPair("p", "k", q, KT, cap, body))
    r = compile(cont, materialize=materialize)
    r_p = compile(_data_program(ins, tys, plain), materialize=materialize)
    assert r.circuit.n_qubits == r_p.circuit.n_qubits
    np.testing.assert_allclose(full(r), full(r_p), atol=ATOL, rtol=0.0)


@pytest.mark.parametrize("materialize", MODES)
def test_retained_application_to_a_relational_argument(materialize):
    """k (M arg) with M the Source program cont_coherent_prepared (a
    correlated provider under a prepared coherent case): the argument's
    ingress is a RELATION, kept as such beside the captured context by the
    relational product; the circuit is ((M arg, z), x)."""
    import json, os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ocaml"))
    from bridge import parse_term
    with open(os.path.join(os.path.dirname(__file__), "fixtures",
                           "cont_coherent_prepared.json"), encoding="utf-8") as fh:
        M = parse_term(json.load(fh))
    A, B = type_of(M)[1].dom, type_of(M)[1].cod
    cap = Capture(q, B, Ten(B, q),
                  Lam("h", Arrow(q, B), Ten(B, q), Pair(Apply(Var("h", Arrow(q, B)), Var("x", q)),
                                                        Var("z", q))))
    KT = Arrow(B, Ten(B, q))
    arg = Pair(Var("b", TAG), Pair(Var("x1", q), Pair(Var("a", q), Var("t", q))))
    assert type_of(arg)[1] == A
    ins, tys = ["x", "z", "b", "x1", "a", "t"], [q, q, TAG, q, q, q]
    cont = _data_program(ins, tys, LetPair("p", "k", q, KT, cap,
                                            Pair(Apply(Var("k", KT), Apply(M, arg)), Var("p", q))))
    plain = _data_program(ins, tys, Pair(Pair(Apply(M, arg), Var("z", q)), Var("x", q)))
    r, arts = compile_with_artifacts(cont, materialize=materialize)
    r_p = compile(plain, materialize=materialize)
    # 17 wires: the exact circuit (gates on the same lines, same routing)
    # stands for the operator the simulator cannot hold
    assert r.circuit.n_qubits == r_p.circuit.n_qubits
    assert gates(r) == gates(r_p)
    assert list(r.perm.new_to_old) == list(r_p.perm.new_to_old)
    # the evidence comes from the same compilation: one root artifact with
    # the lowering's issued charts
    root = arts[0]
    assert root.term is cont and root.selected_boundary.is_derived
    assert root.selected_boundary.egress.dim == r.output_frame.dim


@pytest.mark.parametrize("materialize", MODES)
def test_retained_application_to_a_wiring_case_beside_the_question(materialize):
    """(p, k a) with a = case b {0 → v; 1 → v}: pure wiring, (x, ((b, v), z))."""
    cap = Capture(q, TQ, Ten(TQ, q),
                  Lam("h", Arrow(q, TQ), Ten(TQ, q), Pair(Apply(Var("h", Arrow(q, TQ)), Var("x", q)),
                                                           Var("z", q))))
    a = source_case([("v", q)], "b", [lambda v: v, lambda v: v], q)
    KT = Arrow(TQ, Ten(TQ, q))
    cont = LetPair("p", "k", q, KT, cap, Pair(Var("p", q), Apply(Var("k", KT), a)))
    plain = Pair(Var("x", q), Pair(Pair(Var("b", TAG), Var("v", q)), Var("z", q)))
    env = {"x": [0], "z": [1], "b": [2], "v": [3]}
    r = assert_same_operator(cont, plain, materialize, env=env, where="(p, k a)")
    assert gates(r) == []


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_block_beside_a_live_pair_component_keeps_its_slot(materialize):
    """(y, case b {v | v}) and (case b {v | v}, y): the block's result is
    routed to ITS slot; the live sibling keeps its position (the block used
    to install an absolute register ordering, displacing y to the end)."""
    a = source_case([("v", q)], "b", [lambda v: v, lambda v: v], q)
    env = {"y": [0], "b": [1], "v": [2]}
    r1 = compile(Pair(Var("y", q), a), env=env, materialize=materialize)
    r2 = compile(Pair(a, Var("y", q)), env=env, materialize=materialize)
    if materialize:
        np.testing.assert_allclose(r1.circuit.get_unitary(), np.eye(8), atol=ATOL)
        np.testing.assert_allclose(r2.circuit.get_unitary(), perm_matrix([1, 2, 0]), atol=ATOL)
    else:
        assert list(r1.perm.new_to_old) == [0, 1, 2]
        assert list(r2.perm.new_to_old) == [1, 2, 0]
    np.testing.assert_allclose(full(r1), np.eye(8), atol=ATOL)
    np.testing.assert_allclose(full(r2), perm_matrix([1, 2, 0]), atol=ATOL)


def _factor(fid, n_qubits, codes, logical=None):
    return ChartFactor(factor_id=fid,
                       source=FactorSource((SourcePortRef(ref=fid, origin_cut="t", path=("t", fid)),)),
                       name=fid, owner="t", n_qubits=n_qubits, codes=tuple(codes),
                       role="operand", logical=logical)


def test_relational_product_extends_rows_and_keeps_their_ancestry():
    """The relation {(0,1), (1,0)} on wires 0 and 1 of a three-wire register,
    beside an independent Q on wire 2: exactly the ordered codes [2,3,4,5],
    every row extended by the Q state, every (factor combination, row)
    source pair recorded, in either factor order."""
    a, b, qf = _factor("a", 1, (0, 1)), _factor("b", 1, (0, 1)), _factor("q", 1, (0, 1))
    anti = JoinRoute(label="anti", parts=(a, b), placements=((0,), (1,)),
                     rows=((0, 1), (1, 0)), sources=((0, 1), (1, 0)),
                     codes=(2, 4), support=(0, 1), n_qubits=3)
    for lead in (False, True):
        jr = relational_product(anti, (qf,), ((2,),), 3, "anti|q", lead=lead)
        assert isinstance(jr, JoinRoute) and not jr.reconstructible
        assert sorted(jr.codes) == [2, 3, 4, 5]
        assert len(jr.rows) == 4 and len(set(jr.sources)) == 4
        assert [f.factor_id for f in jr.parts] == (["q", "a", "b"] if lead else ["a", "b", "q"])
        for row, code, (ci, bi) in zip(jr.rows, jr.codes, jr.sources):
            orig = row[1:] if lead else row[:2]
            assert orig == anti.rows[bi]
            qv = row[0] if lead else row[2]
            assert qv == ci
            assert code == anti.codes[bi] | scatter_code(qv, (2,), 3)
        ch = BoundaryChart(n_qubits=3, codes=tuple(jr.codes), route=jr, label=jr.label,
                           space="ambient", support_wires=tuple(jr.support))
        ch.validate_joint()
        # a diagonal never becomes a Cartesian product
        assert jr.as_chart_route() is None
    # overlap with the relation's support is refused
    with pytest.raises(Exception):
        relational_product(anti, (qf,), ((1,),), 3, "bad")


# ============================================================================
# 6. Composition review: a callable extra through its consumer's derivation,
#    nested captures that merge only pending work
# ============================================================================
#
# Each case first checks the ordinary equivalent against an independent
# matrix, then the continuation program against the same matrix (the
# architect's composition review of 75e7afc, as positive regressions).

from lang.terms import GlobalPhase
from typing_.check import assert_well_typed


def _assert_programs(actual, reference, expected_data, materialize):
    assert_well_typed(actual)
    assert type_of(actual) == type_of(reference)
    expected = carrier(expected_data)
    plain = compile(reference, materialize=materialize)
    np.testing.assert_allclose(full(plain), expected, atol=ATOL, rtol=0,
                               err_msg="ordinary control")
    result = compile(actual, materialize=materialize)
    np.testing.assert_allclose(full(result), expected, atol=ATOL, rtol=0,
                               err_msg="continuation program")
    return result


def _coherent_family():
    return HandleFamily((q,), (q,), (QQ,), TQQ, (U_HS,), _components_client(QQ))


@pytest.mark.parametrize("materialize", MODES)
def test_callable_extra_survives_a_second_coherent_context(materialize):
    """The first case's extra k is used once in each alternative of a second
    case over b2: k is handed into the alternatives as a deferred value (no
    carrier), each applies it to w under its own tag; CSWAP, H, S on w."""
    downstream = source_case([("k", QQ), ("w", q)], "b2",
                             [lambda k, w: Apply(k, w), lambda k, w: Apply(k, w)], q)
    actual_body = LetPair("c", "k", TQQ, QQ, _coherent_family(),
                          Pair(Var("c", TQQ), downstream))
    reference_body = Pair(_case_ref(), Pair(Var("b2", TAG), Seq(Var("w", q), S(0, q))))
    names, types = ["b", "x", "y", "b2", "w"], [TAG, q, q, TAG, q]
    expected = data_map(5, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (S_M, (4,))])
    _assert_programs(_data_program(names, types, actual_body),
                     _data_program(names, types, reference_body), expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_callable_extra_consumes_the_coherent_answer(materialize):
    """k applied to the case's own answer: the consumer cut reads a component
    of c, so it is made inside each alternative on that alternative's answer;
    the tag and the other component stay live."""
    use_answer = LetPair("tag_out", "xy", TAG, qq, Var("c", TQQ),
                         LetPair("answer", "other", q, q, Var("xy", qq),
                                 Pair(Var("tag_out", TAG),
                                      Pair(Apply(Var("k", QQ), Var("answer", q)),
                                           Var("other", q)))))
    actual_body = LetPair("c", "k", TQQ, QQ, _coherent_family(), use_answer)

    def hs(v):
        return Seq(Seq(v, H(0, q)), S(0, q))
    reference_body = source_case([("x", q), ("y", q)], "b",
                                 [lambda x, y: Pair(hs(x), y), lambda x, y: Pair(hs(y), x)], qq)
    names, types = ["b", "x", "y"], [TAG, q, q]
    expected = data_map(3, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (S_M, (1,))])
    _assert_programs(_data_program(names, types, actual_body),
                     _data_program(names, types, reference_body), expected, materialize)


def _call(name, argument):
    return Apply(Var(name, QQ), argument)


def _capture_q(body):
    return Capture(q, q, q, Lam("h", QQ, q, body))


def _recapture(first, resume):
    """The inner capture refers to the still-open part of the first."""
    forwarded = Capture(q, q, q, Lam("hh", QQ, q, _call("k", _call("hh", Var("p", q)))))
    return LetPair("p", "k", q, QQ, first,
                   LetPair("pp", "kk", q, QQ, forwarded, _call("kk", resume(Var("pp", q)))))


def _with_spectator(body):
    return _data_program(["x", "spare"], [q, q], Pair(body, Var("spare", q)))


@pytest.mark.parametrize("materialize", MODES)
def test_nested_capture_does_not_replay_a_flushed_gate(materialize):
    """The upstream H is already emitted when p is made available; merging
    the outer continuation into the inner fragment moves only its pending
    commands."""
    first = _capture_q(Seq(_call("h", Seq(Var("x", q), H(0, q))), S(0, q)))
    actual = _with_spectator(_recapture(first, lambda p: Seq(p, Z(0, q))))
    reference = _with_spectator(Seq(Seq(Seq(Var("x", q), H(0, q)), Z(0, q)), S(0, q)))
    expected = data_map(2, [(H_M, (0,)), (Z_M, (0,)), (S_M, (0,))])
    result = _assert_programs(actual, reference, expected, materialize)
    assert gates(result) == [("H", [0]), ("Z", [0]), ("S", [0])]


@pytest.mark.parametrize("materialize", MODES)
def test_nested_capture_discharges_fragment_phase_once(materialize):
    theta = np.pi / 4
    first = _capture_q(Seq(_call("h", Var("x", q)), GlobalPhase(theta, q)))
    actual = _with_spectator(_recapture(first, lambda p: p))
    reference = _with_spectator(Seq(Var("x", q), GlobalPhase(theta, q)))
    result = _assert_programs(actual, reference, np.exp(1j * theta) * np.eye(4), materialize)
    assert gates(result) == []


@pytest.mark.parametrize("materialize", MODES)
def test_recaptured_fragment_keeps_its_enclosing_provider_call(materialize):
    """The outer continuation's deferred provider call travels with the merge."""
    first = _capture_q(_call("f", _call("h", Var("x", q))))
    client = Lam("f", QQ, q, _recapture(first, lambda p: p))
    actual = _data_program(["x", "ku"], [q, q],
                           HandleFamily((q,), (q,), (q,), q, (gate_provider(H, "ku"),), client))
    reference = _data_program(["x", "ku"], [q, q], Pair(Seq(Var("x", q), H(0, q)), Var("ku", q)))
    result = _assert_programs(actual, reference, data_map(2, [(H_M, (0,))]), materialize)
    assert gates(result) == [("H", [0])]


@pytest.mark.parametrize("materialize", MODES)
def test_capture_connects_two_dependent_enclosing_providers(materialize):
    """d(λh. g (f (h x))) then k p: the providers run in dependency order on
    the value's lines; H then S on the live answer, both extras returned."""
    first = _capture_q(_call("g", _call("f", _call("h", Var("x", q)))))
    resume = LetPair("p", "k", q, QQ, first, _call("k", Var("p", q)))
    interfaces = Ten(QQ, QQ)
    client = Lam("fs", interfaces, q, LetPair("f", "g", QQ, QQ, Var("fs", interfaces), resume))
    family = HandleFamily((q, q), (q, q), (q, q), q,
                          (gate_provider(H, "ku"), gate_provider(S, "kv")), client)
    names = ["x", "ku", "kv"]
    actual = _data_program(names, [q, q, q], family)
    plain_answer = Seq(Seq(Var("x", q), H(0, q)), S(0, q))
    reference = _data_program(names, [q, q, q], Pair(plain_answer, Pair(Var("ku", q), Var("kv", q))))
    expected = data_map(3, [(H_M, (0,)), (S_M, (0,))])
    result = _assert_programs(actual, reference, expected, materialize)
    assert gates(result) == [("H", [0]), ("S", [0])]


# ============================================================================
# 7. Cut closure: one rule at every scope boundary (the architect's eight
#    cut-composition regressions on d777940, as positive tests)
# ============================================================================

from lang.terms import TwistPlus


def _check(actual, reference, expected, materialize):
    """Both programs against one independent full matrix. The result
    positions must agree exactly; the input-side positions hold spent lines,
    whose order is a layout convention of the lowering that produced the
    circuit (the typed cut graph for a continuation program, the ordinary
    emitter for a plain one), so they may be permuted."""
    assert_well_typed(actual)
    assert type_of(actual) == type_of(reference)
    for name, prog in (("reference", reference), ("continuation", actual)):
        r = compile(prog, materialize=materialize)
        A = full(r)
        if np.allclose(A, expected, atol=ATOL, rtol=0):
            continue
        body = prog
        while isinstance(body, Lam):
            body = body.body
        n = r.circuit.n_qubits
        n_out = width(type_of(body)[1])
        assert _reorder_input_side(A, expected, n, n - n_out) is not None, \
            f"{name}: the operator differs from the expected beyond the order of spent lines"


def _check_data(names, types, actual, reference, expected, materialize):
    _check(_data_program(names, types, actual), _data_program(names, types, reference),
           carrier(expected), materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_extra_crosses_a_capture_boundary(materialize):
    """let (c,k) = coherent family in let (p,j) = d(λh. k (h w)) in (c, j p):
    the consumer cut of k is the whole capture-and-resume (the pair's other
    component stays outside it); the operator is that of (c, k w)."""
    captured = _capture_q(_call("k", _call("h", Var("w", q))))
    use_extra = LetPair("p", "j", q, QQ, captured, Pair(Var("c", TQQ), _call("j", Var("p", q))))
    actual = LetPair("c", "k", TQQ, QQ, _coherent_family(), use_extra)
    reference = Pair(_case_ref(), Seq(Var("w", q), S(0, q)))
    expected = data_map(4, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (S_M, (3,))])
    _check_data(["b", "x", "y", "w"], [TAG, q, q, q], actual, reference, expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_coherent_extra_crosses_a_nested_family_boundary(materialize):
    """A later provider closes over k, uses it on w and returns its own
    extra: both extras keep their ownership, S acts once on w."""
    provider = Lam("a", q, qq, Pair(_call("k", Var("a", q)), Var("keep", q)))
    client = Lam("g", QQ, q, _call("g", Var("w", q)))
    nested = HandleFamily((q,), (q,), (q,), q, (provider,), client)
    actual = LetPair("c", "k", TQQ, QQ, _coherent_family(), Pair(Var("c", TQQ), nested))
    reference = Pair(_case_ref(), Pair(Seq(Var("w", q), S(0, q)), Var("keep", q)))
    expected = data_map(5, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (S_M, (3,))])
    _check_data(["b", "x", "y", "w", "keep"], [TAG, q, q, q, q], actual, reference, expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_extra_can_consume_the_returned_tag_after_selection(materialize):
    """k : QBool ⊸ QBool flips the returned tag: selection on the original
    tag (controlled exchange, H), then the extra -- re-hosted after the block
    as a deferred value -- flips the output tag once."""
    tag_arrow = Arrow(TAG, TAG)
    flip = Lam("b_in", TAG, TAG, Seq(Var("b_in", TAG), TwistPlus(Unit(), Unit())))
    provider = Lam("z", q, Ten(q, tag_arrow), Pair(Seq(Var("z", q), H(0, q)), flip))
    family = HandleFamily((q,), (q,), (tag_arrow,), TQQ, (provider,), _components_client(tag_arrow))
    actual = LetPair("c", "k", TQQ, tag_arrow, family,
                     LetPair("b_out", "value", TAG, qq, Var("c", TQQ),
                             Pair(Apply(Var("k", tag_arrow), Var("b_out", TAG)), Var("value", qq))))
    reference = LetPair("b_out", "value", TAG, qq, _case_ref(),
                        Pair(Seq(Var("b_out", TAG), TwistPlus(Unit(), Unit())), Var("value", qq)))
    expected = data_map(3, [(CTRL_SWAP, (0, 1, 2)), (H_M, (1,)), (X_M, (0,))])
    _check_data(["b", "x", "y"], [TAG, q, q], actual, reference, expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_two_coherent_extras_share_one_consumer_cut(materialize):
    """f's extra is X and g's extra is S; one later wire passes through
    kg (kf w): the two extras are planned as one cut, built once in each
    alternative; diag(ZH ⊗ SX, HZ ⊗ SX) on [b, x, w]."""
    def provider(gate, extra):
        action = Lam("t", q, q, Seq(Var("t", q), extra(0, q)))
        return Lam("z", q, Ten(q, QQ), Pair(Seq(Var("z", q), gate(0, q)), action))
    interfaces, answer = Ten(QQ, QQ), Ten(TAG, q)
    cases = source_case([("f", QQ), ("g", QQ), ("x", q)], "b",
                        [lambda f, g, x: Apply(g, Apply(f, x)),
                         lambda f, g, x: Apply(f, Apply(g, x))], q)
    client = Lam("fs", interfaces, answer, LetPair("f", "g", QQ, QQ, Var("fs", interfaces), cases))
    family = HandleFamily((q, q), (q, q), (QQ, QQ), answer, (provider(H, X), provider(Z, S)), client)
    actual = LetPair("c", "ks", answer, interfaces, family,
                     LetPair("kf", "kg", QQ, QQ, Var("ks", interfaces),
                             Pair(Var("c", answer), _call("kg", _call("kf", Var("w", q))))))
    ordinary_cases = source_case([("x", q)], "b",
                                 [lambda x: Seq(Seq(x, H(0, q)), Z(0, q)),
                                  lambda x: Seq(Seq(x, Z(0, q)), H(0, q))], q)
    reference = Pair(ordinary_cases, Seq(Seq(Var("w", q), X(0, q)), S(0, q)))
    expected = np.zeros((8, 8), dtype=complex)
    expected[:4, :4] = np.kron(Z_M @ H_M, S_M @ X_M)
    expected[4:, 4:] = np.kron(H_M @ Z_M, S_M @ X_M)
    _check_data(["b", "x", "w"], [TAG, q, q], actual, reference, expected, materialize)


def _context_delivering_capture():
    return _capture_q(Seq(Apply(Var("g", XT), Var("h", QQ)), S(0, q)))


@pytest.mark.parametrize("materialize", MODES)
def test_recapture_keeps_the_outer_destination_port(materialize):
    """The outer continuation delivers into abstract g; recaptured and
    resumed, the delivery is still owed and made: H on wire 0, S on 2,
    routing [1, 0, 3, 2]."""
    first = _context_delivering_capture()
    inner = _capture_q(_call("k", _call("h", Var("p", q))))
    second = LetPair("p1", "j", q, QQ, inner, _call("j", Seq(Var("p1", q), H(0, q))))
    actual = _lam("g", XT, LetPair("p", "k", q, QQ, first, second))
    reference = _lam("g", XT, LetPair("p", "k", q, QQ, first, _call("k", Seq(Var("p", q), H(0, q)))))
    expected = data_map(4, [(H_M, (0,)), (S_M, (2,))], out=(1, 0, 3, 2))
    _check(actual, reference, expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_branch_localization_keeps_a_deferred_destination_port(materialize):
    """Both arms apply a continuation that delivers into enclosing abstract
    g, to H p and Z p: the argument is prepared coherently, then the value
    is applied once, here, where its destination lives."""
    first = _context_delivering_capture()
    use_in_arms = source_case([("p", q), ("k", QQ)], "b",
                              [lambda p, k: Apply(k, Seq(p, H(0, q))),
                               lambda p, k: Apply(k, Seq(p, Z(0, q)))], q)
    choose_input = source_case([("p", q)], "b", [lambda p: Seq(p, H(0, q)), lambda p: Seq(p, Z(0, q))], q)
    reference_body = LetPair("bt", "v", TAG, q, choose_input, Pair(Var("bt", TAG), _call("k", Var("v", q))))

    def program(body):
        return _lam("g", XT, _lam("b", TAG, LetPair("p", "k", q, QQ, first, body)))
    zero = np.zeros((2, 2), dtype=complex)
    tag_action = np.block([[H_M, zero], [zero, Z_M]])
    expected = data_map(6, [(tag_action, (3, 0)), (S_M, (2,))], out=(1, 4, 5, 0, 3, 2))
    _check(program(use_in_arms), program(reference_body), expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_branch_localization_keeps_the_enclosing_provider_call(materialize):
    """Both arms apply a continuation that calls enclosing handled f (the
    one arm adds S): the provider runs once, here, and its extra leaves once."""
    first = _capture_q(_call("f", _call("h", Var("x", q))))
    use_in_arms = source_case([("p", q), ("k", QQ)], "b",
                              [lambda p, k: Apply(k, p), lambda p, k: Seq(Apply(k, p), S(0, q))], q)
    body = LetPair("p", "k", q, QQ, first, use_in_arms)
    client = Lam("f", QQ, Ten(TAG, q), body)
    actual = HandleFamily((q,), (q,), (q,), Ten(TAG, q), (gate_provider(H, "ku"),), client)
    plain = source_case([("x", q)], "b", [lambda x: Seq(x, H(0, q)), lambda x: Seq(Seq(x, H(0, q)), S(0, q))], q)
    reference = Pair(plain, Var("ku", q))
    controlled_s = np.diag([1, 1, 1, 1j])
    expected = data_map(3, [(H_M, (1,)), (controlled_s, (0, 1))])
    _check_data(["b", "x", "ku"], [TAG, q, q], actual, reference, expected, materialize)


@pytest.mark.parametrize("materialize", MODES)
def test_deferred_enclosing_provider_keeps_its_callable_answer(materialize):
    """u z = (λl. H l, z): under a capture the client applies the callable
    answer to y; H must act on y and u's input x leaves as K -- as a
    function carrier and when applied to data."""
    interface = Arrow(q, QQ)
    answer = Lam("l", q, q, Seq(Var("l", q), H(0, q)))
    provider = Lam("z", q, Ten(QQ, q), Pair(answer, Var("z", q)))
    hole_body = Apply(Apply(Var("f", interface), _call("h", Var("x", q))), Var("y", q))
    client = Lam("f", interface, q, LetPair("p", "k", q, QQ, _capture_q(hole_body), _call("k", Var("p", q))))
    family = HandleFamily((q,), (QQ,), (q,), q, (provider,), client)
    actual = _data_program(["x", "y"], [q, q], family)
    reference = _data_program(["x", "y"], [q, q], Pair(Seq(Var("y", q), H(0, q)), Var("x", q)))
    expected = data_map(2, [(H_M, (1,))], out=(1, 0))
    _check(actual, reference, carrier(expected), materialize)
    _check(Apply(actual, Id(qq)), Apply(reference, Id(qq)), expected, materialize)


# ---------------------------------------------------------------------------
# 8. One scoped import of enclosing interfaces across a coherent case:
#    the same rule with a retained delivery into an abstract port and with
#    a padded datatype (ownership and legal codes). Oracles: the direct
#    programs, compiled by the ordinary emitter.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("materialize", MODES)
def test_shared_import_delivers_into_an_abstract_port(materialize):
    """λg. λ(b,x,y). let (p,k) = d(λh. g (h x)) in case b {(k p, y) | (k y, p)}:
    the continuation owes a delivery into the abstract head g's port, and
    each arm discharges it on its own input. Oracle: case b {(g x, y) | (g y, x)}."""
    captured = _capture_q(Apply(Var("g", QQ), Apply(Var("h", QQ), Var("x", q))))
    arms = source_case([("p", q), ("k", QQ), ("y", q)], "b",
                       [lambda p, k, y: Pair(Apply(k, p), y),
                        lambda p, k, y: Pair(Apply(k, y), p)], qq)
    actual = _lam("g", QQ, _data_program(
        ["b", "x", "y"], [TAG, q, q], LetPair("p", "k", q, QQ, captured, arms)))
    reference = _lam("g", QQ, _data_program(
        ["b", "x", "y"], [TAG, q, q],
        source_case([("g", QQ), ("x", q), ("y", q)], "b",
                    [lambda g, x, y: Pair(Apply(g, x), y),
                     lambda g, x, y: Pair(Apply(g, y), x)], qq)))
    assert_well_typed(actual)
    assert type_of(actual) == type_of(reference)
    r_a = compile(actual, materialize=materialize)
    r_r = compile(reference, materialize=materialize)
    assert r_a.circuit.n_qubits == r_r.circuit.n_qubits == 8
    # the result (tag, (q, q)) sits at the last three positions and must agree
    # exactly; g's two spent slot lines leave in a path-dependent order, so
    # the five non-result positions may be permuted between the two paths
    _assert_equal_up_to_spent_order(r_a, r_r, result_positions=(5, 6, 7))


def _assert_equal_up_to_spent_order(r_a, r_r, result_positions):
    import itertools
    A, R = full(r_a), full(r_r)
    n = r_a.circuit.n_qubits
    free = [j for j in range(n) if j not in result_positions]
    for sigma in itertools.permutations(free):
        new_to_old = list(range(n))
        for j, src in zip(free, sigma):
            new_to_old[j] = src
        if np.allclose(A, perm_matrix(new_to_old) @ R, atol=ATOL, rtol=0):
            return new_to_old
    raise AssertionError("the operators differ beyond the order of spent lines")


@pytest.mark.parametrize("materialize", MODES)
def test_shared_import_keeps_padded_codes(materialize):
    """The capture-inside-a-handler program at D3 (three codes on two wires):
    let%handle f = (λz:D3. (z, ())) in let (p,k) = d(λh. f (h x)) in
    case b {(k p, y) | (k y, p)} with x, y : D3. The D3 ports of the imported
    provider and of the continuation keep their owners and codes through
    both alternatives (the chart checks balance 3-code factors on 2 wires).
    Oracle: case b {(x, y) | (y, x)}. (With a Q extra beside two D3 values
    the register is 12 wires, beyond pytket's simulation; the extra's
    ownership is pinned at Q by the bridge regression.)"""
    d3_arrow = Arrow(D3, D3)
    provider = Lam("z", D3, Ten(D3, Unit()), Pair(Var("z", D3), Id(Unit())))
    captured = Capture(D3, D3, D3, Lam("h", d3_arrow, D3,
                                       Apply(Var("f", d3_arrow),
                                             Apply(Var("h", d3_arrow), Var("x", D3)))))
    arms = source_case([("p", D3), ("k", d3_arrow), ("y", D3)], "b",
                       [lambda p, k, y: Pair(Apply(k, p), y),
                        lambda p, k, y: Pair(Apply(k, y), p)], Ten(D3, D3))
    client = Lam("f", d3_arrow, Ten(TAG, Ten(D3, D3)),
                 LetPair("p", "k", D3, d3_arrow, captured, arms))
    family = HandleFamily((D3,), (D3,), (Unit(),), Ten(TAG, Ten(D3, D3)),
                          (provider,), client)
    names, tys = ["b", "x", "y"], [TAG, D3, D3]
    actual = _data_program(names, tys, family)
    reference = _data_program(
        names, tys,
        source_case([("x", D3), ("y", D3)], "b",
                    [lambda x, y: Pair(x, y), lambda x, y: Pair(y, x)],
                    Ten(D3, D3)))
    assert_well_typed(actual)
    assert type_of(actual)[1].cod == Ten(type_of(reference)[1].cod, Unit())
    r_a = compile(actual, materialize=materialize)
    r_r = compile(reference, materialize=materialize)
    assert r_a.circuit.n_qubits == r_r.circuit.n_qubits == 10
    np.testing.assert_allclose(full(r_a), full(r_r), atol=ATOL, rtol=0)
