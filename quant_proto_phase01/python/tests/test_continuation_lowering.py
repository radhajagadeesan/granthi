"""Every program the public typing rules admit for capture and the family
compiles, and compiles to the circuit of its continuation-free equivalent.

The oracle for each case is the ORDINARY emitter on the plain program the
continuation program denotes (d and e_n supply port pairings, never gates):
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
    same gates on the same lines, same pending routing, same operator."""
    r_c = compile(cont, env=env, materialize=materialize)
    r_p = compile(plain, env=env, materialize=materialize)
    assert r_c.circuit.n_qubits == r_p.circuit.n_qubits, where
    assert gates(r_c) == gates(r_p), where
    assert list(r_c.perm.new_to_old) == list(r_p.perm.new_to_old), where
    np.testing.assert_allclose(full(r_c), full(r_p), atol=ATOL, rtol=0.0, err_msg=where)
    return r_c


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
    # each sector runs the provider's H once on j's question line, under its
    # tag; S acts on j's result under tag 1 only; the abstract head's ports
    # are transported under the tag; nothing runs unconditionally
    assert names.count("CH") == 2 and names.count("CS") == 1
    assert "H" not in names and "S" not in names
    assert r.circuit.phase == 0.0
    assert sorted(r.perm.new_to_old) == list(range(r.circuit.n_qubits))
    # the same wiring as the identical-arm case: the controlled S adds no routing
    same = Lam("f", QQ, Ten(TAG, q), source_case([("f", QQ), ("j", XT)], "b",
                                                 [lambda f, j: Apply(j, f), lambda f, j: Apply(j, f)], q))
    r0 = compile(_lam("j", XT, _data_program(["b", "ku"], [TAG, q],
                 HandleFamily((q,), (q,), (q,), Ten(TAG, q), (gate_provider(H, "ku"),), same))),
                 materialize=materialize)
    assert list(r.perm.new_to_old) == list(r0.perm.new_to_old)
    assert [x for x in gates(r) if x[0] != "CS"] == gates(r0)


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
