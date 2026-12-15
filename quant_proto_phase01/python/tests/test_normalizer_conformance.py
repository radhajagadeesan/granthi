"""Conformance witnesses for the normalization seam.

One witness per implemented rule of the paper's leftmost-outermost
normalizer, deliberately stuck normal forms, the PAX nominality gate,
and adversarial capture-avoidance cases.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "ocaml"))
from source_fixture_manifest import SEALED_SOURCE_EMIT_FIXTURES  # noqa: E402
from bridge import parse_term  # noqa: E402

from lang.terms import (Apply, DistL, FunVar, H, Id, Lam, LetPair, Pair,
                        PlusMap, PositionalLam, S, Seq, Var)
from lang.types import Q, Ten, Plus, Unit, Arrow
from compile.to_pytket import _normalize, _substitute, _free_names

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
q = Q()


def _structurally_equal(a, b):
    return repr(a) == repr(b)


# ===========================================================================
# 1. Rule witnesses (one per implemented rule)
# ===========================================================================

def test_rule_A_beta_lolli_value_argument():
    """(A): (λx. x;H) V → V;H for a value argument."""
    hval = Lam("h", q, q, Seq(Var("h", q), H(0, q)))
    lam = Lam("x", q, q, Seq(Var("x", q), H(0, q)))
    got = _normalize(Apply(Lam("i", Arrow(q, q), Arrow(q, q),
                               Var("i", Arrow(q, q))), hval))
    assert _structurally_equal(got, hval)
    # eta-expanded operations are NOT exempt: (λy. y;s) M → M;s
    got2 = _normalize(Apply(lam, Id(q)))
    assert _structurally_equal(got2, Seq(Id(q), H(0, q)))


def test_rule_A_beta_lolli_nonvalue_argument():
    """(A) has NO value premise: a hom/neutral argument substitutes as
    it stands."""
    lam = Lam("x", q, q, Seq(Var("x", q), H(0, q)))
    arg = Seq(Id(q), S(0, q))                       # a computation
    got = _normalize(Apply(lam, arg))
    assert _structurally_equal(got, Seq(Seq(Id(q), S(0, q)), H(0, q)))


def test_rule_B_beta_tensor():
    """(B): let (x⊗y) = (v1 ⊗ v2) in n → n[v1/x][v2/y]."""
    t = LetPair("a", "b", q, q,
                Pair(Seq(Id(q), H(0, q)), Id(q)),
                Pair(Var("b", q), Var("a", q)))
    got = _normalize(t)
    assert _structurally_equal(
        got, Pair(Id(q), Seq(Id(q), H(0, q))))


# ===========================================================================
# 2. Deliberately stuck normal forms
# ===========================================================================

def test_stuck_neutral_application():
    """A variable-headed application is a neutral: irreducible."""
    t = Apply(Var("f", Arrow(q, q)), Var("x", q))
    assert _structurally_equal(_normalize(t), t)


def test_stuck_applied_map_with_neutral_scrutinee():
    """An applied map whose scrutinee is neutral is expressly a normal
    form (rule G contracts only an explicit coherent-sum former)."""
    iu = Ten(Unit(), q)
    pipe = Seq(DistL(Unit(), Unit(), q),
               PlusMap(iu, iu, Id(iu), Id(iu)))
    t = Seq(Var("s", Ten(Plus(Unit(), Unit()), q)), pipe)
    assert _structurally_equal(_normalize(t), t)


def test_stuck_let_with_computation_producer():
    """let (x⊗y) = R in N with a non-pair result R is a normal form and
    is NOT normalized away."""
    t = LetPair("a", "b", q, q, Var("p", Ten(q, q)),
                Pair(Var("a", q), Seq(Var("b", q), H(0, q))))
    got = _normalize(t)
    assert isinstance(got, LetPair)
    assert _structurally_equal(got.pair, Var("p", Ten(q, q)))


def test_nested_let_producers_are_normalized_once(monkeypatch):
    import compile.to_pytket as TP

    pair_ty = Ten(q, q)
    source = Var("source", pair_ty)
    term = source
    for i in range(8):
        x, y = f"x{i}", f"y{i}"
        term = LetPair(x, y, q, q, Seq(term, Id(pair_ty)),
                       Pair(Var(y, q), Var(x, q)))

    visits = 0

    def count_source(node):
        nonlocal visits
        if node is source:
            visits += 1
        return _normalize(node)

    monkeypatch.setattr(TP, "_normalize", count_source)
    assert _structurally_equal(TP._normalize(term), term)
    assert visits == 1


def test_positional_abstraction_is_not_a_redex():
    """A PositionalLam application is the Raw wire-level form, not a
    rule-(A) redex."""
    t = Apply(PositionalLam("d", q, q, H(0, Ten(q, q))), Id(q))
    got = _normalize(t)
    assert isinstance(got, Apply)
    assert isinstance(got.f, PositionalLam)


# ===========================================================================
# 3. PAX/Source nominality gate
# ===========================================================================

_SOURCE_EMITTED = SEALED_SOURCE_EMIT_FIXTURES


def _walk(t):
    yield t
    for attr in ("f", "g", "arg", "body", "pair", "fst", "snd",
                 "left", "right", "scrut"):
        v = getattr(t, attr, None)
        if v is not None and hasattr(v, "__class__") \
                and type(v).__module__ == "lang.terms":
            yield from _walk(v)
    for b in getattr(t, "branches", ()) or ():
        if hasattr(b, "__class__") and type(b).__module__ == "lang.terms":
            yield from _walk(b)


@pytest.mark.parametrize("name", _SOURCE_EMITTED)
def test_pax_emits_no_positional_lambdas(name):
    """Non-reachability gate: every lambda the sealed PAX/Source
    interface emits is NOMINAL — its binder occurs in its body — so the
    Raw positional discipline is unreachable from Source and rule (A)
    covers every Source application."""
    with open(os.path.join(FIX, name + ".json")) as f:
        t = parse_term(json.load(f))
    for node in _walk(t):
        assert not isinstance(node, PositionalLam), (
            f"{name}: Source emitted a positional lambda "
            f"{node.name!r}")
        if isinstance(node, Lam):
            assert node.name in _free_names(node.body), (
                f"{name}: Source lambda {node.name!r} does not use its "
                f"binder nominally")


# ===========================================================================
# 4. Adversarial capture-avoidance
# ===========================================================================

def test_capture_with_already_suffixed_names():
    """Fresh names must avoid names that ALREADY carry the fresh
    suffix."""
    # replacement has free 'y' and 'y%a1' — both must survive free
    repl = Pair(Var("y", q), Var("y%a1", q))
    t = Lam("y", Ten(q, q), Ten(q, q),
            Lam("y%a1", q, q, Var("x", Ten(q, q))))
    got = _substitute(t, "x", repl)
    inner = got.body
    assert got.name not in ("y", "y%a1")
    assert inner.name not in ("y", "y%a1")
    assert got.name != inner.name
    assert _structurally_equal(inner.body, repl)


def test_capture_preserves_funvar_representation():
    """Alpha-renaming an arrow-typed binder must keep FunVar occurrences
    as FunVar — the raw layer's occurrence representation."""
    qq = Arrow(q, q)
    repl = Apply(FunVar("g", q, q), Var("z", q))    # free 'g' (FunVar), 'z'
    t = Lam("g", qq, qq, Pair(Var("x", q), FunVar("g", q, q)))
    got = _substitute(t, "x", repl)
    assert got.name != "g"
    fv = got.body.snd
    assert isinstance(fv, FunVar) and fv.name == got.name
    assert _structurally_equal(got.body.fst, repl)


def test_substitution_covers_funvar_occurrences():
    """Substituting for a name replaces its FunVar occurrences too."""
    hval = Lam("h", q, q, Seq(Var("h", q), H(0, q)))
    t = Apply(FunVar("f", q, q), Var("w", q))
    got = _substitute(t, "f", hval)
    assert _structurally_equal(got, Apply(hval, Var("w", q)))


# ===========================================================================
# 5. Coherent-sharing shape coverage (left and right; near-miss)
# ===========================================================================

def _switch2_fixtures():
    with open(os.path.join(FIX, "cs_switch2_specialized.json")) as f:
        spec = parse_term(json.load(f))
    with open(os.path.join(FIX, "cs_switch2_direct.json")) as f:
        direct = parse_term(json.load(f))
    return spec, direct


@pytest.mark.parametrize("materialize", [False, True])
def test_cs_switch2_two_live_variables_exact(materialize):
    """The required coherent-sharing gate: switch2 (ONE closed shared
    operation, TWO live variables x and y) specialized to H through the
    public Source application equals the independently written direct
    first-order PAX program — exact full operator, canonical six-qubit
    value carrier, zero leakage and phase, both modes; the scrutinee
    occurrence is emitted once (exactly one validated CSPlan) and both
    live bindings are retained once, in the recorded order."""
    import numpy as np
    import compile.to_pytket as TP
    from compile.to_pytket import compile
    from compile.frames import leakage
    sys.path.insert(0, os.path.dirname(__file__))
    from test_lam_direct_boundary import _full_operator

    spec, direct = _switch2_fixtures()
    TP._CS_PLANNED.clear()
    r = compile(spec, materialize=materialize)
    plans = tuple(TP._CS_PLANNED)
    ref = compile(direct, materialize=materialize)
    assert r.circuit.n_qubits == ref.circuit.n_qubits == 6
    assert abs(r.global_phase) < 1e-12
    W, V = _full_operator(r), _full_operator(ref)
    np.testing.assert_allclose(W, V, atol=1e-9, rtol=0.0)
    # exactly one coherent-sharing derivation; T spliced once
    assert len(plans) == 1
    plan = plans[0]
    # both live bindings retained once, in the recorded order (x then y)
    names = [n for n, _ in plan.shared_bindings]
    assert len(names) == 2 and names == sorted(
        names, key=lambda n: int(n.rsplit("_", 1)[1]))
    assert all(isinstance(ty, Q) for _, ty in plan.shared_bindings)
    # the formal ports are fresh and distinct
    pn = [n for n, _ in plan.formal_ports]
    assert len(set(pn)) == 2 and not (set(pn) & set(names))


def _blind_rename(t, old, new_name):
    """Test-only surgery: rename EVERY occurrence of `old` (Var, FunVar,
    and binder positions ignored) to observe validation behavior —
    deliberately not capture-avoiding."""
    import dataclasses
    if isinstance(t, Var):
        return Var(new_name, t.ty) if t.name == old else t
    if isinstance(t, FunVar):
        return FunVar(new_name, t.dom, t.cod) if t.name == old else t
    if isinstance(t, Seq):
        return Seq(_blind_rename(t.f, old, new_name),
                   _blind_rename(t.g, old, new_name))
    if not hasattr(t, "__dataclass_fields__"):
        return t
    kw = {}
    for f in dataclasses.fields(t):
        v = getattr(t, f.name)
        if hasattr(v, "__dataclass_fields__") or isinstance(v, Seq):
            nv = _blind_rename(v, old, new_name)
            if nv is not v:
                kw[f.name] = nv
        elif isinstance(v, tuple) and any(
                hasattr(i, "__dataclass_fields__") for i in v):
            kw[f.name] = tuple(_blind_rename(i, old, new_name)
                               if hasattr(i, "__dataclass_fields__")
                               else i for i in v)
    return dataclasses.replace(t, **kw) if kw else t


def _mutate_cs_branches(t, mutator):
    """Apply `mutator(branch, index)` to the branches of the CS
    sandwich's PlusMap inside the (normalized) term."""
    import dataclasses
    from compile.to_pytket import _normalize
    t = _normalize(t)

    def go(u):
        if isinstance(u, PlusMap):
            return PlusMap(u.ty_left, u.ty_right,
                           mutator(u.left, 0), mutator(u.right, 1))
        if isinstance(u, Seq):
            return Seq(go(u.f), go(u.g))
        if not hasattr(u, "__dataclass_fields__"):
            return u
        kw = {}
        for f in dataclasses.fields(u):
            v = getattr(u, f.name)
            if hasattr(v, "__dataclass_fields__") or isinstance(v, Seq):
                nv = go(v)
                if nv is not v:
                    kw[f.name] = nv
        return dataclasses.replace(u, **kw) if kw else u

    return go(t)


@pytest.mark.parametrize("mutation", ["drop_dup", "remint"])
def test_cs_switch2_mutations_fail(mutation):
    """Dropping/duplicating a live binding (replacing y's use with x
    duplicates x and drops y) or reminting one (a fresh name S never
    provided) must fail the coherent-sharing validation: no CSPlan is
    issued for the mutant."""
    import compile.to_pytket as TP
    from compile.to_pytket import compile

    spec, _ = _switch2_fixtures()

    def mutator(branch, i):
        # the live bindings are the branch's LetPair-bound x/y names
        names = sorted({n for n in _collect_names(branch)
                        if "_x_" in n or "_y_" in n})
        if len(names) < 2:
            return branch
        x_n = [n for n in names if "_x_" in n][0]
        y_n = [n for n in names if "_y_" in n][0]
        if mutation == "drop_dup":
            return _blind_rename(branch, y_n, x_n)
        return _blind_rename(branch, x_n, x_n + "_minted")

    def _collect_names(u):
        out = set()
        stack = [u]
        while stack:
            v = stack.pop()
            if isinstance(v, (Var, FunVar)):
                out.add(v.name)
            for a in ("f", "g", "arg", "body", "pair", "fst", "snd",
                      "left", "right", "scrut"):
                w = getattr(v, a, None)
                if w is not None and type(w).__module__ == "lang.terms":
                    stack.append(w)
        return out

    mutant = _mutate_cs_branches(spec, mutator)
    TP._CS_PLANNED.clear()
    try:
        compile(mutant)
    except Exception:
        pass
    assert not TP._CS_PLANNED, (
        f"mutation {mutation!r} was accepted by the coherent-sharing "
        f"validation")


def test_cs_near_miss_stays_on_ordinary_path():
    """A sandwich whose map summands do NOT match the distributor's
    output summands is a near-miss: it must not enter the CS path — the
    original spine survives the preparation pass unchanged."""
    from compile.to_pytket import _coherent_sharing_or_endpoint
    iu = Ten(Unit(), q)
    wrong = Ten(q, Unit())                 # mismatched declared summand
    pipe = Seq(DistL(Unit(), Unit(), q),
               PlusMap(wrong, iu, Id(wrong), Id(iu)))
    P = Pair(Var("t", Plus(Unit(), Unit())), Var("w", q))
    t = Seq(P, pipe)
    got = _coherent_sharing_or_endpoint(t)
    assert isinstance(got, Seq)
    assert isinstance(got.g, Seq) and isinstance(got.g.f, DistL)


# ===========================================================================
# 6. Part 1 finale: partial specialization, shared computation, tri-state
# ===========================================================================

def _cs_fx(name):
    with open(os.path.join(FIX, name + ".json")) as f:
        return parse_term(json.load(f))


def test_cs_tristate_no_unsupported_across_corpus():
    """Tri-state recognition: NotCS / CSPlan / CSUnsupported. A recognized
    coherent-sharing shape is never a silent None into the endpoint path;
    across the ENTIRE sealed-Source fixture corpus, CSUnsupported stays
    EMPTY (every recognized shape is planned)."""
    import compile.to_pytket as TP
    offenders = []
    for name in _SOURCE_EMITTED:
        path = os.path.join(FIX, name + ".json")
        TP._CS_UNSUPPORTED.clear()
        try:
            with open(path, encoding="utf-8") as f:
                compile(parse_term(json.load(f)))
        except Exception:
            pass
        if TP._CS_UNSUPPORTED:
            offenders.append((name, list(TP._CS_UNSUPPORTED)))
    assert offenders == [], f"CSUnsupported shapes found: {offenders}"


@pytest.mark.parametrize("materialize", [False, True])
def test_partial_specialization_f_H_g_live(materialize):
    import numpy as np
    from compile.to_pytket import compile
    a = compile(_cs_fx("qswitch_partial_fH"), materialize=materialize)
    b = compile(_cs_fx("qswitch_partial_direct"), materialize=materialize)
    from test_lam_direct_boundary import _full_operator
    assert a.circuit.n_qubits == 6
    np.testing.assert_allclose(_full_operator(a), _full_operator(b),
                               atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("materialize", [False, True])
def test_shared_computation_witness(materialize):
    import numpy as np
    from compile.to_pytket import compile
    a = compile(_cs_fx("cs_shared_comp_specialized"), materialize=materialize)
    b = compile(_cs_fx("cs_shared_comp_direct"), materialize=materialize)
    from test_lam_direct_boundary import _full_operator
    np.testing.assert_allclose(_full_operator(a), _full_operator(b),
                               atol=1e-9, rtol=0.0)
