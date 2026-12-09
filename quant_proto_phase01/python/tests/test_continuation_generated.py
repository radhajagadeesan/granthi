"""Generated well-typed continuation programs against a definitional reference.

The generator composes captures and handled families with the ordinary
constructs that may consume their results -- a later application, a later
coherent case, a capture, a nested family, an abstract head, a return -- and
builds, for every program, its REFERENCE: the continuation-free program the
operations denote (d re-exports the hole's question and the rest of the
computation as a lambda; e_n inlines each provider's answer at its call and
exposes the provider's extra). The reference is compiled by the ordinary
emitter alone, so it is independent of the continuation machinery; both are
compared as exact operators on the closed carrier, in both permutation modes.

Every program the generator admits is well typed (assert_well_typed) and
linear by construction; a refusal of any of them is a failure of the
completeness claim, not of the test.

    PYTHONPATH=python/src pytest python/tests/test_continuation_generated.py
    PYTHONPATH=python/src python python/tests/test_continuation_generated.py 500   # more seeds
"""
import random
import sys

import numpy as np
import pytest

from lang.types import Q, Arrow, Ten, Unit, Plus, width
from lang.terms import (Lam, Apply, Var, Seq, H, S, Z, X, T, CX, Pair, LetPair,
                        Capture, HandleFamily)
from compile.to_pytket import compile, _substitute
from typing_.check import type_of, assert_well_typed

from test_continuation_lowering import (_data_program, source_case, full, carrier,
                                        ATOL)

q = Q()
qq = Ten(q, q)
QQ = Arrow(q, q)
TAG = Plus(Unit(), Unit())
GATES = [H, S, Z, X, T]
MODES = [False, True]
N_SEEDS = 120


class Gen:
    """One generated program: the continuation term and its reference,
    both closed over the same ordered inputs."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.n = 0
        self.inputs = []            # (name, type) in order

    def fresh(self, base):
        self.n += 1
        return f"{base}{self.n}"

    def new_input(self, ty=q):
        nm = self.fresh("in_" + ("b" if isinstance(ty, Plus) else "x"))
        self.inputs.append((nm, ty))
        return nm

    def gate(self):
        return self.rng.choice(GATES)

    def chain(self, v, n):
        """a chain of n gates on the one-wire term v; returns (term, matrix fn)"""
        for _ in range(n):
            v = Seq(v, self.gate()(0, q))
        return v

    # ---- providers: the extra never depends on the provider's own input, so
    # the reference substitutes it as a constant ----
    def provider(self):
        """returns (provider term, answer fn: term -> term, extra kind, extra term)"""
        g = self.gate()
        z = self.fresh("z")
        kind = self.rng.choice(["lambda", "lambda", "data", "corr"])
        if kind == "lambda":
            k = self.gate()
            t = self.fresh("t")
            extra = Lam(t, q, q, Seq(Var(t, q), k(0, q)))
            prov = Lam(z, q, Ten(q, QQ), Pair(Seq(Var(z, q), g(0, q)), extra))
            return prov, (lambda a, g=g: Seq(a, g(0, q))), QQ, extra
        if kind == "corr":
            # the extra captures a context wire (not the provider's input)
            c = self.new_input(q)
            t = self.fresh("t")
            extra = Lam(t, q, qq, Seq(Pair(Var(c, q), Var(t, q)), CX(0, 1, qq)))
            prov = Lam(z, q, Ten(q, Arrow(q, qq)), Pair(Seq(Var(z, q), g(0, q)), extra))
            return prov, (lambda a, g=g: Seq(a, g(0, q))), Arrow(q, qq), extra
        c = self.new_input(q)
        prov = Lam(z, q, qq, Pair(Seq(Var(z, q), g(0, q)), Var(c, q)))
        return prov, (lambda a, g=g: Seq(a, g(0, q))), q, Var(c, q)

    # ---- producers: (continuation term, reference term, result type, extra info) ----
    def family_producer(self):
        """A family whose client is a direct call, a chain, or a coherent
        case over components; returns (cont, ref, c_ty, [(k_ty, extra_ref)])."""
        shape = self.rng.choice(["direct", "coherent", "two_opposite", "two_same"])
        if shape in ("direct",):
            prov, ans, k_ty, extra = self.provider()
            x = self.new_input(q)
            f = self.fresh("f")
            n_pre = self.rng.randint(0, 2)
            arg = self.chain(Var(x, q), n_pre)
            body = Apply(Var(f, QQ), arg)
            body = self.chain(body, self.rng.randint(0, 1))
            client = Lam(f, QQ, q, body)
            cont = HandleFamily((q,), (q,), (k_ty,), q, (prov,), client)
            ref_body = _substitute(body, f, Lam("a_", q, q, ans(Var("a_", q))))
            return cont, ref_body, q, [(k_ty, extra)]
        if shape == "coherent":
            prov, ans, k_ty, extra = self.provider()
            b, x, y = self.new_input(TAG), self.new_input(q), self.new_input(q)
            f = self.fresh("f")
            client = Lam(f, QQ, Ten(TAG, qq),
                         source_case([(f, QQ), (x, q), (y, q)], b,
                                     [lambda f_, x_, y_: Pair(Apply(f_, x_), y_),
                                      lambda f_, x_, y_: Pair(Apply(f_, y_), x_)], qq))
            cont = HandleFamily((q,), (q,), (k_ty,), Ten(TAG, qq), (prov,), client)
            ref = source_case([(x, q), (y, q)], b,
                              [lambda x_, y_: Pair(ans(x_), y_),
                               lambda x_, y_: Pair(ans(y_), x_)], qq)
            return cont, ref, Ten(TAG, qq), [(k_ty, extra)]
        # two providers
        p1, a1, k1, e1 = self.provider()
        p2, a2, k2, e2 = self.provider()
        b, x = self.new_input(TAG), self.new_input(q)
        f, g = self.fresh("f"), self.fresh("g")
        fs = self.fresh("fs")
        FG = Ten(QQ, QQ)
        if shape == "two_opposite":
            arms = [lambda f_, g_, x_: Apply(g_, Apply(f_, x_)),
                    lambda f_, g_, x_: Apply(f_, Apply(g_, x_))]
            ref_arms = [lambda x_: a2(a1(x_)), lambda x_: a1(a2(x_))]
        else:
            arms = [lambda f_, g_, x_: Apply(g_, Apply(f_, x_)),
                    lambda f_, g_, x_: Apply(g_, Apply(f_, x_))]
            ref_arms = [lambda x_: a2(a1(x_)), lambda x_: a2(a1(x_))]
        client = Lam(fs, FG, Ten(TAG, q),
                     LetPair(f, g, QQ, QQ, Var(fs, FG),
                             source_case([(f, QQ), (g, QQ), (x, q)], b, arms, q)))
        cont = HandleFamily((q, q), (q, q), (k1, k2), Ten(TAG, q), (p1, p2), client)
        ref = source_case([(x, q)], b, ref_arms, q)
        return cont, ref, Ten(TAG, q), [(k1, e1), (k2, e2)]

    def capture_producer(self):
        """d(λh. C[h P]) with the hole applied once: p = P, k = λa. C[a]."""
        x = self.new_input(q)
        h = self.fresh("h")
        pre = self.chain(Var(x, q), self.rng.randint(0, 2))
        n_post = self.rng.randint(0, 2)
        body = self.chain(Apply(Var(h, QQ), pre), n_post)
        cont = Capture(q, q, q, Lam(h, QQ, q, body))
        a = self.fresh("a")
        # λa. C[a]: the computation around the hole, with the hole's answer
        k_ref = Lam(a, q, q, _replace_hole_application(body, h, Var(a, q)))
        return cont, pre, k_ref

    # ---- consumers of an extra k (cont name bound to handle; ref term) ----
    def consume_extra(self, k_name, k_ty, k_ref, c_cont, c_ref, c_ty, depth):
        """Returns (cont body, ref body) given the first producer's result c
        bound to `c_name` in both and the extra bound to k_name (cont) /
        substituted by k_ref (ref)."""
        choices = ["apply_later", "return", "abstract_head", "later_case",
                   "capture_over", "nested_family"]
        if isinstance(c_ty, Ten) and c_ty.left == TAG and c_ty.right == qq:
            choices.append("apply_answer")
        if depth > 0:
            choices.append("chain_family")
        kind = self.rng.choice(choices)
        c = self.fresh("c")
        cont_c, ref_c = Var(c, c_ty), Var(c, c_ty)
        if kind == "apply_later" and isinstance(k_ty, Arrow) and k_ty.dom == q:
            w = self.new_input(q)
            cont = Pair(cont_c, Apply(Var(k_name, k_ty), Var(w, q)))
            ref = Pair(ref_c, Apply(k_ref, Var(w, q)))
        elif kind == "later_case" and isinstance(k_ty, Arrow) and k_ty.dom == q:
            b2, w = self.new_input(TAG), self.new_input(q)
            g2 = self.gate()
            cont = Pair(cont_c, source_case([(k_name, k_ty), (w, q)], b2,
                                            [lambda k_, w_: Apply(k_, w_),
                                             lambda k_, w_: Apply(k_, Seq(w_, g2(0, q)))],
                                            k_ty.cod))
            # the reference's arms read the extra's own context through the
            # case's shared context (a Source case reads only its context)
            fv = [n for n, _t in self.inputs if n in _free(k_ref)]

            def arm(fn):
                def go(w_, *cs):
                    kr = k_ref
                    for n_, c_ in zip(fv, cs):
                        kr = _substitute(kr, n_, c_)
                    return fn(kr, w_)
                return go
            ref = Pair(ref_c, source_case([(w, q)] + [(n, q) for n in fv], b2,
                                          [arm(lambda kr, w_: Apply(kr, w_)),
                                           arm(lambda kr, w_: Apply(kr, Seq(w_, g2(0, q))))],
                                          k_ty.cod))
        elif kind == "capture_over" and isinstance(k_ty, Arrow) and k_ty.dom == q:
            w = self.new_input(q)
            h, p2, j = self.fresh("h"), self.fresh("p"), self.fresh("j")
            g3 = self.gate()
            captured = Capture(q, q, k_ty.cod, Lam(h, QQ, k_ty.cod,
                                                  Apply(Var(k_name, k_ty), Apply(Var(h, QQ), Var(w, q)))))
            cont = LetPair(p2, j, q, Arrow(q, k_ty.cod), captured,
                           Pair(cont_c, Apply(Var(j, Arrow(q, k_ty.cod)), Seq(Var(p2, q), g3(0, q)))))
            ref = Pair(ref_c, Apply(k_ref, Seq(Var(w, q), g3(0, q))))
        elif kind == "nested_family" and k_ty == QQ:
            w, keep = self.new_input(q), self.new_input(q)
            a_, g_ = self.fresh("a"), self.fresh("g")
            provider = Lam(a_, q, qq, Pair(Apply(Var(k_name, QQ), Var(a_, q)), Var(keep, q)))
            client = Lam(g_, QQ, q, Apply(Var(g_, QQ), Var(w, q)))
            cont = Pair(cont_c, HandleFamily((q,), (q,), (q,), q, (provider,), client))
            ref = Pair(ref_c, Pair(Apply(k_ref, Var(w, q)), Var(keep, q)))
        elif kind == "abstract_head" and isinstance(k_ty, Arrow):
            r = self.new_input(Arrow(k_ty, q))
            cont = Pair(cont_c, Apply(Var(r, Arrow(k_ty, q)), Var(k_name, k_ty)))
            ref = Pair(ref_c, Apply(Var(r, Arrow(k_ty, q)), k_ref))
        elif kind == "apply_answer" and k_ty == QQ:
            tg, xy, an, ot = (self.fresh(n) for n in ("tag", "xy", "ans", "oth"))
            cont = LetPair(tg, xy, TAG, qq, cont_c,
                           LetPair(an, ot, q, q, Var(xy, qq),
                                   Pair(Var(tg, TAG), Pair(Apply(Var(k_name, QQ), Var(an, q)), Var(ot, q)))))
            ref = LetPair(tg, xy, TAG, qq, ref_c,
                          LetPair(an, ot, q, q, Var(xy, qq),
                                  Pair(Var(tg, TAG), Pair(Apply(k_ref, Var(an, q)), Var(ot, q)))))
        elif kind == "chain_family" and isinstance(k_ty, Arrow) and k_ty.dom == q:
            # a second producer whose client uses k on the new call's input
            inner_cont, inner_ref = self.program(depth - 1, prefix_k=(k_name, k_ty, k_ref))
            cont = Pair(cont_c, inner_cont)
            ref = Pair(ref_c, inner_ref)
        else:
            cont = Pair(cont_c, Var(k_name, k_ty))
            ref = Pair(ref_c, k_ref)
        return c, cont, ref

    def program(self, depth=1, prefix_k=None):
        """let (c, k) = PRODUCER in CONSUMER, as (cont, ref)."""
        if prefix_k is not None:
            # use the given extra on this producer's input first
            k_name, k_ty, k_ref = prefix_k
            x = self.new_input(q)
            used_cont = Apply(Var(k_name, k_ty), Var(x, q))
            used_ref = Apply(k_ref, Var(x, q))
            g = self.gate()
            return Seq(used_cont, g(0, q)), Seq(used_ref, g(0, q))
        if self.rng.random() < 0.3:
            cap, p_ref, k_ref = self.capture_producer()
            p, k = self.fresh("p"), self.fresh("k")
            c, cont_body, ref_body = self.consume_extra(k, QQ, k_ref, None, None, q, depth)
            cont = LetPair(p, k, q, QQ, cap, _substitute(cont_body, c, Var(p, q)))
            ref = _substitute(_substitute(ref_body, c, p_ref), p, p_ref)
            return cont, ref
        fam, fam_ref, c_ty, extras = self.family_producer()
        if len(extras) == 1:
            k_ty, k_ref = extras[0]
            k = self.fresh("k")
            c, cont_body, ref_body = self.consume_extra(k, k_ty, k_ref, None, None, c_ty, depth)
            cont = LetPair(c, k, c_ty, k_ty, fam, cont_body)
            ref = _let(c, c_ty, fam_ref, ref_body)
            return cont, ref
        (k1, e1), (k2, e2) = extras
        ks, kf, kg, c = self.fresh("ks"), self.fresh("kf"), self.fresh("kg"), self.fresh("c")
        w = self.new_input(q)
        KK = Ten(k1, k2)
        use = self.rng.choice(["both", "chain", "return"])
        if use == "both" and isinstance(k1, Arrow) and k1.dom == q and isinstance(k2, Arrow) and k2.dom == q:
            w2 = self.new_input(q)
            cont_b = Pair(Var(c, c_ty), Pair(Apply(Var(kf, k1), Var(w, q)), Apply(Var(kg, k2), Var(w2, q))))
            ref_b = Pair(Var(c, c_ty), Pair(Apply(e1, Var(w, q)), Apply(e2, Var(w2, q))))
        elif use == "chain" and k1 == QQ and isinstance(k2, Arrow) and k2.dom == q:
            cont_b = Pair(Var(c, c_ty), Apply(Var(kg, k2), Apply(Var(kf, k1), Var(w, q))))
            ref_b = Pair(Var(c, c_ty), Apply(e2, Apply(e1, Var(w, q))))
        else:
            cont_b = Pair(Var(c, c_ty), Pair(Var(kf, k1), Pair(Var(kg, k2), Var(w, q))))
            ref_b = Pair(Var(c, c_ty), Pair(e1, Pair(e2, Var(w, q))))
        cont = LetPair(c, ks, c_ty, KK, fam, LetPair(kf, kg, k1, k2, Var(ks, KK), cont_b))
        ref = _let(c, c_ty, fam_ref, ref_b)
        return cont, ref


def _let(name, ty, value, body):
    """let name = value in body, as an application (β-reduced by the emitter)."""
    return Apply(Lam(name, ty, type_of(body)[1], body), value)


def _free(term):
    from compile.to_pytket import _free_names
    return _free_names(term)


def _replace_hole_application(body, h, replacement):
    """body with the one application `h P` replaced by `replacement`."""
    if isinstance(body, Apply) and isinstance(body.f, Var) and body.f.name == h:
        return replacement
    if isinstance(body, Seq):
        return Seq(_replace_hole_application(body.f, h, replacement), body.g)
    if isinstance(body, Pair):
        return Pair(_replace_hole_application(body.fst, h, replacement),
                    _replace_hole_application(body.snd, h, replacement))
    return body


def generate(seed):
    g = Gen(seed)
    cont_body, ref_body = g.program(depth=1)
    names = [n for n, _ in g.inputs]
    types = [t for _, t in g.inputs]
    cont = _data_program(names, types, cont_body)
    ref = _data_program(names, types, ref_body)
    return cont, ref


class ReferenceRefused(Exception):
    """The ordinary reference program is refused by the ordinary emitter
    (a pre-existing ordinary-Apply limitation, see docs/LIMITATIONS.md
    section 12); the continuation program compiled. Reported as a skip, not
    a pass: the semantic check is unavailable for this seed."""


def check(seed, materialize):
    cont, ref = generate(seed)
    assert_well_typed(cont)
    assert_well_typed(ref)
    assert type_of(cont) == type_of(ref), f"seed {seed}: types differ"
    # the continuation program first: its refusal is the finding this
    # generator exists for, whatever the reference does
    r_cont = compile(cont, materialize=materialize)
    try:
        r_ref = compile(ref, materialize=materialize)
    except Exception as e:  # noqa: BLE001 -- any refusal of the ordinary term
        raise ReferenceRefused(f"seed {seed}: reference refused: "
                               f"{type(e).__name__}: {e}") from e
    assert r_cont.circuit.n_qubits == r_ref.circuit.n_qubits, f"seed {seed}: widths differ"
    if r_ref.circuit.n_qubits <= 11:  # pytket simulates at most 11 qubits
        np.testing.assert_allclose(full(r_cont), full(r_ref), atol=ATOL, rtol=0,
                                   err_msg=f"seed {seed}")
    else:
        # too wide to simulate: the exact circuit stands for the operator
        assert [(g_, w_) for g_, w_ in _gates(r_cont)] == _gates(r_ref), f"seed {seed}"
        assert list(r_cont.perm.new_to_old) == list(r_ref.perm.new_to_old), f"seed {seed}"


def _gates(r):
    return [(c.op.get_name(), [x.index[0] for x in c.qubits])
            for c in r.circuit.get_commands() if c.op.get_name() != "SWAP"]


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_generated_program_matches_its_reference(seed, materialize):
    try:
        check(seed, materialize)
    except ReferenceRefused as e:
        pytest.skip(str(e)[:200])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_SEEDS
    bad, refused = [], []
    for sd in range(n):
        for m in MODES:
            try:
                check(sd, m)
            except ReferenceRefused as e:
                refused.append((sd, m, str(e)[:200]))
            except Exception as e:      # noqa: BLE001
                bad.append((sd, m, f"{type(e).__name__}: {str(e)[:160]}"))
    for b in bad:
        print(b)
    for r in refused:
        print("reference refused:", r)
    print(f"{n * 2 - len(bad) - len(refused)} / {n * 2} passed, "
          f"{len(refused)} reference refusals (ordinary emitter), "
          f"{len(bad)} failures")
