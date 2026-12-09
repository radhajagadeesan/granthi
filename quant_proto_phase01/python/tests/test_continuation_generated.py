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
import math
import random
import sys

import numpy as np
import pytest

from lang.types import Q, Arrow, Ten, Unit, Plus, width
from lang.terms import (Lam, Apply, Var, Seq, H, S, Z, X, T, CX, Pair, LetPair,
                        Capture, HandleFamily, GlobalPhase, TwistPlus)
from compile.to_pytket import compile, _substitute
from typing_.check import type_of, assert_well_typed

from test_continuation_lowering import (_data_program, source_case, full, carrier,
                                        ATOL, D3)

q = Q()
qq = Ten(q, q)
QQ = Arrow(q, q)
TAG = Plus(Unit(), Unit())
GATES = [H, S, Z, X, T, lambda _i, ty: GlobalPhase(np.pi / 4, ty)]
MODES = [False, True]
N_SEEDS = 120


class Gen:
    """One generated program: the continuation term and its reference,
    both closed over the same ordered inputs."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.n = 0
        self.inputs = []            # (name, type) in order
        # an enclosing family's interface the program being generated must
        # call exactly once: (name, answer fn) -- used by one provider body,
        # one provider's returned lambda, or one capture inside a client
        self.pending_f = None
        self._wrap = []             # reference wrappers (abstract providers' lets)
        self._callable = None
        self._coherent_hole = None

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
    def provider_with_answer(self):
        """a provider whose answer is data (a callable answer needs the
        direct client shape)"""
        while True:
            r = self.provider()
            if r[1] is not None:
                return r

    def take_f(self):
        """claim the enclosing interface for one use site, if one is pending"""
        f = self.pending_f
        self.pending_f = None
        return f

    def provider(self, payload=None):
        """returns (provider term, answer fn: term -> term, extra kind, extra term).
        A provider may call the enclosing family's interface in its body (the
        call is discharged where the provider runs) or return a lambda that
        owes that call (discharged where the extra is applied)."""
        g = self.gate()
        z = self.fresh("z")
        if payload is not None:
            # a padded datatype payload: identity answer, a data extra
            c = self.new_input(q)
            prov = Lam(z, payload, Ten(payload, q), Pair(Var(z, payload), Var(c, q)))
            return prov, (lambda a: a), q, Var(c, q)
        kind = self.rng.choice(["lambda", "lambda", "data", "corr", "tagflip", "callable", "shell"])
        if kind == "shell":
            # the result pair under a let-shell: let (a, b) = (z;g, extra) in (a, b)
            k = self.gate()
            t, a_, b_ = self.fresh("t"), self.fresh("sa"), self.fresh("sb")
            extra = Lam(t, q, q, Seq(Var(t, q), k(0, q)))
            prov = Lam(z, q, Ten(q, QQ),
                       LetPair(a_, b_, q, QQ, Pair(Seq(Var(z, q), g(0, q)), extra),
                               Pair(Var(a_, q), Var(b_, QQ))))
            return prov, (lambda a, g=g: Seq(a, g(0, q))), QQ, extra
        if kind == "tagflip":
            # the extra flips a tag: K = TAG -o TAG, applied to a returned tag
            t = self.fresh("t")
            extra = Lam(t, TAG, TAG, Seq(Var(t, TAG), TwistPlus(Unit(), Unit())))
            prov = Lam(z, q, Ten(q, Arrow(TAG, TAG)), Pair(Seq(Var(z, q), g(0, q)), extra))
            return prov, (lambda a, g=g: Seq(a, g(0, q))), Arrow(TAG, TAG), extra
        if kind == "callable":
            # the ANSWER is callable and the extra is the provider's input:
            # u z = (λl. g l, z); the client applies the answer to a value
            l = self.fresh("l")
            ans_lam = Lam(l, q, q, Seq(Var(l, q), g(0, q)))
            prov = Lam(z, q, Ten(QQ, q), Pair(ans_lam, Var(z, q)))
            self._callable = ans_lam
            return prov, None, q, None       # answer fn / extra resolved by the client
        if self.pending_f is not None and self.rng.random() < 0.7:
            f_name, f_ans = self.take_f()
            if self.rng.random() < 0.5:
                # the body calls f: (f (z;g), extra)
                c = self.new_input(q)
                prov = Lam(z, q, qq, Pair(Apply(Var(f_name, QQ), Seq(Var(z, q), g(0, q))), Var(c, q)))
                return prov, (lambda a, g=g, fa=f_ans: fa(Seq(a, g(0, q)))), q, Var(c, q)
            # the returned lambda owes the call: (z;g, λt. f t)
            t = self.fresh("t")
            extra = Lam(t, q, q, Apply(Var(f_name, QQ), Var(t, q)))
            extra_ref = Lam(t, q, q, f_ans(Var(t, q)))
            prov = Lam(z, q, Ten(q, QQ), Pair(Seq(Var(z, q), g(0, q)), extra))
            return prov, (lambda a, g=g: Seq(a, g(0, q))), QQ, extra_ref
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
        shape = self.rng.choice(["direct", "coherent", "two_opposite", "two_same",
                                 "capture_coherent", "coherent_d3", "capture_coherent_d3",
                                 "coherent_abstract"])
        if shape == "coherent_abstract" and self.pending_f is None:
            # an abstract provider u : q -o (q (x) q) called in both arms on
            # different inputs; the reference lets u's answer and extra per arm
            # and returns the extra beside the answer, reassociated after
            u = self.new_input(Arrow(q, qq))
            b, x, y = self.new_input(TAG), self.new_input(q), self.new_input(q)
            f = self.fresh("f")
            client = Lam(f, QQ, Ten(TAG, qq),
                         source_case([(f, QQ), (x, q), (y, q)], b,
                                     [lambda f_, x_, y_: Pair(Apply(f_, x_), y_),
                                      lambda f_, x_, y_: Pair(Apply(f_, y_), x_)], qq))
            cont = HandleFamily((q,), (q,), (q,), Ten(TAG, qq), (Var(u, Arrow(q, qq)),), client)
            ub, uk = self.fresh("ub"), self.fresh("uk")

            def arm(first):
                def go(u_, x_, y_):
                    a_, o_ = (x_, y_) if first else (y_, x_)
                    return LetPair(ub, uk, q, q, Apply(u_, a_),
                                   Pair(Pair(Var(ub, q), o_), Var(uk, q)))
                return go
            case_ref = source_case([(u, Arrow(q, qq)), (x, q), (y, q)], b,
                                   [arm(True), arm(False)], Ten(qq, q))
            tg, rs, xy, kk = (self.fresh(n) for n in ("tg", "rs", "xy", "kk"))
            self._wrap.append(lambda inner, tg=tg, rs=rs, xy=xy, kk=kk, case_ref=case_ref:
                              LetPair(tg, rs, TAG, Ten(qq, q), case_ref,
                                      LetPair(xy, kk, qq, q, Var(rs, Ten(qq, q)), inner)))
            return cont, Pair(Var(tg, TAG), Var(xy, qq)), Ten(TAG, qq), [(q, Var(kk, q))]
        if shape == "coherent_abstract":
            shape = "coherent"
        if shape in ("capture_coherent", "capture_coherent_d3"):
            # the client captures a call of its own interface and applies the
            # continuation on different inputs in a coherent case:
            # λf. let (p,k) = d(λh. f (h x)) in case b {(k p, y) | (k y, p)}
            pl = D3 if shape.endswith("d3") else q
            prov, ans, k_ty, extra = (self.provider(payload=D3) if pl is D3
                                      else self.provider_with_answer())
            if pl is D3 and self.pending_f is not None:
                # a D3 provider cannot host the enclosing call; keep it pending
                pass
            b, x, y = self.new_input(TAG), self.new_input(pl), self.new_input(pl)
            f, h, p_, k_ = (self.fresh(n) for n in ("f", "h", "p", "k"))
            PL = Arrow(pl, pl)
            captured = Capture(pl, pl, pl, Lam(h, PL, pl,
                                               Apply(Var(f, PL), Apply(Var(h, PL), Var(x, pl)))))
            arms = source_case([(p_, pl), (k_, PL), (y, pl)], b,
                               [lambda p, k, y_: Pair(Apply(k, p), y_),
                                lambda p, k, y_: Pair(Apply(k, y_), p)], Ten(pl, pl))
            client = Lam(f, PL, Ten(TAG, Ten(pl, pl)), LetPair(p_, k_, pl, PL, captured, arms))
            cont = HandleFamily((pl,), (pl,), (k_ty,), Ten(TAG, Ten(pl, pl)), (prov,), client)
            ref = source_case([(x, pl), (y, pl)], b,
                              [lambda x_, y_: Pair(ans(x_), y_),
                               lambda x_, y_: Pair(ans(y_), x_)], Ten(pl, pl))
            return cont, ref, Ten(TAG, Ten(pl, pl)), [(k_ty, extra)]
        if shape == "coherent_d3":
            prov, ans, k_ty, extra = self.provider(payload=D3)
            b, x, y = self.new_input(TAG), self.new_input(D3), self.new_input(D3)
            f = self.fresh("f")
            D33 = Arrow(D3, D3)
            client = Lam(f, D33, Ten(TAG, Ten(D3, D3)),
                         source_case([(f, D33), (x, D3), (y, D3)], b,
                                     [lambda f_, x_, y_: Pair(Apply(f_, x_), y_),
                                      lambda f_, x_, y_: Pair(Apply(f_, y_), x_)], Ten(D3, D3)))
            cont = HandleFamily((D3,), (D3,), (k_ty,), Ten(TAG, Ten(D3, D3)), (prov,), client)
            ref = source_case([(x, D3), (y, D3)], b,
                              [lambda x_, y_: Pair(x_, y_), lambda x_, y_: Pair(y_, x_)],
                              Ten(D3, D3))
            return cont, ref, Ten(TAG, Ten(D3, D3)), [(k_ty, extra)]
        if shape in ("direct",) and self.pending_f is None and self.rng.random() < 0.3:
            # an ABSTRACT provider: an input u : q -o (q (x) q); the reference
            # binds its answer and extra by a let over the rest of the program
            u, x = self.new_input(Arrow(q, qq)), self.new_input(q)
            f = self.fresh("f")
            n_pre = self.rng.randint(0, 2)
            arg = self.chain(Var(x, q), n_pre)
            body = self.chain(Apply(Var(f, QQ), arg), self.rng.randint(0, 1))
            client = Lam(f, QQ, q, body)
            cont = HandleFamily((q,), (q,), (q,), q, (Var(u, Arrow(q, qq)),), client)
            b_, k_ = self.fresh("ub"), self.fresh("uk")
            # the call f arg is the let-bound answer itself (arg is used once,
            # by the let's right-hand side)
            ref_body = _replace_hole_application(body, f, Var(b_, q))
            self._wrap.append(lambda inner, u=u, arg=arg, b_=b_, k_=k_:
                              LetPair(b_, k_, q, q, Apply(Var(u, Arrow(q, qq)), arg), inner))
            return cont, ref_body, q, [(q, Var(k_, q))]
        if shape in ("direct",):
            prov, ans, k_ty, extra = self.provider()
            x = self.new_input(q)
            f = self.fresh("f")
            if ans is None:
                # callable answer: (f x) y with the extra = x
                y = self.new_input(q)
                client = Lam(f, Arrow(q, QQ), q, Apply(Apply(Var(f, Arrow(q, QQ)), Var(x, q)), Var(y, q)))
                cont = HandleFamily((q,), (QQ,), (q,), q, (prov,), client)
                ref_body = Apply(self._callable, Var(y, q))
                return cont, ref_body, q, [(q, Var(x, q))]
            n_pre = self.rng.randint(0, 2)
            arg = self.chain(Var(x, q), n_pre)
            body = Apply(Var(f, QQ), arg)
            body = self.chain(body, self.rng.randint(0, 1))
            client = Lam(f, QQ, q, body)
            cont = HandleFamily((q,), (q,), (k_ty,), q, (prov,), client)
            ref_body = _substitute(body, f, Lam("a_", q, q, ans(Var("a_", q))))
            return cont, ref_body, q, [(k_ty, extra)]
        if shape == "coherent":
            prov, ans, k_ty, extra = self.provider_with_answer()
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
        p1, a1, k1, e1 = self.provider_with_answer()
        p2, a2, k2, e2 = self.provider_with_answer()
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
        """d(λh. C[h P]) with the hole applied once: p = P, k = λa. C[a].
        Or a COHERENT hole: d(λh. case b {(h x, y) | (h y, x)}), whose
        question is prepared per sector; k p is then case b {(x, y)|(y, x)}
        with the resumed computation on the selected input."""
        if self.rng.random() < 0.3:
            b, x, y = self.new_input(TAG), self.new_input(q), self.new_input(q)
            h = self.fresh("h")
            body = source_case([(h, QQ), (x, q), (y, q)], b,
                               [lambda h_, x_, y_: Pair(Apply(h_, x_), y_),
                                lambda h_, x_, y_: Pair(Apply(h_, y_), x_)], qq)
            cont = Capture(q, q, Ten(TAG, qq), Lam(h, QQ, Ten(TAG, qq), body))
            self._coherent_hole = (b, x, y)
            return cont, None, None
        self._coherent_hole = None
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
                   "capture_over", "nested_family", "recapture"]
        if isinstance(c_ty, Ten) and c_ty.left == TAG and c_ty.right == qq:
            choices.append("apply_answer")
        if isinstance(c_ty, Ten) and c_ty.left == TAG and k_ty == Arrow(TAG, TAG):
            choices = ["apply_on_tag"] * 3 + choices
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
        elif kind == "recapture" and k_ty == QQ:
            # d(λhh. k (hh w)) re-captures k; the inner continuation is then
            # applied to the re-exported question
            w = self.new_input(q)
            hh, pp, kk = self.fresh("hh"), self.fresh("pp"), self.fresh("kk")
            g3 = self.gate()
            recap = Capture(q, q, q, Lam(hh, QQ, q,
                                         Apply(Var(k_name, QQ), Apply(Var(hh, QQ), Var(w, q)))))
            cont = LetPair(pp, kk, q, QQ, recap,
                           Pair(cont_c, Apply(Var(kk, QQ), Seq(Var(pp, q), g3(0, q)))))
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
        elif kind == "apply_on_tag" and k_ty == Arrow(TAG, TAG) \
                and isinstance(c_ty, Ten) and c_ty.left == TAG:
            bo, vv = self.fresh("bout"), self.fresh("val")
            cont = LetPair(bo, vv, TAG, c_ty.right, cont_c,
                           Pair(Apply(Var(k_name, k_ty), Var(bo, TAG)), Var(vv, c_ty.right)))
            ref = LetPair(bo, vv, TAG, c_ty.right, ref_c,
                          Pair(Apply(k_ref, Var(bo, TAG)), Var(vv, c_ty.right)))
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
            if k_ty.cod != q:
                return used_cont, used_ref
            g = self.gate()
            return Seq(used_cont, g(0, q)), Seq(used_ref, g(0, q))
        if depth > 0 and self.pending_f is None and self.rng.random() < 0.4:
            # let%handle f_out = u_out in BODY, where BODY is a generated
            # program that calls f_out exactly once (in a provider's body, in
            # a provider's returned lambda, ...); the outer extra is consumed
            # after the body as any extra is. The public rule needs a ground
            # client result: a body returning a lambda is regenerated without
            # the wrapper.
            state, n0, inputs0 = self.rng.getstate(), self.n, list(self.inputs)
            p_out, ans_out, k_out, e_out = self.provider_with_answer()
            f_out = self.fresh("fo")
            self.pending_f = (f_out, ans_out)
            inner_cont, inner_ref = self.program(depth - 1)
            if _contains_arrow(type_of(inner_cont)[1]):
                self.rng.setstate(state)
                self.n, self.inputs = n0, inputs0
                self.pending_f = None
                self.rng.random()           # a different draw below
                return self.program(depth, prefix_k)
            if self.pending_f is not None:
                # no site took the call: the client calls it directly on a
                # fresh input and keeps the answer beside its result
                self.pending_f = None
                x = self.new_input(q)
                inner_cont = Pair(inner_cont, Apply(Var(f_out, QQ), Var(x, q)))
                inner_ref = Pair(inner_ref, ans_out(Var(x, q)))
            c_ty = type_of(inner_cont)[1]
            fam = HandleFamily((q,), (q,), (k_out,), c_ty, (p_out,),
                               Lam(f_out, QQ, c_ty, inner_cont))
            k = self.fresh("k")
            c, cont_body, ref_body = self.consume_extra(k, k_out, e_out, None, None, c_ty, depth)
            cont = LetPair(c, k, c_ty, k_out, fam, cont_body)
            ref = _let(c, c_ty, inner_ref, ref_body)
            return cont, ref
        if self.pending_f is None and self.rng.random() < 0.3:
            cap, p_ref, k_ref = self.capture_producer()
            p, k = self.fresh("p"), self.fresh("k")
            if p_ref is None:
                # coherent hole: resume with a gate on the question, or
                # re-capture the continuation first
                b, x, y = self._coherent_hole
                g = self.gate()
                K = Arrow(q, Ten(TAG, qq))
                resumed = Apply(Var(k, K), Seq(Var(p, q), g(0, q)))
                if self.rng.random() < 0.5:
                    hh, pp, kk = self.fresh("hh"), self.fresh("pp"), self.fresh("kk")
                    recap = Capture(q, q, Ten(TAG, qq), Lam(hh, QQ, Ten(TAG, qq),
                                     Apply(Var(k, K), Apply(Var(hh, QQ), Var(p, q)))))
                    resumed = LetPair(pp, kk, q, K, recap,
                                      Apply(Var(kk, K), Seq(Var(pp, q), g(0, q))))
                cont = LetPair(p, k, q, K, cap, resumed)
                ref = source_case([(x, q), (y, q)], b,
                                  [lambda x_, y_: Pair(Seq(x_, g(0, q)), y_),
                                   lambda x_, y_: Pair(Seq(y_, g(0, q)), x_)], qq)
                return cont, ref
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


def _contains_arrow(ty):
    if isinstance(ty, Arrow):
        return True
    if isinstance(ty, Ten):
        return _contains_arrow(ty.left) or _contains_arrow(ty.right)
    return False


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
    cont_body, ref_body = g.program(depth=2 if g.rng.random() < 0.3 else 1)
    for w in reversed(g._wrap):
        ref_body = w(ref_body)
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
    n_in = width(type_of(cont)[1].dom)
    # the routing that tells result positions holding fresh lines apart from
    # those holding data: in materialized mode it has been drawn as swaps,
    # so take it from the unmaterialized compile of the same programs
    if materialize:
        nto_c = compile(cont).perm.new_to_old
        nto_r = compile(ref).perm.new_to_old
    else:
        nto_c, nto_r = r_cont.perm.new_to_old, r_ref.perm.new_to_old
    if r_ref.circuit.n_qubits <= 11:  # pytket simulates at most 11 qubits
        A, R = full(r_cont), full(r_ref)
        if not np.allclose(A, R, atol=ATOL, rtol=0):
            # the result positions carrying data must agree exactly; the
            # input-side positions (spent lines) and the result positions
            # that hold a fresh carrier line (a returned function's open
            # input, never a program input) are laid out by each lowering's
            # own convention and may be permuted between the two
            n = r_ref.circuit.n_qubits
            free_c = {i for i in range(n) if i < n_in or nto_c[i] >= n_in}
            free_r = {i for i in range(n) if i < n_in or nto_r[i] >= n_in}
            assert free_c == free_r, f"seed {seed}: the two lowerings place fresh lines at different result positions"
            assert _agree(lambda idx: A[:, idx], lambda idx: R[:, idx], range(A.shape[1]),
                          n, n_in, sorted(free_c)), f"seed {seed}: operators differ"
    else:
        # beyond pytket's simulation: compare the two operators column by
        # column on 64 pseudo-random computational basis inputs (and |0...0>),
        # each amplitude vector computed exactly by a numpy simulation of the
        # decomposed circuit followed by its routing
        n = r_ref.circuit.n_qubits
        rng = random.Random(seed)
        inputs = [0] + [rng.randrange(1 << n) for _ in range(64)]
        cols = [(_column(r_cont, idx), _column(r_ref, idx)) for idx in inputs]
        if not all(np.allclose(a, b, atol=ATOL, rtol=0) for a, b in cols):
            # the same tolerance as the dense comparison: the spent positions
            # and the result positions holding fresh lines may be permuted
            free_c = {i for i in range(n) if i < n_in or nto_c[i] >= n_in}
            free_r = {i for i in range(n) if i < n_in or nto_r[i] >= n_in}
            assert free_c == free_r, f"seed {seed}: the two lowerings place fresh lines at different result positions"
            assert _agree(lambda idx: _column(r_cont, idx), lambda idx: _column(r_ref, idx),
                          inputs, n, n_in, sorted(free_c)), f"seed {seed}: operators differ"


def _agree(col_c, col_r, samples, n, n_in, free):
    """The two operators agree up to the conventions of the two lowerings:
    a relabeling of the fresh wires (every raw qubit beyond the program's
    inputs -- a returned function reads its argument from one of them, and
    which one is each lowering's choice) applied on both sides, and a
    permutation of the free output positions (spent inputs, fresh carrier
    lines). Candidate relabelings are grouped by an invariant signature of
    each wire's single-excitation column (amplitude magnitudes and output
    weights); identity within a group is tried first, then the other
    orders, each screened on a small sample of columns before the exact
    check on all of them (`_column_reorder` finds the output permutation)."""
    import itertools
    fresh = list(range(n_in, n))

    def profile(col):
        rows = np.flatnonzero(np.abs(col) > 1e-15)
        return tuple(sorted((round(float(abs(col[r])), 6), bin(int(r)).count("1")) for r in rows))

    def sig(col_fn, q):
        # the wire alone, and the wire beside each other wire (a controlled
        # gate between them shows in the output weights), as a multiset
        one = 1 << (n - 1 - q)
        return (profile(col_fn(one)),
                tuple(sorted(profile(col_fn(one | (1 << (n - 1 - p)))) for p in range(n) if p != q)))
    groups_c, groups_r = {}, {}
    for q in fresh:
        groups_c.setdefault(sig(col_c, q), []).append(q)
        groups_r.setdefault(sig(col_r, q), []).append(q)
    if set(groups_c) != set(groups_r) or any(len(groups_c[k]) != len(groups_r[k]) for k in groups_c):
        return False
    keys = list(groups_c)
    sample_list = list(samples)
    screen = sample_list[:48] + [1 << (n - 1 - q) for q in range(n)]

    def test(sigma, cols_idx):
        # the relabeling acts on the input side (raw qubits = columns); the
        # output side is position-indexed and covered by the free permutation
        def relabel(idx):
            out = 0
            for q_r in range(n):
                if (idx >> (n - 1 - q_r)) & 1:
                    out |= 1 << (n - 1 - sigma[q_r])
            return out
        cols = [(col_c(relabel(idx)), col_r(idx)) for idx in cols_idx]
        if all(np.allclose(a, b, atol=ATOL, rtol=0) for a, b in cols):
            return True
        return _column_reorder(cols, n, free) is not None
    tried = 0
    for choice in itertools.product(*[itertools.permutations(groups_c[k]) for k in keys]):
        tried += 1
        if tried > 720:
            return False
        sigma = {q: q for q in range(n_in)}
        for k, perm in zip(keys, choice):
            for q_r, q_c in zip(groups_r[k], perm):
                sigma[q_r] = q_c
        if test(sigma, screen) and test(sigma, sample_list):
            return True
    return False


def _column_reorder(cols, n, free):
    """A permutation of the given output positions carrying every cont
    column onto its ref column, or None. The columns are sparse (few gates
    on a wiring): a column with one amplitude on each side gives, for every
    free position, the bit it carries, and over the samples these bit
    signatures identify the position's image; positions sharing a signature
    are tried in every order. The candidate is then verified on all columns
    and all amplitudes (sparse check)."""
    import itertools
    sparse = []
    for a, b in cols:
        ia = np.flatnonzero(np.abs(a) > 1e-15)
        ib = np.flatnonzero(np.abs(b) > 1e-15)
        if len(ia) != len(ib):
            return None
        sparse.append((ia, a[ia], b, ib))

    def bit(i, pos):
        return (int(i) >> (n - 1 - pos)) & 1

    def verify(nto):
        for ia, va, b, _ib in sparse:
            for i, v in zip(ia, va):
                j = 0
                for pos in range(n):
                    j |= bit(i, nto[pos]) << (n - 1 - pos)
                if abs(b[j] - v) > ATOL:
                    return False
        return True
    singles = [(ia[0], ib[0]) for ia, _va, _b, ib in sparse if len(ia) == 1]
    for ia, _va, _b, ib in sparse:
        if len(ia) == 1:
            for pos in range(n):
                if pos not in free and bit(ia[0], pos) != bit(ib[0], pos):
                    return None
    sig_a = {p: tuple(bit(i, p) for i, _j in singles) for p in free}
    sig_r = {p: tuple(bit(j, p) for _i, j in singles) for p in free}
    groups = {}
    for p in free:
        groups.setdefault(sig_a[p], [[], []])[0].append(p)
    for p in free:
        if sig_r[p] not in groups:
            return None
        groups[sig_r[p]][1].append(p)
    if any(len(g[0]) != len(g[1]) for g in groups.values()):
        return None
    if any(len(g[0]) > 7 for g in groups.values()):
        return None
    keys = list(groups)
    # nto is indexed by ref position and names the cont position whose bit
    # it carries (see verify)
    for choice in itertools.product(*[itertools.permutations(groups[k][0]) for k in keys]):
        nto = list(range(n))
        for k, perm in zip(keys, choice):
            for pos, src in zip(groups[k][1], perm):
                nto[pos] = src
        if verify(nto):
            return nto
    return None


def _column(r, idx):
    """The operator's column for basis input idx, routing applied (big-endian)."""
    from pytket.passes import DecomposeBoxes
    c = r.circuit.copy()
    DecomposeBoxes().apply(c)
    n = c.n_qubits
    state = np.zeros((2,) * n, dtype=complex)
    state[tuple((idx >> (n - 1 - j)) & 1 for j in range(n))] = 1.0
    for cmd in c.get_commands():
        wires = [qb.index[0] for qb in cmd.qubits]
        U = np.asarray(cmd.op.get_unitary()).reshape((2,) * (2 * len(wires)))
        state = np.tensordot(U, state, axes=(list(range(len(wires), 2 * len(wires))), wires))
        # tensordot puts the gate's output axes first: move them back
        state = np.moveaxis(state, list(range(len(wires))), wires)
    vec = state.reshape(-1) * np.exp(1j * np.pi * float(c.phase))
    out = np.zeros_like(vec)
    nto = list(r.perm.new_to_old)
    for i_ in np.flatnonzero(np.abs(vec) > 1e-15):
        o = 0
        for j in range(n):
            if (int(i_) >> (n - 1 - nto[j])) & 1:
                o |= 1 << (n - 1 - j)
        out[o] = vec[i_]
    return out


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
