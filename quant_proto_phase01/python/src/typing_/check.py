# src/typing_/check.py
"""Lightweight runtime typechecking and (dom,cod) inference for terms."""

from __future__ import annotations

from typing import Tuple

from lang.analysis import facts, fold_nodes, node_fact
from lang.types import has_arrow as _has_arrow
from lang.types import Ty, Q as Q_ty, Ten, Plus, Dual, Unit, Arrow, width, pretty, dual, build_plus_tree
from compile.linear_wiring import _SwapRun
from lang.terms import (
    Term, Contextual,
    Id, Seq, TenTerm,
    TwistTen, AssocTenL, AssocTenR,
    TwistPlus, AssocPlusL, AssocPlusR,
    DistL, DistR, UndistL, UndistR,
    WireIdentity, TagPerm, Capture, HandleFamily, CasePar, Inverse, RepresentationScope, left_tensor,
    Feedback,
    # Phase 0 gates
    H, S, CX,
    # Phase 4C fixed gates
    X, Y, Z, T, Tdg, Sdg, CZ, CCX, CSWAP,
    # Phase 4C parameterized gates
    Rz, Rx, Ry, Phase, CRz,
    # Controlled single-qubit gates
    CH, CS, CSdg,
    # Compact-closed structure
    Cup, Cap,
    # Higher-order constructs
    FunVar, Deferred, Freeze, Export, Lam, Apply,
    # Tensor intro/elim and variables (full source language)
    Pair, LetPair, Var,
    # Case/copairing and bifunctor
    Case,
    CaseExpr,
    PlusMap,
    NPlusMap,
    PhasedPlusMap,
    PhasedControl,
    # Exponentials of structural involutions
    ExpSwap, ExpInvolution,
    # Controlled combinator
    Ctrl,
    # Qubit encoding isomorphism
    EncodeQubit, DecodeQubit,
    # Scalar phase
    GlobalPhase,
    # Datatype control
    DatatypeControl, ValidTagControl,
    # Coherent sum introduction
    Sum,
)


class TypeCheckError(TypeError):
    """Raised when a term is ill-typed."""

DomCod = Tuple[Ty, Ty]


def _free_var_width(t: Term, bound: frozenset = frozenset()) -> int:
    """Compute total wire width of free variables in t."""
    if isinstance(t, (Deferred, Freeze, Export)):
        return 0                 # a retained value occupies no wire
    if isinstance(t, Var):
        return width(t.ty) if t.name not in bound else 0
    if isinstance(t, LetPair):
        return (_free_var_width(t.pair, bound)
                + _free_var_width(t.body, bound | {t.x, t.y}))
    if isinstance(t, Lam):
        return _free_var_width(t.body, bound | {t.name})
    if isinstance(t, Pair):
        return _free_var_width(t.fst, bound) + _free_var_width(t.snd, bound)
    if isinstance(t, Apply):
        return _free_var_width(t.f, bound) + _free_var_width(t.arg, bound)
    if isinstance(t, PlusMap):
        return _free_var_width(t.left, bound) + _free_var_width(t.right, bound)
    if isinstance(t, Seq):
        return _free_var_width(t.f, bound) + _free_var_width(t.g, bound)
    if isinstance(t, TenTerm):
        return _free_var_width(t.f, bound) + _free_var_width(t.g, bound)
    if isinstance(t, Case):
        return _free_var_width(t.left, bound) + _free_var_width(t.right, bound)
    if isinstance(t, CaseExpr):
        return (_free_var_width(t.scrut, bound)
                + _free_var_width(t.left, bound | {t.x})
                + _free_var_width(t.right, bound | {t.y}))
    if isinstance(t, NPlusMap):
        # Sum of free var widths across all branches. Per the o_n_plusmap
        # convention each branch references its own subset of the shared context.
        return sum(_free_var_width(b, bound) for b in t.branches)
    if isinstance(t, Capture):
        return _free_var_width(t.term, bound)
    if isinstance(t, CasePar):
        return _free_var_width(t.case, bound)
    if isinstance(t, HandleFamily):
        return (sum(_free_var_width(u, bound) for u in t.providers)
                + _free_var_width(t.client, bound))
    return 0  # Structural isos, gates, Id, etc.


def _tensor_leaves(ty) -> list:
    """The outer tensor leaves of ty, in order; an arrow is one leaf."""
    if isinstance(ty, Ten):
        return _tensor_leaves(ty.left) + _tensor_leaves(ty.right)
    return [ty]


def _word(n):
    """Exactly the historical left-associated Q word. Share its prefixes
    within a compile so every inferred outer context need not rebuild it."""
    table = facts(_word)
    if table is None:
        table = {}
    words = table.setdefault("prefixes", [Unit(), Q_ty()])
    while len(words) <= n:
        words.append(Ten(words[-1], words[1]))
    return words[n]


@node_fact
def _infer(t: Term) -> DomCod:
    """Return (dom, cod) for term t; raise TypeCheckError if ill-typed."""
    if isinstance(t, Contextual):
        from typing_.contexts import derive
        d = derive(t)
        if any(d.residual):
            raise TypeCheckError("held context: missing argument use at export")
        return d.dom, d.cod
    if isinstance(t, Id):
        return (t.ty, t.ty)

    if isinstance(t, Inverse):
        from compile.frames import semantic_dim
        from compile.operation_rewrites import requires_unsupported_undistribution
        from compile.to_pytket import _free_names

        dom, cod = _infer(t.body)
        if _free_names(t.body):
            raise TypeCheckError("Inverse requires a closed operation")
        if _has_arrow(dom) or _has_arrow(cod):
            raise TypeCheckError("Inverse requires first-order endpoints")
        if semantic_dim(dom) != semantic_dim(cod):
            raise TypeCheckError("Inverse requires equal semantic dimensions")
        if requires_unsupported_undistribution(t.body):
            raise TypeCheckError("Inverse distributivity requires ground or ground-sum factors")
        return cod, dom

    if isinstance(t, RepresentationScope):
        from compile.to_pytket import _free_names

        representation, original = _infer(Inverse(t.forward))
        if _infer(t.body) != (representation, representation) or _free_names(t.body):
            raise TypeCheckError("RepresentationScope requires a closed body at its representation type")
        return original, original

    if isinstance(t, GlobalPhase):
        # Scalar z·I on ty: same input and output type.
        return (t.ty, t.ty)

    if isinstance(t, (Seq, TenTerm)):
        return fold_nodes(t, _product_children, _product_type)

    if isinstance(t, TwistTen):
        return (Ten(t.a, t.b), Ten(t.b, t.a))

    if isinstance(t, AssocTenL):
        return (Ten(Ten(t.a, t.b), t.c), Ten(t.a, Ten(t.b, t.c)))

    if isinstance(t, AssocTenR):
        return (Ten(t.a, Ten(t.b, t.c)), Ten(Ten(t.a, t.b), t.c))

    if isinstance(t, TwistPlus):
        return (Plus(t.a, t.b), Plus(t.b, t.a))

    if isinstance(t, AssocPlusL):
        return (Plus(Plus(t.a, t.b), t.c), Plus(t.a, Plus(t.b, t.c)))

    if isinstance(t, AssocPlusR):
        return (Plus(t.a, Plus(t.b, t.c)), Plus(Plus(t.a, t.b), t.c))

    if isinstance(t, DistL):
        dom = Ten(Plus(t.a, t.b), t.c)
        cod = Plus(Ten(t.a, t.c), Ten(t.b, t.c))
        return (dom, cod)

    if isinstance(t, DistR):
        dom = Ten(t.a, Plus(t.b, t.c))
        cod = Plus(Ten(t.a, t.b), Ten(t.a, t.c))
        return (dom, cod)

    # UndistL: (a⊗c) ⊕ (b⊗c) → (a⊕b)⊗c (inverse of DistL)
    if isinstance(t, UndistL):
        dom = Plus(Ten(t.a, t.c), Ten(t.b, t.c))
        cod = Ten(Plus(t.a, t.b), t.c)
        return (dom, cod)

    # UndistR: (a⊗b) ⊕ (a⊗c) → a⊗(b⊕c) (inverse of DistR)
    if isinstance(t, UndistR):
        dom = Plus(Ten(t.a, t.b), Ten(t.a, t.c))
        cod = Ten(t.a, Plus(t.b, t.c))
        return (dom, cod)

    if isinstance(t, WireIdentity):
        # Wire-level identity between two types of equal width.
        if width(t.dom) != width(t.cod):
            raise TypeCheckError(
                f"WireIdentity: width mismatch dom={width(t.dom)} "
                f"vs cod={width(t.cod)}"
            )
        return (t.dom, t.cod)

    if isinstance(t, CasePar):
        from compile.caseplan import certify_casepar
        plan = certify_casepar(t)
        return (_infer(plan.head)[0], Arrow(Arrow(plan.sum_ty, Unit()), plan.c_ty))

    if isinstance(t, Capture):
        # d_{P,Q,R} : ((P -o Q) -o R) -> P (x) (Q -o R). Constructor-specific
        # checks only (never a width-based cast): the captured computation
        # must have EXACTLY the arrow shape, and P, R must be first-order --
        # a necessary condition for the paper's ground restriction; the
        # ground WITNESS itself is supplied by the sealed Source operation.
        dom, cod = _infer(t.term)
        expected = Arrow(Arrow(t.p, t.q), t.r)
        if cod != expected:
            raise TypeCheckError(
                f"Capture: the captured computation has type {cod}, not "
                f"{expected}")
        for site, ty in (("P", t.p), ("R", t.r)):
            if _has_arrow(ty):
                raise TypeCheckError(
                    f"Capture: {site} = {ty} is higher-order; capture needs "
                    f"ground P and R (a higher-order result has no strategy)")
        return (dom, Ten(t.p, Arrow(t.q, t.r)))

    if isinstance(t, HandleFamily):
        # e_n. Constructor-specific checks: every provider has EXACTLY the
        # shape A_i -o (B_i (x) K_i), the client EXACTLY Ftree -o C with the
        # left-associated interface tree, and A_i, C are first-order (the
        # necessary condition for the ground witness the sealed Source
        # operation supplies). B_i, K_i are unrestricted.
        n = len(t.providers)
        if n == 0 or not (len(t.a_tys) == len(t.b_tys) == len(t.k_tys) == n):
            raise TypeCheckError(
                f"HandleFamily: {n} providers but "
                f"{len(t.a_tys)}/{len(t.b_tys)}/{len(t.k_tys)} A/B/K types")
        doms = []
        for i, u in enumerate(t.providers):
            u_dom, u_cod = _infer(u)
            expected = Arrow(t.a_tys[i], Ten(t.b_tys[i], t.k_tys[i]))
            if u_cod != expected:
                raise TypeCheckError(
                    f"HandleFamily: provider {i} has type {u_cod}, not "
                    f"{expected}")
            if _has_arrow(t.a_tys[i]):
                raise TypeCheckError(
                    f"HandleFamily: A_{i} = {t.a_tys[i]} is higher-order; the "
                    f"family needs ground A_i (a higher-order interface "
                    f"argument has no strategy)")
            doms.append(u_dom)
        # The client's domain may associate the interface tensor its own way
        # (an explicit `Family.both p (both q r)` descriptor): accept it when
        # its outer tensor leaves, in order, are exactly the declared
        # interface arrows A_i -o B_i -- each arrow one leaf, whatever its
        # domain or codomain contains -- and its codomain is C.
        f_leaves = [Arrow(a, b) for a, b in zip(t.a_tys, t.b_tys)]
        ftree = left_tensor(f_leaves)
        c_dom, c_cod = _infer(t.client)
        expected_client = Arrow(ftree, t.c_ty)
        if not (isinstance(c_cod, Arrow)
                and _tensor_leaves(c_cod.dom) == f_leaves
                and c_cod.cod == t.c_ty):
            raise TypeCheckError(
                f"HandleFamily: the client has type {c_cod}, not "
                f"{expected_client} (or another association of the same "
                f"interface leaves)")
        if _has_arrow(t.c_ty):
            raise TypeCheckError(
                f"HandleFamily: C = {t.c_ty} is higher-order; the family needs "
                f"a ground client result (the paper's obstruction); extras "
                f"K_i may be higher-order")
        doms.append(c_dom)
        dom = None
        for d in doms:
            if isinstance(d, Unit):
                continue
            dom = d if dom is None else Ten(dom, d)
        return (dom if dom is not None else Unit(),
                Ten(t.c_ty, left_tensor(t.k_tys)))

    if isinstance(t, TagPerm):
        # Permutation of basis states on a fixed-width type.
        k = width(t.ty)
        n = len(t.perm)
        if n > 2 ** k:
            raise TypeCheckError(
                f"TagPerm: perm length {n} exceeds 2^width(ty)={2**k}"
            )
        # Validate it's a valid permutation of {0..n-1}.
        seen = set(t.perm)
        if len(seen) != n or not all(0 <= x < n for x in t.perm):
            raise TypeCheckError(
                f"TagPerm: not a valid permutation of 0..{n-1}: {t.perm}"
            )
        return (t.ty, t.ty)

    if isinstance(t, Feedback):
        # Feedback_k(body) : A → B
        # where body : (A ⊗ X) → (B ⊗ X) with width(X) = k
        body_dom, body_cod = _infer(t.body)
        k = t.k
        body_width = width(body_dom)
        if width(body_cod) != body_width:
            raise TypeCheckError(
                f"Feedback body must have equal input/output width, got "
                f"dom width {body_width}, cod width {width(body_cod)}"
            )
        if k < 0 or k > body_width:
            raise TypeCheckError(
                f"Feedback loop size k={k} out of range for body width {body_width}"
            )
        # The external type has width = body_width - k
        # We return a "synthetic" type based on width
        # For Phase 3, we use a width-based approach:
        # dom/cod of Feedback is (body_width - k) wires
        external_width = body_width - k
        if external_width == 0:
            raise TypeCheckError("Feedback cannot have zero external wires")
        # Build type as Q^external_width
        ext_ty = Q_ty()
        for _ in range(external_width - 1):
            ext_ty = Ten(ext_ty, Q_ty())
        return (ext_ty, ext_ty)

    # Phase 0 single-wire gates
    if isinstance(t, (H, S)):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n:
            raise TypeCheckError(f"Gate index out of range: i={t.i}, width={n}")
        return (t.ty_total, t.ty_total)

    # Phase 0 two-wire gate
    if isinstance(t, CX):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"CX index out of range: (i,j)=({t.i},{t.j}), width={n}")
        if t.i == t.j:
            raise TypeCheckError("CX requires distinct control/target indices (i != j).")
        return (t.ty_total, t.ty_total)

    # Phase 4C single-wire fixed gates
    if isinstance(t, (X, Y, Z, T, Tdg, Sdg)):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n:
            raise TypeCheckError(f"Gate index out of range: i={t.i}, width={n}")
        return (t.ty_total, t.ty_total)

    # Phase 4C two-wire fixed gate (CZ)
    if isinstance(t, CZ):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"CZ index out of range: (i,j)=({t.i},{t.j}), width={n}")
        if t.i == t.j:
            raise TypeCheckError("CZ requires distinct indices (i != j).")
        return (t.ty_total, t.ty_total)

    # Phase 4C three-wire fixed gate (CCX/Toffoli)
    if isinstance(t, CCX):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n or t.k < 0 or t.k >= n:
            raise TypeCheckError(f"CCX index out of range: (i,j,k)=({t.i},{t.j},{t.k}), width={n}")
        if t.i == t.j or t.j == t.k or t.i == t.k:
            raise TypeCheckError("CCX requires three distinct indices.")
        return (t.ty_total, t.ty_total)

    # Phase 4C three-wire fixed gate (CSWAP/Fredkin)
    if isinstance(t, _SwapRun):
        n = width(t.ty)
        if _has_arrow(t.ty) or any(len(set(step)) != 3 or min(step) < 0 or
                                  max(step) >= n for step in t.steps):
            raise TypeCheckError("Invalid controlled permutation")
        return t.ty, t.ty
    if isinstance(t, CSWAP):
        n = width(t.ty_total)
        if t.c < 0 or t.c >= n or t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"CSWAP index out of range: (c,i,j)=({t.c},{t.i},{t.j}), width={n}")
        if t.c == t.i or t.c == t.j or t.i == t.j:
            raise TypeCheckError("CSWAP requires three distinct indices.")
        return (t.ty_total, t.ty_total)

    # Phase 4C single-wire parameterized gates
    if isinstance(t, (Rz, Rx, Ry, Phase)):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n:
            raise TypeCheckError(f"Gate index out of range: i={t.i}, width={n}")
        return (t.ty_total, t.ty_total)

    # Phase 4C two-wire parameterized gate (CRz)
    if isinstance(t, CRz):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"CRz index out of range: (i,j)=({t.i},{t.j}), width={n}")
        if t.i == t.j:
            raise TypeCheckError("CRz requires distinct control/target indices (i != j).")
        return (t.ty_total, t.ty_total)

    # Controlled single-qubit gates (for quantum case expressions)
    if isinstance(t, (CH, CS, CSdg)):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"Controlled gate index out of range: (i,j)=({t.i},{t.j}), width={n}")
        if t.i == t.j:
            raise TypeCheckError("Controlled gate requires distinct control/target indices (i != j).")
        return (t.ty_total, t.ty_total)

    # ExpSwap: two-wire parameterized gate
    if isinstance(t, ExpSwap):
        n = width(t.ty_total)
        if t.i < 0 or t.i >= n or t.j < 0 or t.j >= n:
            raise TypeCheckError(f"ExpSwap index out of range: (i,j)=({t.i},{t.j}), width={n}")
        if t.i == t.j:
            raise TypeCheckError("ExpSwap requires distinct wire indices (i != j).")
        return (t.ty_total, t.ty_total)

    # ExpInvolution: parameterized structural involution
    if isinstance(t, ExpInvolution):
        # The body must be a structural term (checked at compile time)
        # Type is the same as the body's type
        body_dom, body_cod = _infer(t.body)
        if width(body_dom) != width(body_cod):
            raise TypeCheckError(
                f"ExpInvolution body must have equal domain and codomain width, "
                f"got {width(body_dom)} and {width(body_cod)}"
            )
        # ExpInvolution preserves the type (since exp(iθP) : A → A when P : A → A)
        return (body_dom, body_cod)

    # Ctrl: controlled combinator
    # Ctrl(f) : Bool ⊗ A → Bool ⊗ A when f : A → A
    if isinstance(t, Ctrl):
        body_dom, body_cod = _infer(t.body)
        if width(body_dom) != width(body_cod):
            raise TypeCheckError(
                f"Ctrl body must have equal domain and codomain width, "
                f"got {width(body_dom)} and {width(body_cod)}"
            )
        # Bool = I + I (control qubit)
        Bool = Plus(Unit(), Unit())
        # Ctrl(f : A → A) : Bool ⊗ A → Bool ⊗ A
        return (Ten(Bool, body_dom), Ten(Bool, body_cod))

    # Qubit encoding isomorphism: Q ↔ I + I (with implicit ancilla)
    if isinstance(t, EncodeQubit):
        # encode : Q → I + I
        return (Q_ty(), Plus(Unit(), Unit()))

    if isinstance(t, DecodeQubit):
        # decode : I + I → Q
        return (Plus(Unit(), Unit()), Q_ty())

    # Case/bifunctor: [f, g] : (A + B) → (C + D)
    if isinstance(t, Case):
        # left  : A → C
        # right : B → D
        # Result: (A + B) → (C + D)
        # The tag is preserved — Case is a diagonal map on the sum.
        left_dom, left_cod = _infer(t.left)
        right_dom, right_cod = _infer(t.right)

        # Check that branch domains match declared types (by width)
        if width(left_dom) != width(t.ty_left):
            raise TypeCheckError(
                f"Case left branch domain mismatch:\n"
                f"  declared ty_left = {pretty(t.ty_left)} (width {width(t.ty_left)})\n"
                f"  actual left dom  = {pretty(left_dom)} (width {width(left_dom)})"
            )
        if width(right_dom) != width(t.ty_right):
            raise TypeCheckError(
                f"Case right branch domain mismatch:\n"
                f"  declared ty_right = {pretty(t.ty_right)} (width {width(t.ty_right)})\n"
                f"  actual right dom  = {pretty(right_dom)} (width {width(right_dom)})"
            )

        # Result type: (A + B) → (C + D), tag preserved
        dom = Plus(t.ty_left, t.ty_right)
        cod = Plus(left_cod, right_cod)
        return (dom, cod)

    # PlusMap (⊕-Map): f ⊕ g : (A + B) → (C + D)
    if isinstance(t, PlusMap):
        # left  : A → C
        # right : B → D
        # Result: (A + B) → (C + D), tag preserved
        left_dom, left_cod = _infer(t.left)
        right_dom, right_cod = _infer(t.right)

        # Check that branch domains match declared types (by width)
        # Allow wider domain if accounted for by free variables
        if width(left_dom) != width(t.ty_left):
            fv_w = _free_var_width(t.left)
            if width(left_dom) != width(t.ty_left) + fv_w:
                raise TypeCheckError(
                    f"PlusMap left branch domain mismatch:\n"
                    f"  declared ty_left = {pretty(t.ty_left)} (width {width(t.ty_left)})\n"
                    f"  actual left dom  = {pretty(left_dom)} (width {width(left_dom)})\n"
                    f"  free var width   = {fv_w}"
                )
        if width(right_dom) != width(t.ty_right):
            fv_w = _free_var_width(t.right)
            if width(right_dom) != width(t.ty_right) + fv_w:
                raise TypeCheckError(
                    f"PlusMap right branch domain mismatch:\n"
                    f"  declared ty_right = {pretty(t.ty_right)} (width {width(t.ty_right)})\n"
                    f"  actual right dom  = {pretty(right_dom)} (width {width(right_dom)})\n"
                    f"  free var width    = {fv_w}"
                )

        # Result type: (A + B) → (C + D), tag preserved
        dom = Plus(t.ty_left, t.ty_right)
        cod = Plus(left_cod, right_cod)
        return (dom, cod)

    # NPlusMap: n-ary coherent sum eliminator
    if isinstance(t, NPlusMap):
        n = len(t.summand_types)
        if n < 1:
            raise TypeCheckError("NPlusMap needs at least 1 summand")
        if len(t.branches) != n:
            raise TypeCheckError(
                f"NPlusMap: {n} summand types but {len(t.branches)} branches"
            )
        dom_sum = build_plus_tree(list(t.summand_types))
        cod_types = []
        for i, (st, br) in enumerate(zip(t.summand_types, t.branches)):
            d, c = _infer(br)
            # Allow wider domain if accounted for by free variables (open branch).
            if width(d) != width(st):
                fv_w = _free_var_width(br)
                if width(d) != width(st) + fv_w:
                    raise TypeCheckError(
                        f"NPlusMap branch {i}: domain width {width(d)} "
                        f"!= summand width {width(st)} (fv width {fv_w})"
                    )
            cod_types.append(c)
        cod_sum = build_plus_tree(cod_types)
        return (dom_sum, cod_sum)

    # PhasedPlusMap: like PlusMap but with phase on left branch
    if isinstance(t, PhasedPlusMap):
        # Same typing as PlusMap, phase is runtime parameter
        left_dom, left_cod = _infer(t.left)
        right_dom, right_cod = _infer(t.right)

        # Check that branch domains match declared types (by width)
        if width(left_dom) != width(t.ty_left):
            raise TypeCheckError(
                f"PhasedPlusMap left branch domain mismatch:\n"
                f"  declared ty_left = {pretty(t.ty_left)} (width {width(t.ty_left)})\n"
                f"  actual left dom  = {pretty(left_dom)} (width {width(left_dom)})"
            )
        if width(right_dom) != width(t.ty_right):
            raise TypeCheckError(
                f"PhasedPlusMap right branch domain mismatch:\n"
                f"  declared ty_right = {pretty(t.ty_right)} (width {width(t.ty_right)})\n"
                f"  actual right dom  = {pretty(right_dom)} (width {width(right_dom)})"
            )

        # Result type: (A + B) → (C + D), tag preserved
        dom = Plus(t.ty_left, t.ty_right)
        cod = Plus(left_cod, right_cod)
        return (dom, cod)

    # PhasedControl: phase-weighted n-ary control
    if isinstance(t, Sum):
        # Logical endpoints: (Γ₁ ⊗ Γ₂, A ⊕ B). The branch packing P^br is a
        # compilation frame, NOT a Ty — see the Sum docstring.
        g1, a = _infer(t.left)
        g2, b = _infer(t.right)
        def _tensor_context(x, y):
            if isinstance(x, Unit):
                return y
            if isinstance(y, Unit):
                return x
            return Ten(x, y)
        return (_tensor_context(g1, g2), Plus(a, b))

    if isinstance(t, ValidTagControl):
        from compile.to_pytket import _free_names
        from lang.types import flatten_plus

        leaves = flatten_plus(t.dt_rep) if isinstance(t.dt_rep, Plus) else [t.dt_rep]
        if t.arity != len(leaves) or not all(isinstance(leaf, Unit) for leaf in leaves):
            raise TypeCheckError("ValidTagControl requires the declared finite tag layout")
        if (_has_arrow(t.a_ty) or _infer(t.body) != (t.a_ty, t.a_ty)
                or _free_names(t.body)):
            raise TypeCheckError("ValidTagControl requires a closed first-order payload operation")
        ty = Ten(t.dt_rep, t.a_ty)
        return ty, ty

    if isinstance(t, DatatypeControl):
        # Type: D ⊗ A → D ⊗ A (tensor frame; see the class docstring for why
        # this is NOT the flat sum ⊕ᵢ A).
        return (Ten(t.dt_rep, t.a_ty), Ten(t.dt_rep, t.a_ty))

    if isinstance(t, PhasedControl):
        # Type: D ⊗ A → D ⊗ A where D = dt_rep
        # phases is just runtime data, doesn't affect typing
        dom = Ten(t.dt_rep, t.a_ty)
        cod = Ten(t.dt_rep, t.a_ty)
        return (dom, cod)

    # CaseExpr: pattern-matching case with variable binding
    if isinstance(t, CaseExpr):
        # case scrut of | inl x => left | inr y => right
        # scrut : Γ → A + B
        # left  : x:A in scope, produces C
        # right : y:B in scope, produces C (for true copairing)
        scrut_dom, scrut_cod = _infer(t.scrut)

        # Scrutinee must produce a sum type
        # Check width matches A + B = ty_x + ty_y
        expected_sum = Plus(t.ty_x, t.ty_y)
        if width(scrut_cod) != width(expected_sum):
            raise TypeCheckError(
                f"CaseExpr scrutinee codomain width mismatch:\n"
                f"  expected {pretty(expected_sum)} (width {width(expected_sum)})\n"
                f"  got {pretty(scrut_cod)} (width {width(scrut_cod)})"
            )

        # Type-check branches: they operate on the payload type
        # x:A in scope for left, y:B in scope for right
        left_dom, left_cod = _infer(t.left)
        right_dom, right_cod = _infer(t.right)

        # Branch domains should include the bound variable type
        # For now, check that widths are compatible
        if width(left_dom) < width(t.ty_x):
            raise TypeCheckError(
                f"CaseExpr left branch domain too small:\n"
                f"  expected at least width {width(t.ty_x)} for x:{pretty(t.ty_x)}\n"
                f"  got {pretty(left_dom)} (width {width(left_dom)})"
            )
        if width(right_dom) < width(t.ty_y):
            raise TypeCheckError(
                f"CaseExpr right branch domain too small:\n"
                f"  expected at least width {width(t.ty_y)} for y:{pretty(t.ty_y)}\n"
                f"  got {pretty(right_dom)} (width {width(right_dom)})"
            )

        # Result type: dom(scrut) → Plus(left_cod, right_cod)
        # This preserves the tag (bifunctorial semantics)
        return (scrut_dom, Plus(left_cod, right_cod))

    # Compact-closed: Cup and Cap
    if isinstance(t, Cup):
        # η_A : I → A ⊗ A*
        return (Unit(), Ten(t.ty, dual(t.ty)))

    if isinstance(t, Cap):
        # ε_A : A* ⊗ A → I
        return (Ten(dual(t.ty), t.ty), Unit())

    # Higher-order: FunVar, Lam, Apply
    if isinstance(t, FunVar):
        # A function variable x : A → B occupies A ⊗ B wires (since A ⊸ B ≡ A* ⊗ B ≡ A ⊗ B).
        # As a term, it's identity on those wires.
        fn_ty = Ten(t.dom, t.cod)
        return (fn_ty, fn_ty)

    if isinstance(t, Lam):
        # Typing rule: Γ, x:A ⊢ body:B  ⇒  Γ ⊢ λx.body : A ⊸ B
        #
        # The body is compiled with x bound to width(A) extra input wires.
        # Body type: (Γ ⊗ A) → B
        # Lambda type: Γ → (A ⊸ B) where A ⊸ B = Arrow(A, B)
        #
        # The domain is the body's domain MINUS the x-binding (width(A) wires).
        # The codomain is Arrow(dom, cod) exposing both A-slot and B-slot.
        body_dom, body_cod = _infer(t.body)

        wA = width(t.dom)
        body_width = width(body_dom)

        # Compute gamma (free context) from both body_dom and free variables.
        # body_dom may not account for all free vars — e.g., PlusMap branches
        # with free variables don't widen their type.  We take the max of
        # (body_width - wA) and the explicit free-variable width.
        fv_w = _free_var_width(t.body, frozenset({t.name}))

        # Sanity check: body_dom width + hidden context should cover bound var
        if body_width + fv_w < wA:
            raise TypeCheckError(
                f"Lam body domain too small: body_dom width {body_width} + "
                f"free var width {fv_w} = {body_width + fv_w}, "
                f"but x:A has width {wA}"
            )

        # The lambda's codomain is Arrow(A, B) = A ⊸ B
        lam_cod = Arrow(t.dom, t.cod)

        # The lambda's domain is the context Γ.
        # Use max of body_dom inference and free-var computation:
        # - (body_width - wA) captures free vars reflected in body_dom
        # - fv_w captures ALL free vars including those hidden in PlusMap
        gamma_from_dom = max(0, body_width - wA)
        gamma_width = max(gamma_from_dom, fv_w)
        lam_dom = _word(gamma_width)

        return (lam_dom, lam_cod)

    if isinstance(t, Apply):
        # Typing rule: Γ₁ ⊢ f:A⊸B   Γ₂ ⊢ u:A  ⇒  Γ₁⊗Γ₂ ⊢ f u : B
        #
        # f produces Arrow(A, B) = [A_slot | B_slot] wires
        # arg produces A wires
        # Apply connects arg's output to f's A_slot (boundary splicing)
        # Result is B (the B_slot wires)
        f_dom, f_cod = _infer(t.f)
        arg_dom, arg_cod = _infer(t.arg)

        # f's codomain must be Arrow(A, B)
        if not isinstance(f_cod, Arrow):
            raise TypeCheckError(
                f"Apply expects function type, got {pretty(f_cod)}"
            )

        A = f_cod.dom  # argument type (domain of the function)
        B = f_cod.cod  # result type (codomain of the function)

        # arg's codomain must match A (by width)
        if width(arg_cod) != width(A):
            raise TypeCheckError(
                f"Apply argument type mismatch:\n"
                f"  expected {pretty(A)} (width {width(A)})\n"
                f"  got {pretty(arg_cod)} (width {width(arg_cod)})"
            )

        # Apply's domain is Γ₁ ⊗ Γ₂
        if isinstance(f_dom, Unit) and isinstance(arg_dom, Unit):
            apply_dom = Unit()
        elif isinstance(f_dom, Unit):
            apply_dom = arg_dom
        elif isinstance(arg_dom, Unit):
            apply_dom = f_dom
        else:
            apply_dom = Ten(f_dom, arg_dom)

        # Apply's codomain is B (the result type from the Arrow)
        return (apply_dom, B)

    # Full source language: Pair, LetPair, Var
    if isinstance(t, (Freeze, Export)):
        # imported scope state presented as data
        return (Unit(), t.ty)
    if isinstance(t, Deferred):
        # a retained value: its function type; its judgment's domain is the
        # context it names (the wires its commands act on in this scope)
        dom = Unit()
        for i, (_n, cty) in enumerate(t.ctx):
            dom = cty if i == 0 else Ten(dom, cty)
        return (dom, t.ty)
    if isinstance(t, Var):
        # Variable reference: x : A (identity on A wires)
        return (t.ty, t.ty)

    if isinstance(t, Pair):
        # Tensor introduction: (t, u) : A ⊗ B
        # Given t : A (from Γ1) and u : B (from Γ2) with disjoint contexts,
        # produces (t, u) : A ⊗ B (from Γ1 ⊎ Γ2).
        fst_dom, fst_cod = _infer(t.fst)
        snd_dom, snd_cod = _infer(t.snd)
        return (Ten(fst_dom, snd_dom), Ten(fst_cod, snd_cod))

    if isinstance(t, LetPair):
        # Tensor elimination: let (x, y) = t in u
        # t : A ⊗ B (t.pair produces A⊗B)
        # x : A, y : B in u : C
        # Result: let (x,y) = t in u : C
        pair_dom, pair_cod = _infer(t.pair)

        # The pair's codomain should be A ⊗ B = ty_x ⊗ ty_y
        expected_pair_ty = Ten(t.ty_x, t.ty_y)
        if width(pair_cod) != width(expected_pair_ty):
            raise TypeCheckError(
                f"LetPair pair codomain width mismatch:\n"
                f"  pair codomain = {pretty(pair_cod)} (width {width(pair_cod)})\n"
                f"  expected = {pretty(expected_pair_ty)} (width {width(expected_pair_ty)})"
            )

        # Body type depends on the body term itself
        body_dom, body_cod = _infer(t.body)

        # Typing rule: Γ1 ⊢ pair : A⊗B   Γ2, x:A, y:B ⊢ body : C
        #   ⟹ Γ1⊗Γ2 ⊢ let (x,y) = pair in body : C
        #
        # body_dom = Γ2 ⊗ A ⊗ B, so Γ2 has width = body_dom - bound_width.
        # LetPair dom = Γ1 ⊗ Γ2 = pair_dom ⊗ Γ2.
        bound_width = width(t.ty_x) + width(t.ty_y)
        free_context_width = max(0, width(body_dom) - bound_width)

        if free_context_width == 0:
            return (pair_dom, body_cod)
        else:
            # Body has free variables beyond the bound x, y.
            # Build a domain type that includes the pair's context (Γ1)
            # plus the body's free context (Γ2).
            gamma2 = _word(free_context_width)
            if isinstance(pair_dom, Unit):
                total_dom = gamma2
            else:
                total_dom = Ten(pair_dom, gamma2)
            return (total_dom, body_cod)

    raise TypeCheckError(f"Unknown term node: {t!r}")


def _product_children(t):
    return (t.f, t.g) if isinstance(t, (Seq, TenTerm)) else ()


def _product_type(t, parts):
    """Check both compositions bottom up, even along a long comb."""
    if not parts:
        return _infer(t)
    (d1, c1), (d2, c2) = parts
    if isinstance(t, TenTerm):
        return Ten(d1, d2), Ten(c1, c2)
    if c1 != d2 and (isinstance(t.f, Contextual) or isinstance(t.g, Contextual)):
        raise TypeCheckError("held context: composition requires matching interfaces")
    # Width equality permits structural transforms to compose with gates.
    if width(c1) != width(d2):
        raise TypeCheckError(
            "Seq type mismatch (width):\n"
            f"  cod(f) = {pretty(c1)} (width {width(c1)})\n"
            f"  dom(g) = {pretty(d2)} (width {width(d2)})"
        )
    return d1, c2


def type_of(t: Term) -> DomCod:
    """Infer both endpoints of the term and reject ill-typed applications."""
    return _infer(t)


def assert_well_typed(t: Term) -> None:
    """Raise TypeCheckError if t is ill-typed."""
    _ = type_of(t)
