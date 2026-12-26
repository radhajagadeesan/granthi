#!/usr/bin/env python3
"""Bridge script for OCaml surface language integration.

This script provides a JSON-based interface for the OCaml surface compiler
to call the Phase 0-4C Python compiler.

Usage:
    echo '{"type": "compile", "term": {...}}' | python bridge.py
    echo '{"type": "check_involution", "term": {...}}' | python bridge.py

Input JSON format for terms:
    {"node": "TwistPlus", "a": {"node": "Q"}, "b": {"node": "Q"}}
    {"node": "Id", "ty": {"node": "Plus", "left": {"node": "Q"}, "right": {"node": "Q"}}}
"""

import json
from functools import partial
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "python" / "src"
sys.path.insert(0, str(src_path))

from lang.analysis import analysis_scope, facts
from lang.types import Q, Ten, Plus, Unit, Arrow, Ty, width
from lang.terms import (
    Term, Id, Inverse, RepresentationScope, Seq, TenTerm, GlobalPhase, DatatypeControl, Sum,
    TwistTen, AssocTenL, AssocTenR,
    TwistPlus, AssocPlusL, AssocPlusR,
    DistL, DistR, UndistL, UndistR,
    WireIdentity, TagPerm,
    H, S, Sdg, T, Tdg, X, Y, Z,
    Rx, Ry, Rz, Phase,
    CX, CZ, CRz, CCX,
    # Controlled single-qubit gates
    CH, CS, CSdg,
    # Higher-order constructs
    FunVar, Lam, Apply, CasePar,
    # Exponentials of structural involutions
    ExpSwap, ExpInvolution,
    # Bifunctorial action on sums
    PlusMap,
    # N-ary coherent sum eliminator
    NPlusMap,
    # Phase-weighted bifunctorial action
    PhasedPlusMap,
    # Phase-weighted n-ary control
    PhasedControl,
    # Case combinator
    Case,
    # Full source language
    Var, Pair, LetPair,
    # Continuation family (issued by the sealed Source operations)
    Capture, HandleFamily,
)
from core.perm import WirePerm, identity, compose
from compile.to_pytket import compile


def parse_type(j: dict) -> Ty:
    """Share identical annotations while decoding a term. Types only,
    never values, binders or occurrences. No change to the wire format."""
    pool = facts(parse_type)
    if pool is None:
        pool = {}
    q, u = pool.setdefault("atoms", (Q(), Unit()))

    def go(t):
        node = t["node"]
        if node == "Q":
            return q
        if node in ("Unit", "I"):
            return u
        if node == "Arrow":
            constructor = Arrow
            a, b = go(t["dom"]), go(t["cod"])
        elif node in ("Ten", "Plus"):
            constructor = Ten if node == "Ten" else Plus
            a, b = go(t["left"]), go(t["right"])
        else:
            raise ValueError(f"Unknown type node: {node}")
        key = constructor, id(a), id(b)
        found = pool.get(key)
        if found is None:
            found = pool[key] = constructor(a, b)
        return found
    return go(j)


def _max_wire_index(j: dict) -> int:
    """Find the maximum wire index used in a JSON term."""
    node = j.get("node", "")
    max_idx = -1

    # Check for wire indices in gates
    if "i" in j:
        max_idx = max(max_idx, j["i"])
    if "j" in j:
        max_idx = max(max_idx, j["j"])
    if "k" in j:
        max_idx = max(max_idx, j["k"])

    # Recurse into subterms
    if "f" in j:
        max_idx = max(max_idx, _max_wire_index(j["f"]))
    if "g" in j:
        max_idx = max(max_idx, _max_wire_index(j["g"]))
    if "body" in j:
        max_idx = max(max_idx, _max_wire_index(j["body"]))
    if "arg" in j:
        max_idx = max(max_idx, _max_wire_index(j["arg"]))
    if "left" in j:
        max_idx = max(max_idx, _max_wire_index(j["left"]))
    if "right" in j:
        max_idx = max(max_idx, _max_wire_index(j["right"]))
    # Continuation family children (Capture.term, HandleFamily.providers /
    # .client). Each is parsed in its OWN local wire context below, so this
    # recursion only keeps the enclosing inference honest about gates that
    # sit directly beside such a node; a child never inherits a parent's
    # arrow-carrier width.
    if "term" in j and isinstance(j["term"], dict):
        max_idx = max(max_idx, _max_wire_index(j["term"]))
    if "client" in j and isinstance(j["client"], dict):
        max_idx = max(max_idx, _max_wire_index(j["client"]))
    for u in j.get("providers", ()) or ():
        if isinstance(u, dict):
            max_idx = max(max_idx, _max_wire_index(u))

    return max_idx


def parse_general_gate(j: dict, ty_total: Ty) -> Term:
    """Parse a general gate with arbitrary controls.

    JSON format: {"node": "Gate", "name": "H", "targets": [1], "controls": [0, 2]}

    For nested quantum case expressions, gates can have multiple controls
    (one for each nesting level).
    """
    from lang.terms import (
        Id, Seq,
        H, S, Sdg, T, Tdg, X, Y, Z,
        CH, CS, CSdg,
    )

    name = j["name"]
    targets = j["targets"]
    controls = j.get("controls", [])

    if len(targets) != 1:
        raise ValueError(f"General gate currently only supports single-target gates, got {targets}")

    target = targets[0]

    # No controls: just the basic gate
    if len(controls) == 0:
        if name == "H":
            return H(target, ty_total)
        elif name == "S":
            return S(target, ty_total)
        elif name == "Sdg":
            return Sdg(target, ty_total)
        elif name == "T":
            return T(target, ty_total)
        elif name == "Tdg":
            return Tdg(target, ty_total)
        elif name == "X":
            return X(target, ty_total)
        elif name == "Y":
            return Y(target, ty_total)
        elif name == "Z":
            return Z(target, ty_total)
        else:
            raise ValueError(f"Unknown gate name: {name}")

    # Single control: use existing controlled gates
    elif len(controls) == 1:
        ctrl = controls[0]
        if name == "H":
            return CH(ctrl, target, ty_total)
        elif name == "S":
            return CS(ctrl, target, ty_total)
        elif name == "Sdg":
            return CSdg(ctrl, target, ty_total)
        elif name == "X":
            return CX(ctrl, target, ty_total)
        elif name == "Z":
            return CZ(ctrl, target, ty_total)
        elif name == "T":
            # Controlled-T = CRz(π/4)
            import math
            return CRz(math.pi / 4, ctrl, target, ty_total)
        else:
            raise ValueError(f"No single-controlled version of gate: {name}")

    # Multiple controls: construct nested Ctrl terms
    # Gate(name, [target], [c0, c1, ...]) → Ctrl(Ctrl(...Ctrl(base_gate)...))
    # The Ctrl layout places controls as the first N wires, payload after.
    # This matches the lift_to_controlled pattern from OCaml elaboration.
    else:
        from lang.terms import Ctrl, Rz as RzTerm, Rx as RxTerm, Ry as RyTerm, CX as CXTerm
        import re

        n_ctrls = len(controls)
        inner_target = target - n_ctrls

        # Build base gate with adjusted wire index
        if name == "H":
            base = H(inner_target, ty_total)
        elif name == "S":
            base = S(inner_target, ty_total)
        elif name == "Sdg":
            base = Sdg(inner_target, ty_total)
        elif name == "T":
            base = T(inner_target, ty_total)
        elif name == "Tdg":
            base = Tdg(inner_target, ty_total)
        elif name == "X":
            base = X(inner_target, ty_total)
        elif name == "Y":
            base = Y(inner_target, ty_total)
        elif name == "Z":
            base = Z(inner_target, ty_total)
        elif name.startswith("Rz("):
            theta = float(re.search(r'Rz\(([^)]+)\)', name).group(1))
            base = RzTerm(theta, inner_target, ty_total)
        elif name.startswith("Rx("):
            theta = float(re.search(r'Rx\(([^)]+)\)', name).group(1))
            base = RxTerm(theta, inner_target, ty_total)
        elif name.startswith("Ry("):
            theta = float(re.search(r'Ry\(([^)]+)\)', name).group(1))
            base = RyTerm(theta, inner_target, ty_total)
        else:
            raise ValueError(
                f"Multi-controlled gate not supported for: {name}. "
                f"Controls: {controls}, target: {target}"
            )

        # Wrap in n_ctrls levels of Ctrl
        result = base
        for _ in range(n_ctrls):
            result = Ctrl(result)
        return result


def _build_ty_total(n_qubits: int) -> Ty:
    """Build a tensor type with n_qubits qubits: Q ⊗ Q ⊗ ... ⊗ Q."""
    if n_qubits <= 0:
        return Q()
    if n_qubits == 1:
        return Q()

    # Build right-associated: Q ⊗ (Q ⊗ (Q ⊗ ...))
    result = Q()
    for _ in range(n_qubits - 1):
        result = Ten(Q(), result)
    return result


def _type_lookup(rows):
    """Resolve a child-first type table once. Only type fields use this lookup."""
    if not isinstance(rows, list):
        raise ValueError("expected a list of type definitions")
    table = []

    def resolve(index):
        # bool is a subclass of int and negative subscripts wrap in Python.
        if type(index) is not int or not 0 <= index < len(table):
            raise ValueError("invalid or forward type reference")
        return table[index]

    binary = {"Ten": Ten, "Plus": Plus, "Arrow": Arrow}
    for row in rows:
        if row == ["Q"]:
            ty = Q()
        elif row == ["Unit"]:
            ty = Unit()
        elif (isinstance(row, list) and len(row) == 3
              and isinstance(row[0], str) and row[0] in binary):
            ty = binary[row[0]](resolve(row[1]), resolve(row[2]))
        else:
            raise ValueError("invalid type definition")
        table.append(ty)
    return resolve



def _min_width_from_types(j: dict, read_type=parse_type) -> int:
    """Find the minimum width implied by explicit type annotations in a term tree."""
    node = j.get("node", "")
    w = 0

    # Id nodes have an explicit type
    if node == "Id" and "ty" in j:
        w = max(w, width(read_type(j["ty"])))

    # Recurse into subterms
    for key in ("f", "g", "body", "arg", "left", "right", "scrut",
                "term", "client"):
        if key in j and isinstance(j[key], dict):
            w = max(w, _min_width_from_types(j[key], read_type))
    for u in j.get("providers", ()) or ():
        if isinstance(u, dict):
            w = max(w, _min_width_from_types(u, read_type))

    return w


@analysis_scope
def parse_term(j: dict, ty_total: Ty = None, min_qubits: int = 1) -> Term:
    """Parse a JSON term representation into a Term.

    ty_total: The total type context for gates. If None, inferred from max wire index
              and explicit type annotations in the term tree.
    min_qubits: Minimum qubit count for ty_total inference (default 1 for top-level,
                1 for TenTerm children which have their own local wire space).
    """
    if not isinstance(j, dict):
        raise ValueError("expected a term object")
    if "format" in j:
        if j["format"] != "granthi.types.v1" or j.keys() != {"format", "types", "term"}:
            raise ValueError("unsupported or malformed term encoding")
        read_type = _type_lookup(j["types"])
        j = j["term"]
    else:
        read_type = parse_type
    return _read_term(j, ty_total, min_qubits, read_type=read_type)


def _read_term(j, ty_total=None, min_qubits=1, *, read_type):
    # Bind the lookup to this message, including its gate width inference.
    # Term occurrences are always decoded separately by the ordinary reader.
    if not isinstance(j, dict) or "format" in j or "node" not in j:
        raise ValueError("expected a term node")
    parse_term = partial(_read_term, read_type=read_type)

    node = j["node"]
    # Only nodes which consume the ambient type need its inference.
    # In particular applications, lambdas and products parse each child
    # in its own context. Scanning every descendant here is redundant.
    if ty_total is None and node in (
        "H", "S", "Sdg", "T", "Tdg", "X", "Y", "Z", "Rx", "Ry", "Rz",
        "Phase", "CX", "CZ", "CRz", "CCX", "CH", "CS", "CSdg", "Gate",
        "CaseExpr", "ExpSwap", "ExpInvolution",
    ):
        ty_total = _build_ty_total(max(min_qubits, _max_wire_index(j)+1, _min_width_from_types(j, read_type)))

    # Structural combinators
    if node == "Id":
        return Id(read_type(j["ty"]))

    elif node == "Inverse":
        return Inverse(parse_term(j["body"], read_type(j["forward_domain"])))

    elif node == "RepresentationScope":
        return RepresentationScope(
            parse_term(j["forward"], read_type(j["domain"])),
            parse_term(j["body"], read_type(j["representation"])))

    elif node == "Sum":
        return Sum(float(j["alpha_theta"]), float(j["beta_theta"]),
                   parse_term(j["left"], None, min_qubits=1),
                   parse_term(j["right"], None, min_qubits=1))

    elif node == "DatatypeControl":
        return DatatypeControl(
            j["name"], int(j["arity"]),
            read_type(j["dt_rep"]), read_type(j["a_ty"]),
            tuple(parse_term(b, None, min_qubits=1) for b in j["branches"]))

    elif node == "GlobalPhase":
        return GlobalPhase(float(j["theta"]), read_type(j["ty"]))

    elif node == "Seq":
        # Each child of Seq gets its own ty_total inferred from local content,
        # like TenTerm does. This prevents global ty_total from mistyping
        # gates inside nested Lam/LetPair/etc.
        seq = Seq(parse_term(j["f"], None, min_qubits=1),
                  parse_term(j["g"], None, min_qubits=1))
        # the bridge boundary issues the certified Source case plan of an
        # expansion it recognizes (compile.caseplan); the continuation
        # lowering consumes only that plan
        from compile.caseplan import register as _register_case
        _register_case(seq)
        return seq

    elif node == "TenTerm":
        # Each child of TenTerm uses its own local wire space,
        # so infer ty_total independently for each child with min_qubits=1.
        return TenTerm(parse_term(j["f"], None, min_qubits=1),
                       parse_term(j["g"], None, min_qubits=1))

    elif node == "TwistTen":
        return TwistTen(read_type(j["a"]), read_type(j["b"]))

    elif node == "AssocTenL":
        return AssocTenL(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    elif node == "AssocTenR":
        return AssocTenR(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    elif node == "TwistPlus":
        return TwistPlus(read_type(j["a"]), read_type(j["b"]))

    elif node == "AssocPlusL":
        return AssocPlusL(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    elif node == "AssocPlusR":
        return AssocPlusR(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    # Distributivity
    elif node == "DistL":
        return DistL(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    elif node == "DistR":
        return DistR(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    # Inverse distributivity
    elif node == "UndistL":
        return UndistL(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    elif node == "UndistR":
        return UndistR(read_type(j["a"]), read_type(j["b"]), read_type(j["c"]))

    # Wire-level identity (n_dist / n_factor coercion)
    elif node == "WireIdentity":
        return WireIdentity(read_type(j["dom"]), read_type(j["cod"]))

    # Wire-level basis-state permutation
    elif node == "TagPerm":
        return TagPerm(tuple(j["perm"]), read_type(j["ty"]))

    # Single-qubit gates
    elif node == "HBool":
        # A Boolean has a specified basis (the two unit summands).
        # Preserve that type even when a child has no ambient type hint.
        return H(0, Plus(Unit(), Unit()))

    elif node == "H":
        return H(j["i"], ty_total)

    elif node == "S":
        return S(j["i"], ty_total)

    elif node == "Sdg":
        return Sdg(j["i"], ty_total)

    elif node == "T":
        return T(j["i"], ty_total)

    elif node == "Tdg":
        return Tdg(j["i"], ty_total)

    elif node == "X":
        return X(j["i"], ty_total)

    elif node == "Y":
        return Y(j["i"], ty_total)

    elif node == "Z":
        return Z(j["i"], ty_total)

    elif node == "Rx":
        return Rx(j["theta"], j["i"], ty_total)

    elif node == "Ry":
        return Ry(j["theta"], j["i"], ty_total)

    elif node == "Rz":
        return Rz(j["theta"], j["i"], ty_total)

    elif node == "Phase":
        return Phase(j["theta"], j["i"], ty_total)

    # Two-qubit gates
    elif node == "CX":
        return CX(j["i"], j["j"], ty_total)

    elif node == "CZ":
        return CZ(j["i"], j["j"], ty_total)

    elif node == "CRz":
        return CRz(j["theta"], j["i"], j["j"], ty_total)

    # Three-qubit gate
    elif node == "CCX":
        return CCX(j["i"], j["j"], j["k"], ty_total)

    # Controlled single-qubit gates (for quantum case expressions)
    elif node == "CH":
        return CH(j["i"], j["j"], ty_total)

    elif node == "CS":
        return CS(j["i"], j["j"], ty_total)

    elif node == "CSdg":
        return CSdg(j["i"], j["j"], ty_total)

    # General multi-controlled gate (for nested cases)
    elif node == "Gate":
        return parse_general_gate(j, ty_total)

    # Higher-order constructs
    elif node == "FunVar":
        return FunVar(j["name"], read_type(j["dom"]), read_type(j["cod"]))

    elif node == "Lam":
        # Re-infer ty_total for body from local content
        body = parse_term(j["body"], None, min_qubits=1)
        # Classify the binding discipline: an elaborator-emitted TLam
        # whose binder never occurs nominally is the Raw layer's
        # POSITIONAL abstraction (the body consumes the binder's wires by
        # position) — a genuinely distinct internal constructor, not a
        # nominal lambda of the paper's calculus.
        from lang.terms import PositionalLam
        from compile.to_pytket import _free_names
        cls = Lam if j["name"] in _free_names(body) else PositionalLam
        return cls(j["name"], read_type(j["dom"]), read_type(j["cod"]),
                   body)

    elif node == "Apply":
        # Re-infer ty_total for each child from local content
        return Apply(parse_term(j["f"], None, min_qubits=1),
                     parse_term(j["arg"], None, min_qubits=1))

    # Bifunctorial action on sums (⊕-Map)
    elif node == "PlusMap":
        ty_left = read_type(j["ty_left"])
        ty_right = read_type(j["ty_right"])
        # Branches operate on payload types, not full sum type
        left = parse_term(j["left"], ty_left)
        right = parse_term(j["right"], ty_right)
        return PlusMap(ty_left, ty_right, left, right)

    # N-ary coherent sum eliminator
    elif node == "NPlusMap":
        summand_types = tuple(read_type(t) for t in j["summand_types"])
        branches = tuple(parse_term(b, st) for b, st in zip(j["branches"], summand_types))
        return NPlusMap(summand_types, branches)

    # Phase-weighted bifunctorial action
    elif node == "PhasedPlusMap":
        theta = j["theta"]
        ty_left = read_type(j["ty_left"])
        ty_right = read_type(j["ty_right"])
        # Branches operate on payload types, not full sum type
        left = parse_term(j["left"], ty_left)
        right = parse_term(j["right"], ty_right)
        return PhasedPlusMap(theta, ty_left, ty_right, left, right)

    # Phase-weighted n-ary control
    elif node == "PhasedControl":
        name = j["name"]
        arity = j["arity"]
        phases = j["phases"]  # List of floats (angles in radians)
        dt_rep = read_type(j["dt_rep"])
        a_ty = read_type(j["a_ty"])
        return PhasedControl(name, arity, phases, dt_rep, a_ty)

    # Pattern-matching case expression from OCaml Linear DSL
    # CaseExpr = Seq(scrut, Case(ty_left, ty_right, left, right))
    elif node == "CaseExpr":
        ty_left = read_type(j["ty_left"])
        ty_right = read_type(j["ty_right"])
        scrut = parse_term(j["scrut"], ty_total)
        # Branches operate on payload types, not full sum type
        left = parse_term(j["left"], ty_left)
        right = parse_term(j["right"], ty_right)
        # Compose: first scrutinee, then case combinator
        case_combinator = Case(ty_left, ty_right, left, right)
        return Seq(scrut, case_combinator)

    # Exponentials of structural involutions
    elif node == "ExpSwap":
        return ExpSwap(j["theta"], j["i"], j["j"], ty_total)

    elif node == "ExpInvolution":
        body = parse_term(j["body"], ty_total)
        return ExpInvolution(j["theta"], body, ty_total)

    # Full source language: Var, Pair, LetPair
    elif node == "Var":
        return Var(j["name"], read_type(j["ty"]))

    elif node == "Pair":
        # Re-infer ty_total for each child from local content
        return Pair(parse_term(j["fst"], None, min_qubits=1),
                    parse_term(j["snd"], None, min_qubits=1))

    elif node == "LetPair":
        ty_x = read_type(j["ty_x"])
        ty_y = read_type(j["ty_y"])
        # Re-infer ty_total for each child from local content
        pair_term = parse_term(j["pair"], None, min_qubits=1)
        body = parse_term(j["body"], None, min_qubits=1)
        return LetPair(j["x"], j["y"], ty_x, ty_y, pair_term, body)

    # Continuation family: the sealed Source operations' lowering. The JSON
    # carries structural types plus terms; typing_/check re-checks the
    # constructor shapes (domain, codomain, first-order P/R and A_i/C), the
    # ground WITNESS itself lives in Source.
    elif node == "CasePar":
        from compile.caseplan import certify_casepar
        casepar = CasePar(read_type(j["scrutinee_ty"]), read_type(j["result_ty"]),
                          parse_term(j["case"], None, min_qubits=1))
        certify_casepar(casepar)
        return casepar

    elif node == "Capture":
        return Capture(read_type(j["p"]), read_type(j["q"]),
                       read_type(j["r"]),
                       parse_term(j["term"], None, min_qubits=1))

    elif node == "HandleFamily":
        providers_json = j["providers"]
        n = len(providers_json)
        if n == 0:
            raise ValueError("HandleFamily: the family is nonempty")
        if not (len(j["a_tys"]) == len(j["b_tys"]) == len(j["k_tys"]) == n):
            raise ValueError(
                f"HandleFamily: {n} providers but "
                f"{len(j['a_tys'])}/{len(j['b_tys'])}/{len(j['k_tys'])} "
                f"A/B/K types")
        a_tys = tuple(read_type(x) for x in j["a_tys"])
        b_tys = tuple(read_type(x) for x in j["b_tys"])
        k_tys = tuple(read_type(x) for x in j["k_tys"])
        # every child in its own local type and wire context (as Apply and
        # LetPair do): a provider's or the client's gate indices never see
        # the family's carrier width
        providers = tuple(parse_term(u, None, min_qubits=1)
                          for u in providers_json)
        client = parse_term(j["client"], None, min_qubits=1)
        return HandleFamily(a_tys, b_tys, k_tys, read_type(j["c_ty"]),
                            providers, client)

    else:
        raise ValueError(f"Unknown term node: {node}")


def perm_to_json(p: TagPerm) -> dict:
    """Convert a TagPerm to JSON."""
    return {
        "n": p.n,
        "new_to_old": p.new_to_old
    }


def is_involution(p: TagPerm) -> bool:
    """Check if p ∘ p = identity."""
    p_squared = compose(p, p)
    id_perm = identity(p.n)
    return p_squared == id_perm


OPTIMIZATION_SCHEMA = "qpl-pytket-output-optimization-v1"


def _optimization_requested(request: dict) -> bool:
    """Version 1 opt-in: no `optimization` key means off.  When present it
    must be exactly {"schema": OPTIMIZATION_SCHEMA}. Optional materialize
    must be a literal JSON boolean. Invalid requests fail
    here, before compilation.  The optimizer is imported only on this
    branch, so the ordinary path never discovers the pass portfolio."""
    if "optimization" not in request:
        return False
    from backends.optimize import OptimizationConfigError
    option = request["optimization"]
    if (not isinstance(option, dict) or set(option.keys()) != {"schema"}
            or option["schema"] != OPTIMIZATION_SCHEMA):
        raise OptimizationConfigError(
            "optimization request must be exactly "
            f"{{\"schema\": \"{OPTIMIZATION_SCHEMA}\"}}; got {option!r}")
    if type(request.get("materialize", False)) is not bool:
        raise OptimizationConfigError(
            "optimization request requires a JSON boolean for "
            f"materialize; got {request.get('materialize')!r}")
    return True


# Delimiters of the optimized-realization block inside `circuit_text`.  The
# begin line starts with OPTIMIZED_BLOCK_BEGIN and ends with the strict
# oracle's verdict; the end line is exactly OPTIMIZED_BLOCK_END.  Both are
# matched textually by artifact/reproduce.sh.
OPTIMIZED_BLOCK_BEGIN = "--- optimized realization (machine-dependent gate choice; "
OPTIMIZED_BLOCK_END = "--- end optimized realization ---"
OPTIMIZED_VERIFIED_PHRASE = "exact-unitary verified on this machine"
# An optimizer-dependent gate COUNT quoted outside the block (a demo's own
# summary line) is wrapped as an inline verified span so the golden check
# treats it like the block: `[[N gates, optimized; <verified phrase>]]`.
GATE_COUNT_SPAN_BEGIN = "[["
GATE_COUNT_SPAN_END = "]]"


def _circuit_text_lines(circuit, perm_list) -> list:
    lines = [f"{circuit.n_qubits} qubits, {circuit.n_gates} gates"]
    for cmd in circuit.get_commands():
        gate_name = cmd.op.type.name
        qubits = [qb.index[0] for qb in cmd.qubits]
        lines.append(f"  {gate_name} q{qubits}")
    lines.append(f"  perm: {perm_list}")
    return lines


def _optimized_block_header(optimized):
    """The begin line of the optimized block, stating what the strict oracle
    actually concluded for the selected circuit -- read from the report's
    verdict record, never asserted as a constant.  None when the winner
    carries no verdict (source fallback): then there is no block."""
    report = optimized.report
    winner = report.winner
    if winner.kind == "transformed":
        verdict = report.attempts[winner.attempt_index].verdict
    elif winner.kind == "scoring_baseline":
        verdict = (report.scoring_baseline.verdict
                   if report.scoring_baseline is not None else None)
    else:
        verdict = None
    if verdict is None:
        return None
    status = (f"{OPTIMIZED_VERIFIED_PHRASE}, {verdict.method}, "
              f"max |dU| = {verdict.max_error:.3e} <= atol {verdict.atol:g}, "
              f"phase included")
    return (f"{OPTIMIZED_BLOCK_BEGIN}{status}; "
            f"portfolio {report.config.portfolio_id}, pytket "
            f"{report.pytket_version}) ---")


def _gate_count_text(selected, optimized) -> str:
    if optimized is None or _optimized_block_header(optimized) is None:
        return str(selected.n_gates)
    return (f"{GATE_COUNT_SPAN_BEGIN}{selected.n_gates} gates, optimized; "
            f"{OPTIMIZED_VERIFIED_PHRASE}{GATE_COUNT_SPAN_END}")


def _optimizer_fallback_note(optimized) -> str:
    """One deterministic line for a winner without a verdict: which fallback,
    and the recorded reason (the oracle budget decision depends only on the
    width and the configuration)."""
    report = optimized.report
    return (f"  optimizer: {report.winner.kind} ({report.status}: "
            f"{report.reason}; exact oracle admitted = "
            f"{report.exact_oracle_admitted}, {optimized.circuit.n_qubits} "
            f"qubits) -- the compiler emission above is the output")


def handle_compile(request: dict) -> dict:
    """Handle a compile request. Optional 'materialize' key (bool, default False).
    Optional 'rewrite' key enables typed operation rewrites.
    'clean_workspace' enables final guarded synthesis with an explicit
    zero-in/zero-out budget. The public permutation remains on the carrier.
    Optional 'include_frames' key (bool, default True) controls whether the
    boundary frames and ports are serialized in the response.
    Optional 'optimization' key (see `_optimization_requested`) runs the opt-in
    post-compilation optimizer on the completed result."""
    try:
        optimize = _optimization_requested(request)
        term = parse_term(request["term"])
        materialize_flag = bool(request.get("materialize", False))
        extra = {}
        if "clean_workspace" in request:
            budget = request["clean_workspace"]
            if type(budget) is not int or budget < 0:
                raise ValueError("clean_workspace must be a nonnegative integer")
            extra["clean_workspace"] = budget
        result = compile(term, materialize=materialize_flag,
                         rewrite=request.get("rewrite", False), **extra)
        selected = result.circuit
        global_phase = result.global_phase
        optimized = None
        if optimize:
            from backends.optimize import optimize_compiled, full_cx_config
            optimized = optimize_compiled(result, config=full_cx_config())
            selected = optimized.circuit
            global_phase = optimized.global_phase
        output = optimized if optimized is not None else result

        resp = {
            "success": True,
            "perm": perm_to_json(output.perm),
            "circuit_size": selected.n_gates,
            # Tracked explicitly: the backend representation may discard it,
            # and framed semantics is compared exactly.
            "global_phase": global_phase,
        }
        if extra:
            resp.update({
                "physical_qubits": selected.n_qubits,
                "work_qubits": list(result.work_qubits),
                "physical_perm": perm_to_json(output.physical_perm),
            })
        if request.get("include_frames", True):
            resp.update({
                # Boundary frames are authoritative; perm is an optimisation.
                "input_frame": (result.input_frame.to_json()
                                if result.input_frame is not None else None),
                "output_frame": (output.output_frame.to_json()
                                 if output.output_frame is not None else None),
                "input_ports": [pt.to_json() for pt in result.input_ports],
                "output_ports": [pt.to_json() for pt in output.output_ports],
            })
        if optimized is not None:
            resp["optimization_report"] = optimized.report.to_json()
        # The gate count as TEXT for a demo's summary line: plain digits when
        # it is deterministic (no optimizer, or the optimizer fell back to the
        # compiler emission), an inline verified span when it depends on the
        # machine-dependent optimized realization.
        resp["gate_count_text"] = _gate_count_text(selected, optimized)

        if request.get("show_gates"):
            perm_list = list((result.physical_perm if extra else result.perm).new_to_old)
            # Two-part text.  The compiler's own emission comes first: it is
            # pass-free and reproducible byte-for-byte, so the demo goldens
            # diff it exactly.  The optimizer's selected circuit follows in a
            # delimited block: pytket's synthesis resolves floating-point
            # ties differently on different CPUs, so two machines can print
            # two different gate realizations of the SAME exact unitary.
            # The block header carries the verdict the strict oracle reached
            # on THIS machine for THIS circuit (artifact/reproduce.sh checks
            # the header, not the bytes, of that block).
            lines = _circuit_text_lines(result.circuit, perm_list)
            if optimized is not None:
                header = _optimized_block_header(optimized)
                if header is None:
                    # No transformed circuit was selected (the exact oracle
                    # is not admitted at this width): the output IS the
                    # compiler emission above, so there is no second
                    # realization to print. Deterministic, hence outside
                    # any block and byte-compared.
                    lines.append(_optimizer_fallback_note(optimized))
                else:
                    lines.append(header)
                    lines.extend(_circuit_text_lines(optimized.circuit,
                                                     optimized.physical_perm.new_to_old))
                    lines.append(OPTIMIZED_BLOCK_END)
            resp["circuit_text"] = "\n".join(lines)

        return resp
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def handle_eq_circ(request: dict) -> dict:
    """Handle a circuit equality request.

    Compiles two terms with materialize=True, extracts unitary matrices,
    and compares them up to global phase: |tr(U1† U2)| / dim ≈ 1.
    """
    import numpy as np

    try:
        term1 = parse_term(request["term1"])
        term2 = parse_term(request["term2"])

        result1 = compile(term1, materialize=True)
        result2 = compile(term2, materialize=True)

        u1 = result1.circuit.get_unitary()
        u2 = result2.circuit.get_unitary()

        if u1.shape != u2.shape:
            return {
                "success": True,
                "equal": False,
                "reason": f"dimension mismatch: {u1.shape} vs {u2.shape}"
            }

        dim = u1.shape[0]
        # U1† U2 — if equal up to global phase, this is e^{iφ} I
        product = np.conj(u1.T) @ u2
        trace = np.trace(product)
        fidelity = abs(trace) / dim

        equal = bool(fidelity > 1.0 - 1e-8)

        return {
            "success": True,
            "equal": equal,
            "fidelity": float(fidelity)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def handle_verify_ctrl_unitary(request: dict) -> dict:
    """Verify a compiled term matches C^k(G) mathematically.

    Input: term (JSON), gate_re/gate_im (2x2 real/imag parts), n_controls
    Builds reference: I_{2^n} with bottom-right 2x2 = gate_re + i*gate_im
    Compares compiled unitary against reference up to global phase.
    """
    import numpy as np

    try:
        term = parse_term(request["term"])
        gate_re = np.array(request["gate_re"])
        gate_im = np.array(request["gate_im"])
        gate = gate_re + 1j * gate_im
        n_controls = request["n_controls"]

        result = compile(term, materialize=True)
        U = result.circuit.get_unitary()

        dim = 2 ** (n_controls + 1)
        ref = np.eye(dim, dtype=complex)
        ref[-2:, -2:] = gate

        product = np.conj(U.T) @ ref
        fidelity = abs(np.trace(product)) / dim
        equal = bool(fidelity > 1.0 - 1e-8)
        return {"success": True, "equal": equal, "fidelity": float(fidelity)}
    except Exception as e:
        return {"success": False, "error": str(e)}


def handle_eq_circ_partial(request: dict) -> dict:
    """Compare circuits via partial trace channel fidelity.

    Compiles term1 (n qubits) and term2 (m qubits, m <= n).
    Treats term1 as defining a quantum channel on m visible wires
    (ancilla initialized to |0⟩, then traced out). Compares this
    channel to the unitary defined by term2 using entanglement fidelity
    via Kraus operators.

    F_e = (1/d²) Σ_a |Tr(V† A_a)|²

    where A_a = ⟨a|_anc U |0⟩_anc are the Kraus operators and V = U_small.
    F_e = 1.0 iff the channel equals V(·)V†.

    visible_wires: list of m wire indices, or "auto" to try all C(n,m).
    """
    import numpy as np
    from itertools import combinations

    def channel_fidelity(U_big, V_small, n, visible_wires):
        """Compute entanglement fidelity between partial-trace channel and V_small.

        Channel: Φ(ρ) = Tr_anc[U(|0⟩⟨0|_anc ⊗ ρ)U†]
        Kraus operators: A_a = ⟨a|_anc U |0⟩_anc
        F_e = (1/d²) Σ_a |Tr(V† A_a)|²
        """
        m = len(visible_wires)
        anc_wires = sorted(w for w in range(n) if w not in visible_wires)
        n_anc = len(anc_wires)
        d_v = 2**m
        d_a = 2**n_anc

        # Reshape U_big into tensor form: [out_0, out_1, ..., out_{n-1}, in_0, ..., in_{n-1}]
        U_tensor = U_big.reshape([2]*n + [2]*n)

        # Reorder axes: (vis_out..., anc_out..., vis_in..., anc_in...)
        out_order = list(visible_wires) + list(anc_wires)
        in_order = [n + w for w in visible_wires] + [n + w for w in anc_wires]
        U_reordered = np.transpose(U_tensor, out_order + in_order)

        # Reshape to (d_v, d_a, d_v, d_a) = (vis_out, anc_out, vis_in, anc_in)
        U_block = U_reordered.reshape(d_v, d_a, d_v, d_a)

        # Kraus operators: A_a[i,j] = U_block[i, a, j, 0]  (anc_in = |0⟩)
        # F_e = (1/d_v²) Σ_a |Tr(V† A_a)|²
        Vdag = V_small.conj().T
        F_e = 0.0
        for a in range(d_a):
            A_a = U_block[:, a, :, 0]  # (d_v, d_v) matrix
            tr_val = np.trace(Vdag @ A_a)
            F_e += abs(tr_val)**2

        F_e /= d_v**2
        return float(F_e)

    try:
        term1 = parse_term(request["term1"])
        term2 = parse_term(request["term2"])
        visible = request.get("visible_wires", "auto")

        # Compile term1 WITHOUT materialization: we want the gate unitary only,
        # not the final permutation SWAPs. SWAPs would mix visible/ancilla wires
        # and destroy the partial trace structure. The perm is recorded as metadata.
        result1 = compile(term1, materialize=False)
        result2 = compile(term2, materialize=True)

        U_big = result1.circuit.get_unitary()
        U_small = result2.circuit.get_unitary()

        n = result1.circuit.n_qubits
        m = result2.circuit.n_qubits
        d_v = 2**m

        if visible == "auto":
            best_fidelity = 0.0
            best_wires = None

            # First try perm-guided visible wires: logical outputs [0..m)
            # mapped through the output perm to physical wire positions.
            # This preserves the qubit ordering (tag/data) from the source term.
            perm_guided = [result1.perm.new_to_old[i] for i in range(m)]
            fidelity = channel_fidelity(U_big, U_small, n, perm_guided)
            if fidelity > best_fidelity:
                best_fidelity = fidelity
                best_wires = perm_guided

            if best_fidelity < 1.0 - 1e-8:
                # Fallback: try all sorted combinations
                from itertools import permutations as wire_perms
                for combo in combinations(range(n), m):
                    for perm_order in wire_perms(combo):
                        wires = list(perm_order)
                        fidelity = channel_fidelity(U_big, U_small, n, wires)
                        if fidelity > best_fidelity:
                            best_fidelity = fidelity
                            best_wires = wires
                            if fidelity > 1.0 - 1e-8:
                                break
                    if best_fidelity > 1.0 - 1e-8:
                        break

            equal = bool(best_fidelity > 1.0 - 1e-8)
            return {
                "success": True,
                "equal": equal,
                "fidelity": best_fidelity,
                "visible_wires": best_wires
            }
        else:
            if len(visible) != m:
                return {"success": False,
                        "error": f"visible_wires has {len(visible)} entries but reference has {m} qubits"}

            fidelity = channel_fidelity(U_big, U_small, n, visible)
            equal = bool(fidelity > 1.0 - 1e-8)
            return {"success": True, "equal": equal, "fidelity": fidelity}

    except Exception as e:
        return {"success": False, "error": str(e)}


def handle_check_involution(request: dict) -> dict:
    """Handle an involution check request.

    With tagged layout model, structural sum operations (like TwistPlus)
    emit X gates for tag flips. These are still considered structural
    because X·X = I, so the tag flips cancel when composed.

    We check:
    1. Only X gates allowed (tag flips from sum operations)
    2. Permutation is involutive (p ∘ p = identity)
    """
    try:
        term = parse_term(request["term"])
        result = compile(term, materialize=False)

        # Check that only X gates are present (tag flips are OK)
        for cmd in result.circuit.get_commands():
            if cmd.op.type.name != 'X':
                return {
                    "success": False,
                    "error": f"Term is not structural (contains {cmd.op.type.name} gate)"
                }

        # Check involution
        is_invol = is_involution(result.perm)

        return {
            "success": True,
            "is_involution": is_invol,
            "perm": perm_to_json(result.perm)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def main():
    """Main entry point."""
    # Read JSON from stdin
    input_data = sys.stdin.read()

    try:
        request = json.loads(input_data)
    except json.JSONDecodeError as e:
        print(json.dumps({"success": False, "error": f"Invalid JSON: {e}"}))
        sys.exit(1)

    req_type = request.get("type", "compile")

    if req_type == "compile":
        response = handle_compile(request)
    elif req_type == "check_involution":
        response = handle_check_involution(request)
    elif req_type == "eq_circ":
        response = handle_eq_circ(request)
    elif req_type == "verify_ctrl_unitary":
        response = handle_verify_ctrl_unitary(request)
    elif req_type == "eq_circ_partial":
        response = handle_eq_circ_partial(request)
    else:
        response = {"success": False, "error": f"Unknown request type: {req_type}"}

    print(json.dumps(response))


if __name__ == "__main__":
    main()
