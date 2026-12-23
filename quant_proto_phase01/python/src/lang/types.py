# src/lang/types.py
"""Shape-tree types for the prototype language.

Purpose
-------
We represent wire bundles using a *shape tree* built from two monoidals:
  - Tensor  (⊗): parallel composition of bundles
  - Plus    (⊕): tagged sum with shared payload

Option B: Flat Log-Tag Sum Layout
----------------------------------
For an n-ary sum A₁ ⊕ A₂ ⊕ ... ⊕ Aₙ (represented as nested binary Plus),
the wire layout uses a **flat log-sized tag register + shared payload**:

  ⟦A₁ ⊕ ... ⊕ Aₙ⟧ = Q^{⊗k} ⊗ W
  k = ceil(log2(n))
  |W| = max_i(width(Aᵢ))

Layout: [tag₀ | tag₁ | ... | tag_{k-1} | payload₀ | ... | payload_{W-1}]

The k-qubit tag register stores an index i ∈ {0,...,n-1} selecting a summand.
W is a shared payload register; unused payload wires are always |0⟩.
Tag values ≥ n are unreachable and must never be produced.

Structural operations on sums compile to symbolic tag permutations
(tracked in TaggedPerm) and are lowered to gates only at emission time.

Stability
---------
Other modules may assume:
  - width(Ty) returns the number of physical wires represented by the type
  - Ty objects are immutable and comparable by structural equality
"""

from __future__ import annotations

from lang.analysis import facts, fold_nodes
from dataclasses import dataclass
from typing import List, Union


@dataclass(frozen=True, slots=True)
class Unit:
    """Unit type I, with width 0 (no wires).

    Used to represent trivial payloads in sum types.
    Example: Bit = Unit + Unit has width 1 (just the tag qubit).
    """
    def __str__(self) -> str:
        return "I"


@dataclass(frozen=True, slots=True)
class Q:
    """Atomic wire type (a single qubit wire)."""
    def __str__(self) -> str:
        return "Q"


@dataclass(frozen=True, slots=True)
class Ten:
    """Tensor node: left ⊗ right."""
    left: "Ty"
    right: "Ty"

    def __str__(self) -> str:
        return f"({self.left} ⊗ {self.right})"


@dataclass(frozen=True, slots=True)
class Plus:
    """Sum node: left ⊕ right (structural only in Phases 0–1)."""
    left: "Ty"
    right: "Ty"

    def __str__(self) -> str:
        return f"({self.left} ⊕ {self.right})"


@dataclass(frozen=True, slots=True)
class Dual:
    """Dual type A* (the dual of A).

    In a compact-closed category, A* is the dual object.
    For our self-dual types, A* = A physically (same width),
    but we track Dual explicitly for documentation, debugging,
    and to distinguish input/output boundaries in function types.

    The key identity: A ⊸ B ≡ A* ⊗ B.
    """
    ty: "Ty"

    def __str__(self) -> str:
        return f"{self.ty}*"


@dataclass(frozen=True, slots=True)
class Arrow:
    """Linear function type A ⊸ B (lollipop).

    Wire layout: ⟦A ⊸ B⟧ = ⟦A⟧ ∥ ⟦B⟧
    So: width(A ⊸ B) = width(A) + width(B)

    Interpretation: A function value is a circuit fragment boundary
    exposing its argument slot (A wires) and result slot (B wires).
    Calling a function is boundary splicing.

    This is the key design choice that makes abstract QSwitch definable
    as a term without explicit wire selection.

    Examples:
        Q ⊸ Q has width 2 (1 argument wire + 1 result wire)
        (Q ⊗ Q) ⊸ Q has width 3 (2 argument wires + 1 result wire)
        (Q ⊸ Q) ⊸ Q has width 3 (2 function wires + 1 result wire)
    """
    dom: "Ty"  # A (argument type)
    cod: "Ty"  # B (result type)

    def __str__(self) -> str:
        return f"({self.dom} ⊸ {self.cod})"


Ty = Union[Unit, Q, Ten, Plus, Dual, Arrow]

# Alias for documentation: I is the traditional name for the unit type
I = Unit


@dataclass(frozen=True, slots=True)
class _Shape:
    span: int
    tags: int
    payload: int
    data: int
    all_tags: int
    arrow: bool
    # Count and maximum payload of a connected sum, before rounding.
    summands: int = 1
    largest: int = 0


_ZERO = _Shape(0, 0, 0, 0, 0, False)
_BIT = _Shape(1, 0, 1, 1, 0, False)


def _children(ty):
    if isinstance(ty, (Ten, Plus)):
        return ty.left, ty.right
    if isinstance(ty, Arrow):
        return ty.dom, ty.cod
    if isinstance(ty, Dual):
        return (ty.ty,)
    return ()


def _intern(ty, parts):
    # Every type node in this language is completely determined by its
    # constructor and its ordered children. The number is local to the scope.
    table = facts(type_key)
    key = (type(ty), parts)
    return table.setdefault(key, len(table))


def type_key(ty):
    """A structural key local to an active analysis_scope."""
    if facts(type_key) is None:
        raise RuntimeError("type keys are scoped to one compilation")
    return fold_nodes(ty, _children, _intern)


def _dimension(ty, parts):
    if isinstance(ty, Unit):
        return 1
    if isinstance(ty, Q):
        return 2
    if isinstance(ty, Dual):
        return parts[0]
    if isinstance(ty, Plus):
        return parts[0] + parts[1]
    if isinstance(ty, (Ten, Arrow)):
        return parts[0] * parts[1]
    raise TypeError(f"semantic_dim: unsupported {ty!r}")


def semantic_dim(ty):
    """Exact basis cardinality. Keep big integers out of width-only queries."""
    return fold_nodes(ty, _children, _dimension)


def _measure(ty, parts):
    if isinstance(ty, Unit):
        return _ZERO
    if isinstance(ty, Q):
        return _BIT
    if isinstance(ty, Dual):
        # The dual has its operand's metrics, but interrupts a flat sum.
        p, = parts
        return _Shape(p.span, p.tags, p.payload, p.data, p.all_tags, p.arrow)
    if not parts:
        raise TypeError(f"Unknown Ty node: {ty!r}")
    l, r = parts
    if isinstance(ty, Plus):
        n = l.summands + r.summands
        k = (n - 1).bit_length()
        payload = max(l.largest if l.summands > 1 else l.span,
                      r.largest if r.summands > 1 else r.span)
        return _Shape(k + payload, k, payload, payload, k, l.arrow or r.arrow,
                      n, payload)
    span = l.span + r.span
    arrow = isinstance(ty, Arrow)
    return _Shape(span, l.tags + r.tags if arrow else 0,
                  l.payload + r.payload if arrow else span, l.data + r.data,
                  l.all_tags + r.all_tags, arrow or l.arrow or r.arrow)


def _shape(ty):
    if isinstance(ty, Q):
        return _BIT
    if isinstance(ty, Unit):
        return _ZERO
    return fold_nodes(ty, _children, _measure)


def width(ty: Ty) -> int:
    """Physical span. A maximal sum shares a payload behind one flat tag."""
    return _shape(ty).span


def has_arrow(ty: Ty) -> bool:
    return _shape(ty).arrow


def tag_width(ty: Ty) -> int:
    return _shape(ty).tags


def payload_width(ty: Ty) -> int:
    return _shape(ty).payload


def data_width(ty: Ty) -> int:
    return _shape(ty).data


def tag_count(ty: Ty) -> int:
    return _shape(ty).all_tags


def dual(ty: Ty) -> Ty:
    """Construct the dual type A*.

    Involutive: dual(dual(A)) = A.
    """
    if isinstance(ty, Dual):
        return ty.ty
    return Dual(ty)


def pretty(ty: Ty) -> str:
    """Pretty string for errors and logs."""
    return str(ty)


def _leaves(ty, branch):
    # Materialize only when a caller really needs the ordered leaves.
    stack, result = [ty], []
    while stack:
        item = stack.pop()
        if isinstance(item, branch):
            stack.extend((item.right, item.left))
        else:
            result.append(item)
    return result


def flatten_tensor(ty: Ty) -> List[Ty]:
    return _leaves(ty, Ten)


def flatten_plus(ty: Ty) -> List[Ty]:
    return _leaves(ty, Plus)


def build_plus_tree(types: List[Ty]) -> Ty:
    """Build a balanced binary Plus tree from a flat list of summand types.

    build_plus_tree([A, B, C, D]) == Plus(Plus(A, B), Plus(C, D))
    Invariant: flatten_plus(build_plus_tree(ts)) == ts
    """
    if len(types) == 1:
        return types[0]
    mid = len(types) // 2
    return Plus(build_plus_tree(types[:mid]), build_plus_tree(types[mid:]))
