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

import math
from lang.analysis import facts, remember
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


def width(ty: Ty) -> int:
    """Number of physical wires represented by ty.

    For Plus types with n leaf summands, uses flat log-tag encoding:
      ceil(log2(n)) tag qubits + max(width(Aᵢ)) shared payload.
    Layout: [tag_bits | shared_payload]
    Note: summands may themselves contain Plus, which get their own tags.
    Unit type has width 0.

    For Arrow types: width(A ⊸ B) = width(A) + width(B).
    A function is represented as its argument slot + result slot.
    """
    if isinstance(ty, Unit):
        return 0
    if isinstance(ty, Q):
        return 1
    # A type's physical span depends only on its immutable shape.
    table = facts(width)
    if table is not None:
        found = table.get(id(ty))
        if found is not None:
            return found[1]
    if isinstance(ty, Ten):
        # Inferred contexts can be long left- or right-associated words.
        # Walk the tensor spine without consuming a Python stack frame
        # per wire. Cache subtree spans when an analysis scope is active.
        pending = [(ty, False)]
        spans = []
        while pending:
            node, combine = pending.pop()
            if not isinstance(node, Ten):
                spans.append(width(node))
            elif combine:
                value = spans.pop() + spans.pop()
                spans.append(value)
                if table is not None:
                    remember(table, id(node), (node, value))
            elif table is not None and id(node) in table:
                spans.append(table[id(node)][1])
            else:
                pending.extend(((node, True), (node.right, False), (node.left, False)))
        return spans[0]
    elif isinstance(ty, Plus):
        leaves = flatten_plus(ty)
        span = (len(leaves) - 1).bit_length() + max(map(width, leaves))
    elif isinstance(ty, Dual):
        span = width(ty.ty)
    elif isinstance(ty, Arrow):
        span = width(ty.dom) + width(ty.cod)
    else:
        raise TypeError(f"Unknown Ty node: {ty!r}")
    if table is not None:
        remember(table, id(ty), (ty, span))
    return span


def tag_width(ty: Ty) -> int:
    """Number of tag qubits for a Plus type.

    For n leaf summands: ceil(log2(n)).
    For n=1: 0 (degenerate, no tag needed).
    For non-Plus types: 0.
    """
    if isinstance(ty, Plus):
        n = len(flatten_plus(ty))
        if n <= 1:
            return 0
        return math.ceil(math.log2(n))
    if isinstance(ty, Dual):
        return tag_width(ty.ty)
    if isinstance(ty, Arrow):
        return tag_width(ty.dom) + tag_width(ty.cod)
    return 0


def payload_width(ty: Ty) -> int:
    """Width of the shared payload register for a Plus type.

    For n summands: max(width(Aᵢ)).
    For non-Plus types: same as width.
    """
    if isinstance(ty, Plus):
        summands = flatten_plus(ty)
        if not summands:
            return 0
        return max(width(s) for s in summands)
    if isinstance(ty, Dual):
        return payload_width(ty.ty)
    if isinstance(ty, Arrow):
        return payload_width(ty.dom) + payload_width(ty.cod)
    return width(ty)


def data_width(ty: Ty) -> int:
    """Number of data wires (excluding tag qubits) for ty.

    For Plus types, this is the shared payload width.
    Useful for computing data-only permutations.
    Unit type has data_width 0.
    """
    if isinstance(ty, Unit):
        return 0
    if isinstance(ty, Q):
        return 1
    if isinstance(ty, Ten):
        return data_width(ty.left) + data_width(ty.right)
    if isinstance(ty, Plus):
        return payload_width(ty)
    if isinstance(ty, Dual):
        return data_width(ty.ty)
    if isinstance(ty, Arrow):
        return data_width(ty.dom) + data_width(ty.cod)
    raise TypeError(f"Unknown Ty node: {ty!r}")


def tag_count(ty: Ty) -> int:
    """Number of tag qubits in ty.

    For Plus types: ceil(log2(n)) where n is number of leaf summands.
    For Tensor types: sum of tag counts of children.
    """
    if isinstance(ty, Unit):
        return 0
    if isinstance(ty, Q):
        return 0
    if isinstance(ty, Ten):
        return tag_count(ty.left) + tag_count(ty.right)
    if isinstance(ty, Plus):
        return tag_width(ty)
    if isinstance(ty, Dual):
        return tag_count(ty.ty)
    if isinstance(ty, Arrow):
        return tag_count(ty.dom) + tag_count(ty.cod)
    raise TypeError(f"Unknown Ty node: {ty!r}")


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


def flatten_tensor(ty: Ty) -> List[Ty]:
    """Flatten a tensor tree into a left-to-right list of factors.

    Unit types are included in the list (they contribute width 0).
    """
    if isinstance(ty, Ten):
        return flatten_tensor(ty.left) + flatten_tensor(ty.right)
    return [ty]


def flatten_plus(ty: Ty) -> List[Ty]:
    """Flatten a plus tree into a left-to-right list of summands.

    Unit types are included in the list (they contribute width 0).
    """
    if isinstance(ty, Plus):
        return flatten_plus(ty.left) + flatten_plus(ty.right)
    return [ty]


def build_plus_tree(types: List[Ty]) -> Ty:
    """Build a balanced binary Plus tree from a flat list of summand types.

    build_plus_tree([A, B, C, D]) == Plus(Plus(A, B), Plus(C, D))
    Invariant: flatten_plus(build_plus_tree(ts)) == ts
    """
    if len(types) == 1:
        return types[0]
    mid = len(types) // 2
    return Plus(build_plus_tree(types[:mid]), build_plus_tree(types[mid:]))
