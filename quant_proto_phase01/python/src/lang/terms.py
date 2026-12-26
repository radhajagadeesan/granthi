# src/lang/terms.py
"""AST for the prototype source language.

Design goal
-----------
Keep the AST *self-describing*: structural isomorphisms (twist/assoc/dist) carry
their intended type parameters so that typechecking is simple and errors are
readable.

Phases 0–1
----------
- Structural isos for both ⊗ and ⊕, plus distributivity maps.
- Gates are first-order and typed by a whole-program "ambient" type ty_total.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from lang.types import Ty, Ten, Plus, Q, Dual, Arrow, Unit


def _contains_arrow(ty: Ty) -> bool:
    """True if ty tree contains any Arrow node."""
    if isinstance(ty, Arrow):
        return True
    if isinstance(ty, (Ten, Plus)):
        return _contains_arrow(ty.left) or _contains_arrow(ty.right)
    if isinstance(ty, Dual):
        return _contains_arrow(ty.ty)
    return False


@dataclass(frozen=True, slots=True)
class Id:
    ty: Ty


@dataclass(frozen=True, slots=True)
class Inverse:
    """The inverse of a closed first-order operation, with exchanged faces."""

    body: "Term"


@dataclass(frozen=True, slots=True)
class RepresentationScope:
    """Conjugate a closed body by a closed representation change."""

    forward: "Term"
    body: "Term"


@dataclass(frozen=True, slots=True)
class GlobalPhase:
    """Scalar phase z = e^{iθ} applied uniformly: z · I on ty.

    Semantic action: multiplies every amplitude by z. NOT a per-wire
    relative phase (Rz/U1); those are the gate-level primitives Phase / Rz.

    Standalone compilation: emit via pytket's `circ.add_phase(θ / π)`,
    which tracks the scalar in the circuit's global-phase metadata and is
    respected by `get_unitary()`. Inside controlled contexts (branch of
    PlusMap / Case / PhasedPlusMap / etc.), the branch's accumulated
    `.phase` must be extracted after sub-compile and promoted to an
    exact-tag relative phase on the tag qubits, otherwise the scalar
    becomes an observable relative branch phase that is silently dropped.
    """
    theta: float
    ty: Ty


class Seq:
    """Sequential composition of terms.

    Can be constructed with 2 or more terms:
        Seq(f, g)        # two terms
        Seq(f, g, h)     # three terms -> Seq(f, Seq(g, h))
        Seq(f, g, h, i)  # four terms  -> Seq(f, Seq(g, Seq(h, i)))
    """
    __slots__ = ('f', 'g', '_case_plan')

    def __init__(self, f: "Term", g: "Term", *rest: "Term"):
        if rest:
            # Variadic: Seq(a, b, c, ...) -> Seq(a, Seq(b, c, ...))
            # Construct the same right spine without slicing the tail per node.
            tail = rest[-1]
            for i in range(len(rest)-2, -1, -1):
                tail = Seq(rest[i], tail)
            g = Seq(g, tail)
        object.__setattr__(self, 'f', f)
        object.__setattr__(self, 'g', g)

    def __setattr__(self, name, value):
        raise AttributeError("Seq is immutable")

    def __hash__(self):
        return hash((self.f, self.g))

    def __eq__(self, other):
        if not isinstance(other, Seq):
            return NotImplemented
        return self.f == other.f and self.g == other.g

    def __repr__(self):
        return f"Seq({self.f!r}, {self.g!r})"


def balanced_seq(legs):
    """Compose a nonempty sequence in order with logarithmic syntax depth.

    Use for generated spines. Rebuilding as a right fold can exhaust the
    Python call stack in later structural passes even on balanced input.
    """
    def build(lo, hi):
        if hi == lo + 1:
            return legs[lo]
        mid = (lo + hi) // 2
        return Seq(build(lo, mid), build(mid, hi))

    if not legs:
        raise ValueError("expected a nonempty sequence of operations")
    return build(0, len(legs))


@dataclass(frozen=True, slots=True)
class TenTerm:
    """Parallel composition of terms: f ⊗ g."""
    f: "Term"
    g: "Term"


# -- Structural isos for tensor (⊗)

@dataclass(frozen=True, slots=True)
class TwistTen:
    """twist⊗_{a,b} : a⊗b -> b⊗a"""
    a: Ty
    b: Ty


@dataclass(frozen=True, slots=True)
class AssocTenL:
    """assoc⊗_L : (a⊗b)⊗c -> a⊗(b⊗c)"""
    a: Ty
    b: Ty
    c: Ty


@dataclass(frozen=True, slots=True)
class AssocTenR:
    """assoc⊗_R : a⊗(b⊗c) -> (a⊗b)⊗c"""
    a: Ty
    b: Ty
    c: Ty


# -- Structural isos for sum (⊕) (structural only in Phases 0–1)

@dataclass(frozen=True, slots=True)
class TwistPlus:
    """twist⊕_{a,b} : a⊕b -> b⊕a"""
    a: Ty
    b: Ty


@dataclass(frozen=True, slots=True)
class AssocPlusL:
    """assoc⊕_L : (a⊕b)⊕c -> a⊕(b⊕c)"""
    a: Ty
    b: Ty
    c: Ty


@dataclass(frozen=True, slots=True)
class AssocPlusR:
    """assoc⊕_R : a⊕(b⊕c) -> (a⊕b)⊕c"""
    a: Ty
    b: Ty
    c: Ty


# -- Distributivity (structural only in Phases 0–1)

@dataclass(frozen=True, slots=True)
class DistL:
    """dist_L : (a⊕b)⊗c -> (a⊗c) ⊕ (b⊗c)"""
    a: Ty
    b: Ty
    c: Ty


@dataclass(frozen=True, slots=True)
class DistR:
    """dist_R : a⊗(b⊕c) -> (a⊗b) ⊕ (a⊗c)"""
    a: Ty
    b: Ty
    c: Ty


# -- Inverse distributivity (structural only in Phases 0–1)

@dataclass(frozen=True, slots=True)
class UndistL:
    """undist_L : (a⊗c) ⊕ (b⊗c) -> (a⊕b)⊗c (inverse of DistL)"""
    a: Ty
    b: Ty
    c: Ty


@dataclass(frozen=True, slots=True)
class UndistR:
    """undist_R : (a⊗b) ⊕ (a⊗c) -> a⊗(b⊕c) (inverse of DistR)"""
    a: Ty
    b: Ty
    c: Ty


# -- Feedback (Phase 3 GOI)

@dataclass(frozen=True, slots=True)
class WireIdentity:
    """Wire-level identity between two types of equal width.

    Used for type coercions where the wire encoding is identical but the
    Granthi type-level interpretation differs — specifically, the n-ary
    distributivity primitives [n_dist] and [n_factor] which convert between
        Z_n ⊗ A  and  ⊕^n (b ⊗ A)
    at the type level. Both forms have the same flat n-ary wire encoding
    (log_n tag bits + width(A) payload), so the morphism is identity at the
    wire level. Compiles to zero gates.
    """
    dom: Ty
    cod: Ty


@dataclass(frozen=True, slots=True)
class TagPerm:
    """Wire-level basis-state permutation on a fixed-width type.

    Maps basis state |i⟩ to |perm[i]⟩ for i < n, identity on unused states.
    Used as a general primitive for permutation morphisms on tagged sum
    types (e.g., group operations like Z_n's neg/shift). Compiles via
    pytket's ToffoliBox.

    The width of [ty] determines the number of qubits (k = width(ty)),
    and perm must be a length-n tuple where n ≤ 2^k.
    """
    perm: tuple
    ty: Ty


@dataclass(frozen=True, slots=True)
class Feedback:
    """Feedback_k(body) : explicit GOI feedback operator.

    If body : (A ⊗ X) → (B ⊗ X) with width(X) = k,
    then Feedback_k(body) : A → B.

    This is the ONLY construct that may introduce cycles.
    Feedback is explicit and fenced—no implicit GOI elsewhere.
    """
    k: int           # number of loop wires
    body: "Term"     # the body term


# -- Gate terms (Phase 0 minimal + Phase 4C extensions)

@dataclass(frozen=True, slots=True)
class H:
    """Hadamard gate on wire i.

    Defaults: i=0, ty_total=Ten(Q(), Q()) for 2-qubit context.
    """
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class S:
    """S (phase) gate on wire i.

    Defaults: i=0, ty_total=Ten(Q(), Q()) for 2-qubit context.
    """
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CX:
    """Controlled-X gate with control i and target j.

    Defaults: i=0, j=1, ty_total=Ten(Q(), Q()) for standard 2-qubit context.
    """
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


# -- Phase 4C: Additional fixed gates

@dataclass(frozen=True, slots=True)
class X:
    """Pauli-X gate on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Y:
    """Pauli-Y gate on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Z:
    """Pauli-Z gate on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class T:
    """T gate (π/4 phase) on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Tdg:
    """T-dagger gate (inverse of T) on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Sdg:
    """S-dagger gate (inverse of S) on wire i."""
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CZ:
    """Controlled-Z gate with control i and target j."""
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CH:
    """Controlled-Hadamard gate with control i and target j.

    Used for quantum control in case expressions on sum types.
    """
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CS:
    """Controlled-S gate with control i and target j.

    Used for quantum control in case expressions on sum types.
    """
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CSdg:
    """Controlled-S-dagger gate with control i and target j."""
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CCX:
    """Toffoli (CCX) gate with controls i, j and target k."""
    i: int = 0
    j: int = 1
    k: int = 2
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Ten(Q(), Q()), Q()))


@dataclass(frozen=True, slots=True)
class CSWAP:
    """Fredkin (CSWAP) gate with control c and targets i, j.

    Swaps qubits i and j when control c is |1⟩.
    This is Ctrl(SWAP) - the controlled version of SWAP.
    """
    c: int = 0
    i: int = 1
    j: int = 2
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Ten(Q(), Q()), Q()))


# -- Phase 4C: Parameterized gates

@dataclass(frozen=True, slots=True)
class Rz:
    """Rz(θ) rotation around Z-axis on wire i.

    θ is in radians.
    """
    theta: float
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Rx:
    """Rx(θ) rotation around X-axis on wire i.

    θ is in radians.
    """
    theta: float
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Ry:
    """Ry(θ) rotation around Y-axis on wire i.

    θ is in radians.
    """
    theta: float
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class Phase:
    """Global phase gate e^{iφ} on wire i.

    φ is in radians. This applies a phase rotation.
    """
    phi: float
    i: int = 0
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class CRz:
    """Controlled-Rz(θ) with control i and target j.

    θ is in radians.
    """
    theta: float
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


# -- Compact-closed structure (cups and caps)

@dataclass(frozen=True, slots=True)
class Cup:
    """Cup (unit introduction): η_A : I → A ⊗ A*.

    Creates a pair of wires: one for A, one for its dual A*.
    Pure wiring — emits zero gates.

    Since all our types are self-dual (A* = A physically),
    this allocates 2·width(A) wires.
    """
    ty: Ty  # A


@dataclass(frozen=True, slots=True)
class Cap:
    """Cap (counit / evaluation): ε_A : A* ⊗ A → I.

    Connects dual wires to their matching wires (wire identification).
    Pure wiring — emits zero gates.

    Since all our types are self-dual (A* = A physically),
    this consumes 2·width(A) wires.
    """
    ty: Ty  # A


# -- Higher-order constructs (compiled via cup/cap wiring)

@dataclass(frozen=True, slots=True)
class FunVar:
    """Function variable: x : A → B.

    Represents a wire bundle of width(A) + width(B).
    A function A → B is physically A* ⊗ B ≡ A ⊗ B wires.
    """
    name: str
    dom: Ty  # A
    cod: Ty  # B


@dataclass(frozen=True, slots=True)
class Lam:
    """Lambda abstraction: λx:A→B. body — NOMINAL, the paper's linear
    calculus: the binder is used by name (Var/FunVar occurrence), exactly
    once per additive alternative, and application is a beta_lolli redex
    at the normalization seam.

    Compiled via cup: creates A⊗B wires for the function variable x,
    then compiles body which uses those wires.
    """
    name: str
    dom: Ty  # A (domain of x)
    cod: Ty  # B (codomain of x)
    body: "Term"


class PositionalLam(Lam):
    """INTERNAL backend abstraction with the Raw/oterm layer's POSITIONAL
    binding discipline: the body consumes the binder's wires by position
    and never names it. This is a genuinely separate constructor with its
    own rule — it is NOT a lambda of the nominal calculus, its
    application is NOT a beta_lolli redex, and it compiles through the
    wire-level Apply path. The bridge classifies elaborator-emitted
    TLam nodes whose binder never occurs nominally as PositionalLam;
    hand-built nominal Lam terms whose binder is unused are ill-typed
    and are rejected at the normalization seam, never silently
    contracted."""
    __slots__ = ()


@dataclass(frozen=True, slots=True)
class Apply:
    """Function application: f arg.

    Compiled via cap: connects function's domain wires to argument wires.
    Pure wiring — the cap identifies dual wires.
    """
    f: "Term"
    arg: "Term"


# -- Exponentials of structural involutions

@dataclass(frozen=True, slots=True)
class ExpSwap:
    """Exponential of SWAP on wires i and j: exp(iθ · SWAP).

    This is the atomic building block for exponentials of structural involutions.
    Any involutive permutation π decomposes into disjoint transpositions,
    and exp(iθ · π) = ∏ₖ exp(iθ · SWAP(aₖ,bₖ)) for each transposition (aₖ,bₖ).

    The unitary is: exp(iθ · SWAP) = cos(θ)·I + i·sin(θ)·SWAP
    """
    theta: float
    i: int = 0
    j: int = 1
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))


@dataclass(frozen=True, slots=True)
class ExpInvolution:
    """Exponential of a structural involution: exp(iθP).

    A structural certificate supports synthesis as a basis change and
    sign phase. Small carriers also admit direct matrix synthesis.
    Both implement exp(iθ · P) = cos(θ)·I + i·sin(θ)·P.
    """
    theta: float
    body: "Term"  # The involution P
    ty_total: Ty = None  # type: ignore

    def __post_init__(self):
        if self.ty_total is None:
            object.__setattr__(self, 'ty_total', Ten(Q(), Q()))
        if _contains_arrow(self.ty_total):
            raise ValueError(
                f"ExpInvolution body type must be first-order (no Arrow "
                f"constructors); got ty_total={self.ty_total!r}"
            )


# -- Tensor introduction and elimination (for full source language)

@dataclass(frozen=True, slots=True)
class Pair:
    """Tensor introduction (pairing): t ⊗ u.

    Given t : A and u : B (with disjoint contexts), produces (t, u) : A ⊗ B.

    This is the term-level pairing operator, distinct from TenTerm which is
    parallel composition of morphisms. Pair is for building values, while
    TenTerm is for combining circuits.
    """
    fst: "Term"  # t : A
    snd: "Term"  # u : B


@dataclass(frozen=True, slots=True)
class LetPair:
    """Tensor elimination (destructuring): let (x, y) = t in u.

    Given t : A ⊗ B with x : A and y : B bound in u : C,
    produces a term of type C.

    This binds x to the first width(A) wires and y to the next width(B) wires
    of t's output. The body u can then refer to x and y as contiguous wire
    bundles in the environment.

    Compilation:
    1. Compile t to get circuit Ct : ⟦Γ1⟧ → ⟦A⟧||⟦B⟧
    2. Extend environment: x ↦ prefix of t's output, y ↦ suffix
    3. Compile u with extended environment
    4. Wire: connect Ct's outputs to corresponding x,y input wires of Cu
    """
    x: str       # first variable name
    y: str       # second variable name
    ty_x: Ty     # type of x (A)
    ty_y: Ty     # type of y (B)
    pair: "Term" # the pair term t : A ⊗ B
    body: "Term" # the body u : C (with x, y in scope)


@dataclass(frozen=True, slots=True)
class Capture:
    """Capture  d_{P,Q,R} : ((P ⊸ Q) ⊸ R) → P ⊗ (Q ⊸ R).   INTERNAL IR node.

    Reached only through the sealed Source operation, which supplies the
    ground witnesses for P and R; `typing_.check` re-checks the constructor
    (codomain shape, first-order P and R) but a first-order type is a
    NECESSARY condition, not the witness. Q is any supported type.

    Semantics (paper, appD): `p` is the argument the captured computation
    hands to its hole, `k` the rest of that computation with the hole's
    answer as its parameter. Capture itself adds no gate: it is a statement
    about which wire ends are connected. The emitter realizes it with a
    RETAINED FRAGMENT -- the captured computation compiled once with its
    hole abstract and kept as a gate graph over identified wire lines whose
    open ports (the hole's answer, the result) are connected later by the
    consumer; gates are emitted onto the main register only once every line
    they touch is connected, so a consumer's computation lands BETWEEN the
    fragment's upstream and downstream gates when the data flow says so.
    A neutral captured computation (a variable) has an empty fragment and
    the capture is a retyping of its bundle. Ground restrictions are the
    paper's (secK/appD): a higher-order result R has no strategy.
    """
    p: Ty       # P (ground)
    q: Ty       # Q (any supported type)
    r: Ty       # R (ground)
    term: "Term"  # the captured computation a : Γ → ((P ⊸ Q) ⊸ R)


@dataclass(frozen=True, slots=True)
class CasePar:
    """Sealed forwarding case, returned as (B -o I) -o A."""
    scrutinee_ty: Ty
    result_ty: Ty
    case: "Term"


@dataclass(frozen=True, slots=True)
class HandleFamily:
    """e_n : (⊗ᵢ (Aᵢ ⊸ (Bᵢ ⊗ Kᵢ))) ⊗ ((⊗ᵢ (Aᵢ ⊸ Bᵢ)) ⊸ C) → C ⊗ (⊗ᵢ Kᵢ).
    INTERNAL IR node; the sealed Source `let%handle fᵢ = uᵢ and ... in body`
    elaborates to it and supplies the ground witnesses for the Aᵢ and C.

    `providers[i]` is uᵢ : Γᵢ → Aᵢ ⊸ (Bᵢ ⊗ Kᵢ); `client` is Δ → Ftree ⊸ C
    where Ftree is the LEFT-associated tensor of the ordinary interfaces
    Fᵢ = Aᵢ ⊸ Bᵢ and the result's extras Ktree is the left-associated tensor
    of the Kᵢ, in provider order (the handoff's `Both` fold). The client's
    call order never reorders the extras: Kᵢ pairs with provider i.

    Each call fᵢ a inside the client runs provider i on a, continues the
    client with bᵢ and exports kᵢ; an interface the client uses as a VALUE
    (passes on, returns) is materialized as the provider's own [Aᵢ | Bᵢ]
    carrier with kᵢ exported. A higher-order Kᵢ is retained as a fragment
    (see Capture) so a later application reaches its computation.
    """
    a_tys: tuple          # Aᵢ (ground)
    b_tys: tuple          # Bᵢ (any supported type)
    k_tys: tuple          # Kᵢ (any supported type)
    c_ty: Ty              # C (ground)
    providers: tuple      # uᵢ : Γᵢ → Aᵢ ⊸ (Bᵢ ⊗ Kᵢ)
    client: "Term"        # Δ → (⊗ᵢ (Aᵢ ⊸ Bᵢ)) ⊸ C


def left_tensor(tys) -> Ty:
    """((t₁ ⊗ t₂) ⊗ t₃) ⊗ ... -- the one tree association the continuation
    family uses for providers, interfaces and extras alike."""
    tys = list(tys)
    if not tys:
        raise ValueError("left_tensor of an empty family")
    acc = tys[0]
    for ty in tys[1:]:
        acc = Ten(acc, ty)
    return acc


@dataclass(frozen=True, slots=True)
class Var:
    """Variable reference: x.

    Represents a reference to a bound variable. During compilation, this
    becomes identity wiring on the variable's wire range (from the environment).
    """
    name: str
    ty: Ty  # The type of the variable


@dataclass(frozen=True, slots=True)
class Freeze(Var):
    """INTERNAL: the retained value bound to `name` leaves a coherent
    alternative as a DEFERRED value: its live context lines (typed `ty`, in
    captured order) are presented as data at this occurrence and its pending
    commands and ports are recorded under `leaf` for the enclosing block to
    re-host on the common boundary. Types as (Unit, ty). Built by the
    backend only."""
    leaf: str = ""


@dataclass(frozen=True, slots=True)
class Export(Var):
    """INTERNAL: a coherent alternative's export of imported scope state,
    presented as data typed `ty` at this occurrence: kind "port" -- the open
    cells of the imported port table `name` (a head an imported value
    delivers into); kind "extra" -- the extra an imported value's call to the
    branch-local provider proxy `name` produced (placed lines, or a frozen
    deferred value recorded under `leaf`). Types as (Unit, ty). Built by
    the backend only."""
    kind: str = ""
    leaf: str = ""


@dataclass(frozen=True, slots=True)
class Deferred(Var):
    """INTERNAL: a variable bound to a RETAINED value (a deferred computation
    with open ports) rather than to wires. It types as its declared function
    type but occupies no wire of the judgment's domain (Unit), so a
    coherent alternative that receives one counts no context for it. `ctx`
    names the typed context components the value's commands act on in this
    scope (its free variables, for the judgment). Never issued by the
    bridge; built by the backend when it hands a retained value into the
    alternatives of a coherent case or into a retained lambda."""
    ctx: tuple = ()


# -- Case/Copairing (branching on sum types)

@dataclass(frozen=True, slots=True)
class Case:
    """Case combinator (bifunctorial): [f, g] : (A + B) → (C + D).

    Given:
        left  : A → C
        right : B → D

    Produces a combinator of type (A + B) → (C + D) that:
    - Applies `left` when the input is in the left summand
    - Applies `right` when the input is in the right summand
    - Preserves the tag (left stays left, right stays right)

    When the input is in superposition, this compiles to controlled gates:
    - Anti-controlled (on tag=0): apply gates from `left` branch
    - Controlled (on tag=1): apply gates from `right` branch

    Type parameters:
        ty_left:  A (left summand)
        ty_right: B (right summand)

    Note: This is semantically a bifunctor on sums (same as PlusMap).
    For true copairing with same codomain, use branches that produce the same type.
    """
    ty_left: Ty   # A
    ty_right: Ty  # B
    left: "Term"  # f : A → C
    right: "Term" # g : B → D


@dataclass(frozen=True, slots=True)
class CaseExpr:
    """Pattern-matching case expression on sum types.

    case scrut of
    | inl x => left_body
    | inr y => right_body

    Given:
        scrut : A + B (the scrutinee)
        x     : variable name bound to A in left branch
        y     : variable name bound to B in right branch

    The scrutinee is evaluated, then based on the tag:
    - If left (tag=0): bind x to payload A, evaluate left_body
    - If right (tag=1): bind y to payload B, evaluate right_body

    When the scrutinee is in superposition, both branches execute coherently
    via controlled gates (anti-control for left, control for right).

    Type parameters:
        ty_x: A (left payload type, bound to x)
        ty_y: B (right payload type, bound to y)

    The result type C is inferred from the bodies (they must match for true copairing).
    """
    scrut: "Term"  # scrutinee : A + B
    x: str         # variable name for left payload
    y: str         # variable name for right payload
    ty_x: Ty       # type A (left payload)
    ty_y: Ty       # type B (right payload)
    left: "Term"   # left_body : C (with x : A in scope)
    right: "Term"  # right_body : C (with y : B in scope)


@dataclass(frozen=True, slots=True)
class PlusMap:
    """Bifunctorial action on sums (⊕-Map): f ⊕ g : (A + B) → (C + D).

    Given:
        left  : A → C
        right : B → D

    Produces a term of type (A + B) → (C + D) that:
    - Applies `left` when the input is in the left summand
    - Applies `right` when the input is in the right summand
    - Preserves the tag (left stays left, right stays right)

    When the input is in superposition, this compiles to controlled gates:
    - Anti-controlled (on tag=0): apply gates from `left` branch
    - Controlled (on tag=1): apply gates from `right` branch

    This differs from Case which has both branches produce the same type:
    - Case:    [f, g] : (A + B) → C           (f: A→C, g: B→C)
    - PlusMap: f ⊕ g  : (A + B) → (C + D)     (f: A→C, g: B→D)

    Type parameters:
        ty_left:  A (left summand input type)
        ty_right: B (right summand input type)

    The output types C and D are inferred from the branches.
    """
    ty_left: Ty    # A (left input)
    ty_right: Ty   # B (right input)
    left: "Term"   # f : A → C
    right: "Term"  # g : B → D


@dataclass(frozen=True, slots=True)
class NPlusMap:
    """N-ary coherent sum eliminator.

    NPlusMap(summand_types=(A₁,...,Aₙ), branches=(f₁,...,fₙ))
    where fᵢ : Aᵢ → Bᵢ

    Domain:  A₁ + ... + Aₙ   (flat Plus tree)
    Codomain: B₁ + ... + Bₙ  (flat Plus tree)

    Compiles directly against the flat tag encoding using
    per-branch X-flip + multi-controlled gates + X-unflip.
    """
    summand_types: tuple  # (Ty, ...) — input summand types
    branches: tuple       # (Term, ...) — one morphism per summand


@dataclass(frozen=True, slots=True)
class PhasedPlusMap:
    """Phase-weighted bifunctorial action on sums.

    Like PlusMap, but applies a phase factor z = e^{iθ} to the left branch.
    This is the phase-weighted bifunctor omap_z(f, g) from the spec.

    Given:
        theta : float (phase angle, z = e^{iθ})
        left  : A → C
        right : B → D

    Produces a term of type (A + B) → (C + D) that:
    - Applies `left` when in left summand, THEN multiplies by phase z
    - Applies `right` when in right summand (no phase)
    - Preserves the tag

    Implementation:
    For A ⊕ B with tag qubit(s), the phase on the left branch becomes a
    controlled-phase gate on the tag qubit(s). For a binary sum (1 tag qubit):
        X; P(θ); X  applies phase e^{iθ} when tag=0 (left branch)

    For larger sums with multi-qubit tags, uses multi-controlled phase
    targeting the left branch's tag encoding.

    Type parameters:
        theta:    Phase angle (z = e^{iθ}, validated |z| = 1 in OCaml)
        ty_left:  A (left summand input type)
        ty_right: B (right summand input type)
    """
    theta: float   # Phase angle (z = e^{iθ})
    ty_left: Ty    # A (left input)
    ty_right: Ty   # B (right input)
    left: "Term"   # f : A → C
    right: "Term"  # g : B → D


@dataclass(frozen=True, slots=True)
class Sum:
    """Coherent ⊕-introduction: Sum_{α,β}(R₁, R₂), the Block^sum emitter row.

    Premises  R₁ : Γ₁ ⊢ A  and  R₂ : Γ₂ ⊢ B  give

        Γ₁, Γ₂ ⊢ [α R₁ | β R₂] : A ⊕ B

    so type_of is (Γ₁ ⊗ Γ₂, A ⊕ B) — the LOGICAL endpoints. The
    branch-completed direct-sum source P^br is a compilation frame, not a Ty;
    returning Plus(Complete(Γ₁,Γ₂), Complete(Γ₂,Γ₁)) would confuse a physical
    boundary packing with an object-language type and expose the
    branch-selection tag as source data.

    **This is not state preparation.** It does not prepare α|0⟩ + β|1⟩. The
    input selected boundary is already an orthogonal direct sum of the two
    branch-completed source sectors; the tag is its physical coordinate. The
    operation is the unitary block map

        α W̃₁ ⊕ β W̃₂       with |α| = |β| = 1

    Hence: require |α| = |β| = 1 (NOT |α|² + |β|² = 1); emit no Hadamard and
    no amplitude preparation; preserve each premise's global phase and
    promote it to an exact-tag conditional phase; apply α and β to their
    entire valid branch blocks.

    Executable contract (Flat-Sum), layout-independent:

        W_sel = j₁⁺ α W̃₁ (j₁⁻)†  +  j₂⁺ β W̃₂ (j₂⁻)†

    extended to the invalid-tag complement by the fixed canonical unitary.
    Angles are stored rather than complex α, β so the IR carries only floats;
    |α| = |β| = 1 is enforced at the OCaml smart constructor.

    See docs/SUM_INTRODUCTION_DESIGN.md.
    """
    alpha_theta: float   # arg(α)
    beta_theta: float    # arg(β)
    left: "Term"         # R₁ : Γ₁ ⊢ A
    right: "Term"        # R₂ : Γ₂ ⊢ B


@dataclass(frozen=True, slots=True)
class DatatypeControl:
    """Coherent control over an n-ary datatype: D ⊗ A → D ⊗ A.

    The unphased sibling of `PhasedControl`, and the lowering target of the
    OCaml `control` combinator.

    **Frame: tensor, not flat sum.** D's wires are the outer control tag and
    A's wires are the payload:

        [ D_tag (tag_width(D)) | A payload (width(A)) ]

    Branch i executes under exact-tag control on tag value i. Invalid
    datatype tags act as identity. Branch global phases are promoted to
    exact-tag conditional phases (Invariant P).

    This node exists because `control` previously lowered to
    `NPlusMap([A]*n, branches)`, whose declared type is `A ⊕ … ⊕ A`. That
    type is isomorphic to D ⊗ A but has a *different canonical layout*
    whenever |leaves(A)| is not a power of two: for A = Z3, D ⊗ A is
    [tag 2 | payload 2] while A⊕A⊕A flattens to 9 leaves = [tag 4 | payload 0].
    Both are 4 wires; they embed the 9 valid states at different indices.
    Keeping them as one node forced a frame coercion — precisely the
    unequal-width distributivity limitation of docs/LIMITATIONS.md §6.

    Separating the IR nodes avoids needing that isomorphism at all:

        DatatypeControl : D ⊗ A → D ⊗ A     tensor frame
        NPlusMap        : ⊕ᵢ Aᵢ → ⊕ᵢ Bᵢ     canonical flat-sum frame

    This is an internal IR separation only. The source calculus, the
    denotational rule, and the reference emitter are unchanged, and it makes
    no claim to fix the general distributivity limitation.
    """
    name: str          # datatype name (for diagnostics)
    arity: int         # number of branches k
    dt_rep: Ty         # datatype representation D = I^{⊕k}
    a_ty: Ty           # payload type A
    branches: tuple    # k branch terms, each A → A


@dataclass(frozen=True, slots=True)
class ValidTagControl:
    """Apply a shared action on legal tag words, fixing the padded sector."""

    arity: int
    dt_rep: Ty
    a_ty: Ty
    body: "Term"


@dataclass(frozen=True, slots=True)
class PhasedControl:
    """Phase-weighted n-ary coherent control.

    Given an n-ary datatype D with arity k and phases [θ₀, ..., θ_{k-1}],
    applies phase e^{iθᵢ} when control is in branch i.

    Type: D ⊗ A → D ⊗ A

    Uses efficient log₂(k) tag encoding. For each tag value i with binary
    pattern b₀b₁...b_{n-1}:
    - Apply X to bits that are 0 in the pattern
    - Apply multi-controlled U1(θᵢ/π)
    - Apply X to restore

    Parameters:
        name:     Datatype name (for debugging)
        arity:    Number of branches k
        phases:   List of phase angles [θ₀, ..., θ_{k-1}]
        dt_rep:   Datatype representation (I^{⊕k})
        a_ty:     Target type A
    """
    name: str
    arity: int
    phases: list  # List of floats (angles in radians)
    dt_rep: Ty    # Datatype representation
    a_ty: Ty      # Target type


# -- Controlled combinator (inductive construction)

@dataclass(frozen=True, slots=True)
class Ctrl:
    """Controlled combinator: Ctrl(f) : Bool ⊗ A → Bool ⊗ A.

    Given f : A → A, produces a controlled version that:
    - Applies f when control qubit is |1⟩
    - Applies identity when control qubit is |0⟩
    - Preserves the control qubit (passes it through)

    Type: Ctrl : (A ⊸ A) → (Bool ⊗ A ⊸ Bool ⊗ A)

    Compiled inductively:
    - Base case: primitive gates use built-in controlled versions (CH, CS, etc.)
    - Inductive cases:
        Ctrl(f ; g) = Ctrl(f) ; Ctrl(g)     -- distributes over composition
        Ctrl(f ⊗ g) = Ctrl(f) ⊗ Ctrl(g)    -- shared control over tensor
        Ctrl(Id)    = Id                    -- identity
        Ctrl(Twist) = CSWAP                 -- controlled swap

    This enables multi-level control: Ctrl(Ctrl(f)) gives doubly-controlled gates.
    """
    body: "Term"  # f : A → A


# -- Qubit encoding isomorphism (Q ↔ I + I with ancilla)

@dataclass(frozen=True, slots=True)
class EncodeQubit:
    """LEGACY (pre-log-tag encoding, outside the active formal interface).

    Encode a primitive qubit into a two-wire ONE-HOT sum: Q → I + I.
    Superseded by the current log-tag encoding, where `Plus(Unit, Unit)`
    is a single tag qubit (not two one-hot wires). This constructor is
    not exposed through the OCaml → Bridge → Python pipeline; it exists
    only in the direct Python term API, which is itself deprecated for
    user-facing use (see README warnings). Retained for backward
    compatibility of the Python direct-API test suite. Documented in
    docs/LIMITATIONS.md §9.

    Legacy semantics (one-hot encoding):
    Allocates an ancilla |0⟩ internally. Circuit: CX[0,1]; X[0]

    Maps:
        |0⟩ → |10⟩  (logical |0⟩_L)
        |1⟩ → |01⟩  (logical |1⟩_L)

    Preserves superposition: α|0⟩ + β|1⟩ → α|10⟩ + β|01⟩
    """
    pass


@dataclass(frozen=True, slots=True)
class DecodeQubit:
    """LEGACY (pre-log-tag encoding, outside the active formal interface).

    Decode one-hot sum type back to primitive qubit: I + I → Q.
    Superseded by the current log-tag encoding; retained for the
    Python direct-API test suite. See EncodeQubit's docstring and
    docs/LIMITATIONS.md §9.

    Legacy semantics (one-hot encoding):
    Deallocates ancilla (returns to |0⟩). Circuit: X[0]; CX[0,1]

    Maps:
        |10⟩ → |0⟩  (logical |0⟩_L → |0⟩)
        |01⟩ → |1⟩  (logical |1⟩_L → |1⟩)

    Partial function: undefined on invalid states |00⟩, |11⟩.
    Preserves superposition: α|10⟩ + β|01⟩ → α|0⟩ + β|1⟩
    """
    pass


@dataclass(frozen=True, slots=True)
class Contextual:
    """Internal derivation for a single producer with held arguments.

    The maps are ordinary closed Granthi terms. The proof records which
    original arguments each map receives and how to bracket its input sum.
    A grouping is never a coercion on an independently supplied sum.
    """
    ports: tuple
    slots: tuple
    proof: tuple
    maps: tuple


Term = Union[
    Contextual,
    Id, Inverse, RepresentationScope, GlobalPhase, Seq, TenTerm,
    TwistTen, AssocTenL, AssocTenR,
    TwistPlus, AssocPlusL, AssocPlusR,
    DistL, DistR, UndistL, UndistR,
    Feedback,
    # Phase 0 gates
    H, S, CX,
    # Phase 4C fixed gates
    X, Y, Z, T, Tdg, Sdg, CZ, CCX, CSWAP,
    # Phase 4C parameterized gates
    Rz, Rx, Ry, Phase, CRz,
    # Controlled single-qubit gates (for quantum case expressions)
    CH, CS, CSdg,
    # Compact-closed structure (cups and caps)
    Cup, Cap,
    # Higher-order constructs (compiled via cup/cap wiring)
    FunVar, Lam, Apply,
    # Tensor intro/elim and variables (full source language)
    Pair, LetPair, Capture, HandleFamily, Var, Deferred, Freeze, Export,
    # Case/copairing (branching on sum types)
    Case, CasePar,
    # Pattern-matching case expression
    CaseExpr,
    # Bifunctorial action on sums (⊕-Map)
    PlusMap,
    # N-ary coherent sum eliminator
    NPlusMap,
    # Phase-weighted bifunctorial action
    PhasedPlusMap,
    DatatypeControl, ValidTagControl,
    Sum,
    # Phase-weighted n-ary control
    PhasedControl,
    # Exponentials of structural involutions
    ExpSwap, ExpInvolution,
    # Controlled combinator (inductive)
    Ctrl,
    # Qubit encoding isomorphism
    EncodeQubit, DecodeQubit,
]


def q() -> Ty:
    """Atomic Q wire."""
    return Q()


def ten(a: Ty, b: Ty) -> Ty:
    return Ten(a, b)


def plus(a: Ty, b: Ty) -> Ty:
    return Plus(a, b)


# Aliases for alternative naming conventions used in tests
TensorTwist = TwistTen
TensorAssocL = AssocTenL
TensorAssocR = AssocTenR
SumTwist = TwistPlus
SumAssocL = AssocPlusL
SumAssocR = AssocPlusR
