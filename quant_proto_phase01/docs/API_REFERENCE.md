# Granthi API Reference

> The Raw, Bridge, and Python IR are internal compiler-facing layers.
> Start with the [Programming Guide](PROGRAMMING_GUIDE.md) for the public
> Source language.

Complete reference for types, terms, and compilation functions.

---

## Linearity Warning

> **⚠️ The Python Core API performs type checking but NOT linearity checking.**
>
> - **Type checking:** ✅ Domain/codomain matching, wire bounds, structural signatures
> - **Linearity checking:** ❌ Variables can be duplicated or discarded without error
>
> Ill-formed terms compile to **incorrect circuits**. See `COMPILER_API_GUIDE.md` for details
> and recommendations. For linearity guarantees, use the OCaml surface language or Linear GADT module.

---

## Types (`python/src/lang/types.py`)

| Type | Description | Width |
|------|-------------|-------|
| `Q()` | Single qubit | 1 |
| `Unit()` | Unit type (alias: `I()`) | 0 |
| `Ten(a, b)` | Tensor product a ⊗ b | width(a) + width(b) |
| `Plus(a, b)` | Sum type a + b (Option B) | ceil(log2(n)) + max(width(Aᵢ)) |
| `Dual(a)` | Dual type a* | width(a) (self-dual) |
| `Arrow(a, b)` | Linear function a ⊸ b | width(a) + width(b) |

### Arrow Type (Linear Function)

`Arrow(A, B)` represents the linear function type `A ⊸ B`.

```python
from lang.types import Arrow, Q, Ten, width

arr = Arrow(Q(), Q())           # Q ⊸ Q — width 2
width(arr)                       # 2 (argument + result wires)

arr2 = Arrow(Ten(Q(), Q()), Q())  # (Q⊗Q) ⊸ Q — width 3
width(arr2)                       # 3

# Nested functions
arr3 = Arrow(Arrow(Q(), Q()), Q())  # (Q⊸Q) ⊸ Q — width 3
width(arr3)                          # 3
```

A function value is a **wire bundle**: argument slot + result slot.

### Dual Type

`Dual(A)` represents the dual object A* in the compact-closed category.
Since all our types are self-dual, `width(Dual(A)) = width(A)`.

```python
from lang.types import Dual, dual, Q, Ten

Dual(Q())           # Q* — width 1
dual(Q())           # Same as Dual(Q())
dual(dual(Q()))     # Q — involutive: dual(dual(A)) = A
```

### Option B: Flat Log-Tag Encoding

Sum types use a flat log-sized tag register + shared payload:
- `Plus(A, B)` has ceil(log2(n)) tag qubits + max(width(Aᵢ)) shared payload
- Nested sums flatten: `Plus(Plus(Q,Q), Q)` = ceil(log2(3))=2 tags + max(1)=1 = 3 wires
- Wire layout: `[tag₀ | ... | tag_{k-1} | payload₀ | ... | payload_{W-1}]`
- Invariant: tag encodes index i < n; unused payload wires are |0⟩

**Functions:**
```python
from lang.types import Q, I, Ten, Plus, width, tag_width, payload_width

width(ty: Ty) -> int           # Number of physical wires
tag_width(ty: Ty) -> int       # Number of tag qubits (0 for non-Plus)
payload_width(ty: Ty) -> int   # Shared payload width (= width for non-Plus)
data_width(ty: Ty) -> int      # Data wires excluding tags (= payload_width for Plus)
tag_count(ty: Ty) -> int       # Number of tag qubits (same as tag_width)
flatten_plus(ty: Ty) -> list   # Flatten Plus tree into leaf summands
flatten_tensor(ty: Ty) -> list # Flatten Ten tree into factors
```

---

## Terms (`python/src/lang/terms.py`)

### Identity and Composition

| Term | Signature | Description |
|------|-----------|-------------|
| `Id(ty)` | `Id(ty: Ty)` | Identity on type |
| `Seq(f, g, ...)` | `Seq(*terms)` | Sequential composition (variadic) |
| `TenTerm(f, g)` | `TenTerm(f, g)` | Parallel composition f ⊗ g |

### Structural Isomorphisms

Tensor structurals compile to **pure wire permutations** (no gates).
Sum structurals compile to **symbolic tag permutations** (lowered to gates late).

| Term | Type Signature |
|------|----------------|
| `TwistTen(a, b)` | a ⊗ b → b ⊗ a |
| `TwistPlus(a, b)` | a + b → b + a |
| `AssocTenL(a, b, c)` | (a ⊗ b) ⊗ c → a ⊗ (b ⊗ c) |
| `AssocTenR(a, b, c)` | a ⊗ (b ⊗ c) → (a ⊗ b) ⊗ c |
| `AssocPlusL(a, b, c)` | (a + b) + c → a + (b + c) |
| `AssocPlusR(a, b, c)` | a + (b + c) → (a + b) + c |
| `DistL(a, b, c)` | (a + b) ⊗ c → (a ⊗ c) + (b ⊗ c) |
| `DistR(a, b, c)` | a ⊗ (b + c) → (a ⊗ b) + (a ⊗ c) |
| `UndistL(a, b, c)` | (a ⊗ c) + (b ⊗ c) → (a + b) ⊗ c |
| `UndistR(a, b, c)` | (a ⊗ b) + (a ⊗ c) → a ⊗ (b + c) |

### Control Flow

| Term | Type | Description |
|------|------|-------------|
| `Case(ty_left, ty_right, left, right)` | (A + B) → (C + D) | Bifunctorial case (same as PlusMap) |
| `PlusMap(ty_left, ty_right, left, right)` | (A + B) → (C + D) | Bifunctorial action (⊕-Map) |

**Case signature:**
```python
Case(
    ty_left: Ty,    # Type A (left payload type)
    ty_right: Ty,   # Type B (right payload type)
    left: Term,     # Left branch: A → C
    right: Term     # Right branch: B → D
) -> Term
# Returns: term of type (A + B) → (C + D)
# Tag is preserved: left stays left, right stays right
```

**PlusMap signature (⊕-Map):**
```python
PlusMap(
    ty_left: Ty,    # Type A (left input type)
    ty_right: Ty,   # Type B (right input type)
    left: Term,     # Left branch: A → C
    right: Term     # Right branch: B → D
) -> Term
# Returns: term of type (A + B) → (C + D)
# Tag is preserved: left stays left, right stays right
```

**Compilation (both Case and PlusMap):** Uses the anti-control pattern:
1. X[tag] — flip tag bit
2. Controlled-left — fires when tag was originally 0 (Left)
3. X[tag] — flip tag back
4. Controlled-right — fires when tag was originally 1 (Right)

On superposition inputs, both branches execute coherently (indefinite causal order).

**Case vs PlusMap:**
- Case and PlusMap are semantically identical: both are `f ⊕ g : (A + B) → (C + D)`
- For true copairing (both branches produce the same type C), use branches where C = D

### N-ary Sum Eliminator

| Term | Type | Description |
|------|------|-------------|
| `NPlusMap(summand_types, branches)` | (A₁+...+Aₙ) → (B₁+...+Bₙ) | N-ary coherent sum eliminator |

**NPlusMap signature:**
```python
NPlusMap(
    summand_types: tuple,  # (A₁, ..., Aₙ) — input summand types
    branches: tuple        # (f₁, ..., fₙ) — one morphism per summand, fᵢ : Aᵢ → Bᵢ
) -> Term
# Returns: term of type (A₁ + ... + Aₙ) → (B₁ + ... + Bₙ)
# Domain/codomain built as balanced binary Plus trees via build_plus_tree()
```

**OCaml Linear DSL equivalent:**
```ocaml
val omapn : _ ty array
         -> (unit, [`Lolli of 'a * 'b]) prog array
         -> (unit, [`Lolli of 'c * 'd]) prog
(* omapn summand_types branches — requires at least 2 summand types *)
```

**Compilation:** Per-branch X-flip + multi-controlled gates + X-unflip on flat ⌈log₂(n)⌉ tag encoding.

**Open branches (free variables):** NPlusMap branches may reference variables
bound in the outer environment (free vars). The compiler detects these via
`_ordered_free_vars`, sets up a sub-env mapping names to wire positions,
substitutes deferred-Lam values from `term_env`, and emits the resulting
sub-circuit gates under multi-control. This mirrors the binary `PlusMap`
open-branch path — the deferred-Lam mechanism propagates through any depth
of nested PlusMap/NPlusMap.

**OCaml frontend (higher-order):**
`o_n_plusmap : 'c ty -> ('parts, 'c) branches -> ('g, 'parts) partition -> Lolli oterm`.

Each branch is typed under its **own** branch-local context and carries its
summand type in `BCons`; the `partition` witness proves those contexts are a
total, disjoint cover of `'g`. There is no padding combinator — inactive
resources are identity-transported at lowering time.

If a resource is needed by **every** branch, it does not belong in a
branch-local context: route it through the sum payload with `dist_r` and
recover the tag-preserving form with `undist`. See
`ocaml/demos/n_plusmap_e2e.ml` and `docs/BRANCH_CONTEXT_LINEARITY.md`.

**Type helper:**
```python
build_plus_tree(types: list[Ty]) -> Ty
# Builds balanced binary Plus tree: build_plus_tree([A,B,C,D]) == Plus(Plus(A,B), Plus(C,D))
# Inverse of flatten_plus
```

### Wire-Level Identity (n-ary dist/factor)

| Term | Type | Description |
|------|------|-------------|
| `WireIdentity(dom, cod)` | A → B (width-preserving) | Wire-level identity between two types of equal width |

**Use case:** The n-ary distributivity primitives `n_dist` and `n_factor`
(OCaml frontend) emit as `WireIdentity` at the Bridge level. They convert
between `Z_n ⊗ A` and `⊕^n (b ⊗ A)` at the type level but are identity at
the wire level (both forms share the flat n-ary encoding).

**Type check:** Requires `width(dom) == width(cod)`. **Compile:** zero gates.

**OCaml frontend equivalents:**
```ocaml
val n_dist   : 'a ty array -> 'b ty -> (unit, [`Lolli of 'in_ty * 'out_ty]) prog
val n_factor : 'a ty array -> 'b ty -> (unit, [`Lolli of 'in_ty * 'out_ty]) prog
```

See `ocaml/demos/curried_select_3_ndist_e2e.ml` for the textbook curried
`select_n` formula using these primitives.

### Phase-Weighted Bifunctors

| Term | Type | Description |
|------|------|-------------|
| `PhasedPlusMap(theta, ty_left, ty_right, left, right)` | (A + B) → (C + D) | Phase-weighted bifunctor |
| `PhasedControl(name, arity, phases, dt_rep, a_ty)` | D ⊗ A → D ⊗ A | N-ary phased control |

**PhasedPlusMap signature:**
```python
PhasedPlusMap(
    theta: float,       # Phase angle (z = e^{iθ})
    ty_left: Ty,        # Type A (left input type)
    ty_right: Ty,       # Type B (right input type)
    left: Term,         # Left branch: A → C
    right: Term         # Right branch: B → D
) -> Term
# Returns: term of type (A + B) → (C + D)
# Applies phase e^{iθ} to left branch, identity phase to right
```

**PhasedControl signature:**
```python
PhasedControl(
    name: str,          # Datatype name (for diagnostics)
    arity: int,         # Number of branches k
    phases: list,       # List of k floats (angles θᵢ in radians)
    dt_rep: Ty,         # Datatype representation (sum type)
    a_ty: Ty            # Payload type A
) -> Term
# Returns: term of type D ⊗ A → D ⊗ A where D has k branches
# Applies phase e^{iθᵢ} when control is in branch i
# Uses efficient ⌈log₂(k)⌉ tag encoding
```

**Compilation:**
- PhasedPlusMap: X gates to select tag pattern, controlled-U1 for phase, X gates restore
- PhasedControl: For each non-trivial phase, applies same pattern with multi-controlled U1
- Trivial phases (θ = 0, i.e., z = +1) are optimized away

### Gates

All gates take wire indices and an ambient type `ty_total`.

**Single-qubit gates:**

| Gate | Signature | Description |
|------|-----------|-------------|
| `H(i, ty)` | Hadamard | |
| `X(i, ty)` | Pauli-X | |
| `Y(i, ty)` | Pauli-Y | |
| `Z(i, ty)` | Pauli-Z | |
| `S(i, ty)` | S gate (π/2 phase) | |
| `Sdg(i, ty)` | S-dagger | |
| `T(i, ty)` | T gate (π/4 phase) | |
| `Tdg(i, ty)` | T-dagger | |

**Parameterized single-qubit gates:**

| Gate | Signature | Description |
|------|-----------|-------------|
| `Rx(theta, i, ty)` | X rotation by θ | |
| `Ry(theta, i, ty)` | Y rotation by θ | |
| `Rz(theta, i, ty)` | Z rotation by θ | |
| `Phase(phi, i, ty)` | Global phase e^{iφ} | |

**Two-qubit gates:**

| Gate | Signature | Description |
|------|-----------|-------------|
| `CX(i, j, ty)` | CNOT (control i, target j) | |
| `CZ(i, j, ty)` | Controlled-Z | |
| `CH(i, j, ty)` | Controlled-Hadamard | |
| `CS(i, j, ty)` | Controlled-S | |
| `CSdg(i, j, ty)` | Controlled-S-dagger | |
| `CRz(theta, i, j, ty)` | Controlled-Rz by θ | |

**Three-qubit gates:**

| Gate | Signature | Description |
|------|-----------|-------------|
| `CCX(i, j, k, ty)` | Toffoli (controls i,j, target k) | |
| `CSWAP(c, i, j, ty)` | Fredkin (control c, swap i,j) | |

### Ctrl Combinator (Controlled Operations)

The `Ctrl` combinator provides a principled way to create controlled operations.

**Type signature:**
```
Ctrl(f) : Bool ⊗ A → Bool ⊗ A    where f : A → A
```

**Semantics:**
- When control qubit is |0⟩: identity on A (f not applied)
- When control qubit is |1⟩: apply f to A
- Control qubit passes through unchanged

**Compilation:** Uses inductive construction:
- **Base case:** Primitive gates use built-in controlled versions
  - `Ctrl(H)` → CH, `Ctrl(S)` → CS, `Ctrl(X)` → CX, `Ctrl(Z)` → CZ
  - `Ctrl(Rz(θ))` → CRz(θ), `Ctrl(CX)` → CCX
  - `Ctrl(TwistTen(Q,Q))` → CSWAP
- **Inductive cases:**
  - `Ctrl(f ; g)` = `Ctrl(f) ; Ctrl(g)` (distributes over composition)
  - `Ctrl(f ⊗ g)` = `Ctrl(f) ⊗ Ctrl(g)` (shared control over tensor)
  - `Ctrl(Id)` = Id (identity needs no control)
  - `Ctrl(Ctrl(X))` = CCX (nested control gives multi-controlled)

**Example:**
```python
from lang.terms import Ctrl, H, S, X, Seq, TenTerm
from lang.types import Q, Ten

# Single-qubit controlled gates
Ctrl(H(0, Q()))              # CH : Bool ⊗ Q → Bool ⊗ Q
Ctrl(S(0, Q()))              # CS : Bool ⊗ Q → Bool ⊗ Q

# Controlled sequence
Ctrl(Seq(H(0, Q()), S(0, Q())))  # CH ; CS

# Controlled tensor (shared control)
Ctrl(TenTerm(H(0, Q()), S(0, Q())))  # Ctrl(H) ⊗ Ctrl(S)

# Doubly-controlled (Toffoli)
Ctrl(Ctrl(X(0, Q())))        # CCX : Bool ⊗ (Bool ⊗ Q) → Bool ⊗ (Bool ⊗ Q)
```

### Exponentials of Involutions

**Typing rule:**
```
P : A → A    P² = id
─────────────────────
exp_i(θ, P) : A → A
```

| Term | Type | Description |
|------|------|-------------|
| `ExpInvolution(θ, P, ty)` | A → A | exp(iθ·P) where P : A → A is involution |
| `ExpSwap(θ, i, j, ty)` | Q⊗Q → Q⊗Q | Atomic exp(iθ·SWAP) on wires i, j |

**Signatures:**
```python
ExpInvolution(theta: float, body: Term, ty_total: Ty) -> Term
# Requires: body : A → A and body² = id
# Returns: term of type A → A

ExpSwap(theta: float, i: int, j: int, ty_total: Ty) -> Term
# Returns: term of type ty_total → ty_total
```

**OCaml Linear DSL:**
```ocaml
val exp_i : float -> (unit, [`Lolli of 'a * 'a]) prog
         -> (unit, [`Lolli of 'a * 'a]) prog
(* exp_i theta body — emits Bridge.TExpInvolution *)
```

**ExpSwap unitary:**
```
exp(iθ · SWAP) = cos(θ)·I + i·sin(θ)·SWAP
```

Source `Op.exp_i` can use the involution's structural certificate to
diagonalize its sign and apply the resulting phase on the same wires.
Up to three qubits the compiler checks U² ≈ I and can fall back to
a unitary box for `cos(θ)·I + i·sin(θ)·U`.

### Qubit Encoding Isomorphism

| Term | Type | Description |
|------|------|-------------|
| `EncodeQubit()` | Q → I + I | Encode primitive qubit to one-hot |
| `DecodeQubit()` | I + I → Q | Decode one-hot back to primitive qubit |

**Signatures:**
```python
EncodeQubit() -> Term
# Returns: term of type Q → (I ⊕ I)

DecodeQubit() -> Term
# Returns: term of type (I ⊕ I) → Q
```

**Circuits:**
- `encode`: CX[0,1]; X[0] — maps |0⟩⊗|0⟩ → |10⟩, |1⟩⊗|0⟩ → |01⟩
- `decode`: X[0]; CX[0,1] — maps |10⟩ → |0⟩⊗|0⟩, |01⟩ → |1⟩⊗|0⟩

**Properties:**
- `encode ; decode = id` on Q ⊗ |0⟩ subspace
- `decode ; encode = id` on valid I+I states (|01⟩, |10⟩)
- Superposition preserved through roundtrip

**Note:** The ancilla (wire 1) must be |0⟩ for encode, and is returned to |0⟩ by decode.

### Compact-Closed Structure (Cups and Caps)

| Term | Type | Description |
|------|------|-------------|
| `Cup(ty)` | I → A ⊗ A* | Cup (unit introduction) — pure wiring, 0 gates |
| `Cap(ty)` | A* ⊗ A → I | Cap (counit / evaluation) — pure wiring, 0 gates |

Cups and caps are the compact-closed structure enabling higher-order programming.
Since all types are self-dual (A* = A), cup/cap are pure wire allocation/identification.

```python
from lang.terms import Cup, Cap
from lang.types import Q

Cup(Q())   # η_Q : I → Q ⊗ Q*  (allocate 2 wires)
Cap(Q())   # ε_Q : Q* ⊗ Q → I  (connect/identify 2 wires)
```

### Higher-Order Terms

| Term | Description |
|------|-------------|
| `FunVar(name, dom, cod)` | Function variable — identity on A ⊗ B wires |
| `Lam(name, dom, cod, body)` | Lambda abstraction — boundary exposure |
| `Apply(f, arg)` | Function application — boundary splicing |
| `Feedback(k, body)` | Loop k wires back (reserved for future use) |

**Note:** `Feedback` exists for future extensions but currently raises `NotImplementedError` when compiled.

Higher-order terms are compiled directly via cup/cap wiring.
A function `A ⊸ B` is physically `width(A) + width(B)` wires. Lambda exposes wires, application connects them.

### Full Source Language Terms

| Term | Signature | Description |
|------|-----------|-------------|
| `Var(name, ty)` | `Var(name: str, ty: Ty)` | Variable reference — identity on wire range |
| `Pair(fst, snd)` | `Pair(fst: Term, snd: Term)` | Tensor introduction — (t, u) : A ⊗ B |
| `LetPair(x, y, ty_x, ty_y, pair, body)` | See below | Tensor elimination — let (x,y) = t in u |
| `CaseExpr(scrut, x, y, ty_x, ty_y, left, right)` | See below | Case on sum — pattern matching with variable binding |

**LetPair signature:**
```python
LetPair(
    x: str,       # First variable name
    y: str,       # Second variable name
    ty_x: Ty,     # Type of x (A)
    ty_y: Ty,     # Type of y (B)
    pair: Term,   # The pair term t : A ⊗ B
    body: Term    # The body u : C (with x, y in scope)
) -> Term
```

**Compilation:** LetPair binds x to the first width(A) wires and y to the next width(B) wires in the environment, then compiles the body with extended environment.

```python
from lang.terms import Var, Pair, LetPair, Id, H, Seq
from lang.types import Q, Ten

# let (x, y) = id : Q⊗Q in (H(x), y)
pair_term = Id(Ten(Q(), Q()))
body = Pair(Seq(Var("x", Q()), H(0, Q())), Var("y", Q()))
lp = LetPair("x", "y", Q(), Q(), pair_term, body)
```

**CaseExpr signature:**
```python
CaseExpr(
    scrut: Term,   # Scrutinee : A + B
    x: str,        # Variable name for left payload (A)
    y: str,        # Variable name for right payload (B)
    ty_x: Ty,      # Type A (left payload)
    ty_y: Ty,      # Type B (right payload)
    left: Term,    # Left branch body (with x in scope)
    right: Term    # Right branch body (with y in scope)
) -> Term
```

**Compilation:** CaseExpr compiles the scrutinee, then executes both branches coherently via controlled gates (anti-control for left branch, control for right branch).

## Sealed Source extensions

The signatures live in [`ocaml/lib/source.mli`](../ocaml/lib/source.mli).

`Ground.t` witnesses `q`, `qbool`, declared finite datatypes, and tensors
of ground types. `P.t` witnesses first-order data including sums. `S.t`
witnesses general Source types, including arrows and the zero-wire unit
`one` through `S.one`.

### Functorial sums

`S.plus a b` witnesses a sum of arbitrary Source types. `Op.plus f g`
maps two closed operations over the respective alternatives. The PPX
elaborates a [same-side match](PROGRAMMING_GUIDE.md#mapping-a-sum) to
`Source.reconstruct`. For a scrutinee of type `A + B`, its arms take
`A` and `B` with the same shared context and return `C` and `D`.
The result is `C + D`. Elaboration distributes the shared context
forward once and builds a `PlusMap`. A match with an empty shared context
needs only the map. The separate `case` and `casepar` operations still
require first-order scrutinees.

### Closed operation inverses and rewrites

`Source.Op.inverse op` derives the inverse of a closed operation with
first-order endpoints and equal semantic dimension. It swaps the issued
input and output frames and reverses routing and phase. The usual
ground-sum restriction applies to inverse distributivity.

`Source.Op.with_representation forward body` runs `body` in the codomain
of `forward` and returns through the derived inverse. `Source.Op.power n
op` composes an endomorphism `n` times. Zero is identity and negative
powers use the derived inverse. A through factor can be carried in a
scope by taking its representation change to be the identity there.

Enable the rewrite pass with `Bridge.compile ~rewrite:true`,
`Bridge.compile_show ~rewrite:true`, or `Bridge.compile_framed ~rewrite:true`.
In Python use `compile(term, rewrite=True)`. Certified closed providers
are specialized before algebraic rewriting. If a rewrite fires, the compiler
compares both emissions of the specialized program with any required output
routing counted once. It minimizes the sum of
CX and TK1 counts after rebasing. Decomposed command count breaks ties.
A longer command sequence can save gates, for example when two controlled
basis changes become ordinary CX gates. Exact ties keep the incumbent.
An unscorable alternative is skipped. If the incumbent cannot be scored
it is retained.

The same comparison chooses between routed and direct addressed operations,
selector implementations, and ordinary and affine emissions of a guarded
branch. The branch comparison uses its actual controls and placement. A
shared scalar phase is discharged once by the caller. These local choices
and the final comparison with ordinary emission bound the search. They
provide no global optimality guarantee for circuit depth or CX alone.

The comparison sums local decomposition and rebase counts, caching repeated
operations with their parameters. It never constructs a fully expanded
circuit for scoring. The reporting order of
`compile.rewrite_cost.circuit_cost` remains `(decomposed commands, CX + TK1)`.
The output optimizer is configured independently.

The pass matches closed operations up to bound-variable renaming. It
cancels explicit inverse pairs at their typed cuts, simplifies a derived
inverse's operand, and fuses scopes with the same forward operation even
when a scope is inverted. A scope can also open its forward and backward
cuts to expose a certified cancellation across a nested scope. The pass
combines phase terms in commuting diagonal runs and composes independent
tensor legs in chronological order. A sealed tensor composition exposes
its legs when each output depends only on its corresponding input binder.

On an unchanged selector the pass reindexes branches, fuses consecutive
reads, and simplifies each known arm before extracting common actions. It
can extract an action on a nested tensor leg while keeping the other legs
in the arms. Reads separated by another operation keep that operation
outside their guards. Cartesian grids can factor into two selectors when
the tag layouts are complete and the branch grid factors exactly. On
padded tags, shared actions use a guard covering the legal codes with
disjoint binary prefixes. A common inverse scope can move outside that
guard because its forward and backward operations cancel on the unused
words. A first-order case on a unit-label tag can hoist a scope from its
arms when both arms act on the same shared operand and preserve the tag.

A closed routing scope can carry several stable selectors and tensor
factors. When a view and local action are certified wire permutations,
the pass can compose their placements in each tag sector. For an explicit
return leg the compiler first checks the inverse fixed wire layout. It
then compares the forward trace with the inverse return trace in those
coordinates. Each selector records its read-only address and the wire
permutation for every local branch. Its support contains every wire moved
in any branch. A selector is assigned the next layer after all prior
selectors on its support. Consequently independent exchanges may change
order across tensor factors, even under a shared read-only address.
Overlapping exchanges retain their order. Matching layers include the
multiplicity of each selector and require no joint address table.
Unused tag words retain the original default action.

For a closed selector of pure wire exchanges,
the emitter can share a placed exchange across branches with disjoint
partial tag tests, keeping the order of exchanges within each branch.
Both changes use the cost comparison described above.

### Capture `d`

`Source.capture p q r` takes ground witnesses for `P` and `R` and an
`S.t` witness for `Q`. It returns a sealed operation of type
`((P ⊸ Q) ⊸ R) → P ⊗ (Q ⊸ R)`. Apply it with
`Source.Op.apply (Source.capture p q r) computation` or with an annotated
host operation inside `let%source`. The first result is the question
of the captured hole. The second is the continuation that takes its
answer and returns the captured computation's result.

### Handling family `e_n`

| Sealed entry | Type and role |
|--------------|---------------|
| `Source.Family.port a b k` | Describes a provider `A ⊸ (B ⊗ K)`, its stripped interface `A ⊸ B`, and its extra `K`. Takes `A Ground.t`, `B S.t`, and `K S.t`. |
| `Source.Family.both left right` | Tensors the two provider trees, interface trees, and extra trees in descriptor order. |
| `Source.Family.run descriptor ~result` | Takes a ground witness for `C` and issues a sealed operation `(U ⊗ (F ⊸ C)) → C ⊗ K`, where `U`, `F`, and `K` are the descriptor's three trees. |

Inside `let%source`, `let%handle f = u and g = v in body` elaborates the
providers in the original context and binds the fresh stripped
interfaces in `body`. The body consumes each interface linearly and has
ground type `C`. The result is `C` paired with the left-associated tree
of extras in binding order. With an explicit descriptor the extras follow
its association.

### Coherent `casepar`

For a first-order sum scrutinee `B` and a common branch result `A` with
witness `A S.t`, the result has type `(B ⊸ one) ⊸ A`. Supplying a
`B ⊸ one` sink sends the preserved scrutinee to it once and returns
the selected `A`. Both branches use the same complete nominal context,
and the selected payload is forwarded unchanged, as in `case`.

| Scrutinee | Nonempty shared context | Empty shared context | Syntax inside `let%source` |
|-----------|-------------------------|----------------------|----------------------------|
| First-order binary sum | `Source.casepar` | `Source.casepar0` | `casepar s ~left_:e0 ~right_:e1` |
| `qbool` | `Source.casepar_bool` | `Source.casepar_bool0` | `casepar b ~zero:e0 ~one_:e1` |

Nested `casepar` expressions can return tensors of functions. Each decision
keeps its own open arguments until the branches agree on one interface.
For a branch that permutes the functions, answers follow the chosen
permutation and questions follow its inverse. An arrow domain reverses
the direction again. For example, if the result is `(b, c, a)`, calls on
`(x, y, z)` send `(z, x, y)` to `(a, b, c)`. Each selector still goes to
its own sink exactly once.

The sealed binary forms take `left:` and `right:` witnesses of kind
`P.t`. The forms with a shared context also take `using:`. `S.one`
lets the caller write the sink type with `S.lolli`. The tensor-returning
`case` keeps its `P.t` result witness.

### Corresponding internal IR

| Term | Output and constraints |
|------|------------------------|
| `Capture(p, q, r, term)` | For `term : Γ → ((P ⊸ Q) ⊸ R)`, returns `P ⊗ (Q ⊸ R)`. Source supplies ground witnesses for `P` and `R`. Python checks that they are first-order. |
| `HandleFamily(a_tys, b_tys, k_tys, c_ty, providers, client)` | Providers have types `Aᵢ ⊸ (Bᵢ ⊗ Kᵢ)` and the client has type `Ftree ⊸ C`. The result is `C ⊗ Ktree` in provider order. Source supplies ground witnesses for each `Aᵢ` and for `C`. Python checks that they are first-order. |
| `CasePar(scrutinee_ty, result_ty, case)` | Certifies a forwarding Source case with scrutinee `B`, common result `A`, and boundary `(B ⊸ one) ⊸ A`. |

Capture and handling connect typed ports and preserve the operands'
gates and phases. Casepar uses the coherent case lowering and connects
the sink at the through face. For Source examples, see the
[Programming Guide](PROGRAMMING_GUIDE.md). For lowering details, see the
[Compiler API Guide](COMPILER_API_GUIDE.md).

---

## Compilation (`python/src/compile/to_pytket.py`)

### compile()

Standard compilation to pytket circuit.

```python
from compile.to_pytket import compile, Compiled

result: Compiled = compile(term, materialize=False, explain=False, env=None)

# Parameters:
#   term: Term          — the term to compile
#   materialize: bool   — emit SWAP gates for wire permutations (default False)
#   explain: bool       — populate result.log with compilation trace (default False)
#   env: Env            — optional dict[str, (int, int)] for open terms with free variables

# Result fields:
result.circuit   # pytket Circuit
result.perm      # WirePerm (final wire permutation)
result.log       # List[str] if explain=True
```

---

## Permutations (`python/src/core/perm.py`)

```python
from core.perm import WirePerm, identity, compose, inverse, is_involution, decompose_involution

p = WirePerm([1, 0, 2])      # new_to_old mapping
e = identity(n)              # Identity permutation
q = compose(p2, p1)          # Composition
inv = inverse(p)             # Inverse

old_idx = p.apply_new_to_old(new_idx)
```

### Involution Functions

```python
from core.perm import is_involution, decompose_involution

# Check if permutation is involutive (p ∘ p = id)
is_involution(p: WirePerm) -> bool

# Decompose involution into disjoint transpositions
# Requires: is_involution(p) == True
decompose_involution(p: WirePerm) -> List[Tuple[int, int]]
```

**Example:**
```python
p = WirePerm([1, 0, 3, 2])   # Two swaps: (0,1) and (2,3)
assert is_involution(p)
swaps = decompose_involution(p)  # [(0, 1), (2, 3)]
```

---

## Type Checking (`python/src/typing_/check.py`)

```python
from typing_.check import type_of, assert_well_typed

dom, cod = type_of(term)     # Get domain and codomain
assert_well_typed(term)      # Raises TypeCheckError if invalid
```

---

## Example: Complete Workflow

```python
from lang.types import Q, Ten
from lang.terms import Seq, H, CX
from compile.to_pytket import compile

# Build term
ty = Ten(Q(), Q())
bell = Seq(H(0, ty), CX(0, 1, ty))

# Compile
result = compile(bell)

# Inspect
print(f"Qubits: {result.circuit.n_qubits}")
print(f"Gates: {result.circuit.n_gates}")
for cmd in result.circuit.get_commands():
    print(f"  {cmd}")
```

---

## Example: Exponential of Involution

```python
from lang.types import Q, Plus
from lang.terms import TwistPlus, ExpInvolution
from compile.to_pytket import compile

# TwistPlus(Q, Q) is involutive: swap ∘ swap = id
ty = Plus(Q(), Q())
twist = TwistPlus(Q(), Q())

# exp(i * 0.5 * twist)
term = ExpInvolution(theta=0.5, body=twist, ty_total=ty)
result = compile(term)

# Produces ExpSwap gates for each transposition in the permutation
```

---

## Invariants

1. **Tensor structurals = pure permutation** — no gates, only wire reordering
2. **Sum structurals = symbolic tag rewrites** — tracked in TaggedPerm, lowered late
3. **No SWAPs by default** — only with `materialize=True`
4. **Gates are reindexed** — through `WirePerm.apply_new_to_old()`
5. **Deterministic** — same AST → identical circuit
6. **Involution certification** — ExpInvolution verifies π² = id at compile time

---

## Test Coverage

~620+ tests across Python (pytest) and OCaml (dune test + newtests).
