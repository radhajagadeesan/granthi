# Granthi Compiler API Guide

> **Internal.** This documents compiler-facing layers (Raw/Bridge/Python
> IR), which are not the public v1.0.0 user interface and not promised
> stable.  Users should start at `PROGRAMMING_GUIDE.md`.

This guide is for developers extending or embedding the Granthi compiler. It explains the Python core API, compilation functions, and higher-order compilation hooks.

For surface language programming, see `PROGRAMMING_GUIDE.md`.
For IR architecture details, see `IR_DESIGN.md`.

---

## Linearity Checking Warning

> **⚠️ CAUTION: The Python Core API does NOT perform linearity checking.**
>
> ### What Python Checks
>
> The Python compiler **DOES** perform:
> - **Type checking:** Domain and codomain types must match in sequential composition
> - **Wire bounds:** Gate indices must be within the ambient type's width
> - **Structural signatures:** Twist, Assoc, Dist have correct input/output types
>
> ### What Python Does NOT Check
>
> The Python compiler **DOES NOT** perform:
> - **Linearity:** Variables can be used zero times (weakening) or multiple times (contraction)
> - **Context splitting:** The same variable can appear in both sides of a tensor
> - **Unused detection:** Bound variables that are never referenced are silently allowed
>
> ### Consequences
>
> Ill-formed terms compile and produce circuits, but those circuits are **semantically incorrect**.
> For example:
> ```python
> # WRONG: x used twice - compiles but produces incorrect circuit
> Pair(Var("x", Q()), Var("x", Q()))
>
> # WRONG: y never used - compiles but loses information
> LetPair("x", "y", Q(), Q(), pair, Var("x", Q()))
> ```
>
> **The Python compiler trusts that linearity has been verified externally.**
>
> ### Recommendations
>
> 1. **Generate from OCaml:** Use the OCaml surface language (runtime checking) or
>    Linear GADT module (compile-time checking), then bridge to Python.
>
> 2. **Combinator style:** Avoid explicit variables. Use `Seq`, `TenTerm`, `Case` etc.
>    directly on gates and structural operations.
>
> 3. **Manual verification:** If constructing terms with Var/LetPair, carefully audit
>    that each variable is used exactly once.
>
> See `ocaml/test/test_src_conformance.ml` for the conformance test suite. Linearity rejection tests
> (T3, T6, T8, T10, T12, T14, T15) apply **only to OCaml**, not Python.

---

## Overview

The compiler has two entry points:

| Entry Point | Language | Use Case |
|-------------|----------|----------|
| Surface language | OCaml | User programs with natural syntax |
| Core API | Python | Programmatic AST construction, compiler embedding |

Both produce identical circuits via the same compilation pipeline.

---

## Core API: Types

```python
from lang.types import Q, Unit, Ten, Plus, Arrow, Dual, width

q = Q()                 # Qubit (width 1)
u = Unit()              # Unit (width 0)
qq = Ten(Q(), Q())      # Q ⊗ Q (width 2)
s = Plus(Q(), Q())      # Q + Q (width 2: 1 tag bit + 1 shared payload)
f = Arrow(Q(), Q())     # Q ⊸ Q (width 2: argument + result wires)

w = width(qq)           # Returns 2
w = width(s)            # Returns 2
w = width(f)            # Returns 2
```

### Arrow Type (Linear Function)

Function types `A ⊸ B` are first-class in Python:

```python
from lang.types import Arrow, Q, Ten, width

Arrow(Q(), Q())              # Q ⊸ Q — width 2
Arrow(Ten(Q(), Q()), Q())    # (Q⊗Q) ⊸ Q — width 3
Arrow(Arrow(Q(), Q()), Q())  # (Q⊸Q) ⊸ Q — width 3
```

A function is a **wire bundle**: width(A) argument wires + width(B) result wires.

### Sum Encoding (Option B: Log-Tag + Shared Payload)

Sum types use flat log-sized tag register with shared payload:
- Binary `Plus(A, B)` has width = 1 + max(width(A), width(B))
- Nested sums flatten: `Plus(Plus(Q,Q), Q)` has width 3 (2 tag bits + 1 payload)
- Wire layout: `[tag_bits... | shared_payload...]`
- Tag register stores variant index (0, 1, ..., n-1)

This makes tensor structurals (TwistTen, AssocTen) compile to pure permutations.
Sum structurals (TwistPlus) emit X gates on tag bits.

---

## Core API: Terms

### Composition

```python
from lang.terms import Id, Seq, TenTerm

Id(ty)                  # Identity on type
Seq(f, g)               # Sequential: f ; g
Seq(f, g, h)            # Variadic: f ; g ; h
TenTerm(f, g)           # Parallel: f ⊗ g
```

### Gates

```python
from lang.terms import H, S, X, Y, Z, T, Tdg, Sdg, CX, CZ, CS, CH, CCX, Rz, Rx, Ry, Phase

# All gates take wire index and ambient type
ty = Ten(Q(), Q())

# Single-qubit
H(0, ty)                # Hadamard on wire 0
S(1, ty)                # S gate on wire 1
X(0, ty), Y(0, ty), Z(0, ty)  # Pauli gates
T(0, ty), Tdg(0, ty)    # T and T-dagger
Sdg(0, ty)              # S-dagger

# Two-qubit
CX(0, 1, ty)            # CNOT: control 0, target 1
CZ(0, 1, ty)            # Controlled-Z
CS(0, 1, ty)            # Controlled-S
CH(0, 1, ty)            # Controlled-H

# Parameterized
Rz(0.5, 0, ty)          # Rz(θ) on wire 0
Rx(0.5, 0, ty)          # Rx(θ) on wire 0
Ry(0.5, 0, ty)          # Ry(θ) on wire 0
Phase(0.5, 0, ty)       # Global phase e^{iφ} on wire 0

# Three-qubit
ty3 = Ten(Ten(Q(), Q()), Q())
CCX(0, 1, 2, ty3)       # Toffoli
```

### Structural Primitives

Tensor structurals compile to **pure wire permutations** (0 gates).
Sum structurals (TwistPlus) may emit X gates on tag bits.
Distributivity compiles to pure permutations (0 gates).

```python
from lang.terms import (
    TwistTen, TwistPlus,
    AssocTenL, AssocTenR, AssocPlusL, AssocPlusR,
    DistL, DistR
)

# Tensor isomorphisms (pure wire permutations, 0 gates)
TwistTen(a, b)          # a ⊗ b → b ⊗ a
AssocTenL(a, b, c)      # (a ⊗ b) ⊗ c → a ⊗ (b ⊗ c)
AssocTenR(a, b, c)      # a ⊗ (b ⊗ c) → (a ⊗ b) ⊗ c

# Sum isomorphisms (TwistPlus emits X gates on tag bits)
TwistPlus(a, b)         # a + b → b + a (X gates on tag bits)
AssocPlusL(a, b, c)     # (a + b) + c → a + (b + c)
AssocPlusR(a, b, c)     # a + (b + c) → (a + b) + c

# Distributivity (pure permutations, 0 gates)
DistL(a, b, c)          # (a + b) ⊗ c → (a ⊗ c) + (b ⊗ c)
DistR(a, b, c)          # a ⊗ (b + c) → (a ⊗ b) + (a ⊗ c)

# Inverse distributivity (pure permutations, 0 gates)
UndistL(a, b, c)        # (a ⊗ c) + (b ⊗ c) → (a + b) ⊗ c
UndistR(a, b, c)        # (a ⊗ b) + (a ⊗ c) → a ⊗ (b + c)
```

### Higher-Order Terms

Function types in the Python core are represented through higher-order terms:

```python
from lang.terms import Lam, Apply, FunVar, Feedback

# Lambda abstraction: λx:A. body
# Boundary exposure: x is bound to width(dom) input wires
Lam(name, dom, cod, body)

# Function variable (for substitution)
FunVar(name, dom, cod)    # Variable x : dom ⊸ cod

# Function application
# Boundary splicing: connects argument wires to function's input slot
Apply(f, arg)

# Feedback (reserved for future use)
Feedback(k, body)         # Loop k wires back (not currently compiled)
```

### Full Source Language Terms

For building terms with explicit variable binding:

```python
from lang.terms import Var, Pair, LetPair

# Variable reference: identity on variable's wire range
Var(name, ty)             # x : A (looks up wire range in env)

# Tensor introduction: (t, u) : A ⊗ B
Pair(fst, snd)

# Tensor elimination: let (x, y) = t in u
# Binds x to first width(A) wires, y to next width(B) wires
LetPair(x, y, ty_x, ty_y, pair, body)

# Case expression: case scrut of inl x => left | inr y => right
# Quantum: both branches execute coherently via controlled gates
CaseExpr(scrut, x, y, ty_x, ty_y, left_body, right_body)
```

**Example: Destructuring a pair**
```python
from lang.terms import Var, Pair, LetPair, Id, H, Seq
from lang.types import Q, Ten

# let (x, y) = id : Q⊗Q in (H(x), y)
pair_term = Id(Ten(Q(), Q()))
body = Pair(
    Seq(Var("x", Q()), H(0, Q())),  # Apply H to x
    Var("y", Q())                    # Keep y unchanged
)
lp = LetPair("x", "y", Q(), Q(), pair_term, body)
```

Compilation tracks an **environment** mapping variable names to `(start, width)` wire ranges.

**A lambda in a value position is a retained value.** The emitter has one
representation of a function value: a retained fragment (`_FragCont`, made
by `_retain_lambda_handle`) whose carrier is chosen by its consumer. A
`Lam` placed as a pair component is retained and realized on free wires at
its slot (`_realize_handle`, with the typed cut `_publish_realized_value`:
its context factors in, the `[dom | cod]` carrier out). An eager lambda
operand of an abstract head (`g (λt. S t)`, `r (λt. (y, t); CX)`) is
retained and realized on the head's own domain slot, exactly as a retained
value `r k` is -- the head's question line is the value's input, its answer
position the value's output -- so the body is never drawn onto whatever
lines happen to sit at the operand's slot, and the application cut's
operand factor names the lines that actually enter. Only an application
head that is itself a `Lam` (a β-redex) and the root of a program are drawn
directly. `python/tests/test_lam_value_in_pair.py` pins the pair case
against the value-last layout; `test_lam_direct_boundary.py` the operand
case.

### Continuation Family: `Capture` and `HandleFamily` (internal IR, typed cuts — reachable from Source, 2026-12-08)

The paper's capture `d_{P,Q,R} : ((P ⊸ Q) ⊸ R) → P ⊗ (Q ⊸ R)` and the
handling family `e_n` have internal IR nodes, issued by the sealed Source
operations `Source.capture` and `Source.Family.run` (and the
`let%handle` surface that elaborates to the latter), which hold the
ground witnesses (`Source.Ground.t`). Over the bridge they travel as

```text
Capture      { node: "Capture", p, q, r, term }
HandleFamily { node: "HandleFamily", a_tys, b_tys, k_tys, c_ty, providers: [...], client }
```

with structural `Rep` types and the operand terms; `ocaml/bridge.py`
decodes every child in its own local type and wire context (as `Apply`
and `LetPair`) and refuses an empty family or unequal type arrays. The
Source side lowers an opaque family operand (not a literal pair) through
fresh typed `LetPair` projections, and an explicit right-nested
`Family.both` descriptor keeps the client's own tensor association (the
checker accepts the client's domain when its outer tensor leaves, in
order, are the declared interfaces) and reassociates the node's left-comb
extras to the descriptor's shape by typed projections, `C` on the left.

```python
from lang.terms import Capture, HandleFamily, left_tensor

# d_{P,Q,R}(a) : P ⊗ (Q ⊸ R)        a : Γ → ((P ⊸ Q) ⊸ R), P and R ground
Capture(p, q, r, a)

# e_n(u_1, …, u_n, client) : C ⊗ Ktree   u_i : A_i ⊸ (B_i ⊗ K_i), A_i and C ground
# client : Ftree ⊸ C with Ftree = left_tensor(A_i ⊸ B_i), Ktree = left_tensor(K_i)
HandleFamily(a_tys, b_tys, k_tys, c_ty, providers, client)
```

`typing_.check` re-checks the constructor shapes and refuses a
higher-order `P`, `R`, `A_i` or `C` (the paper's obstruction); a
first-order type is the necessary condition, the ground witness itself
belongs to the Source layer.

**The operations are typed wiring plans.** `d` and the family supply
only port pairings; Granthi performs no gate algebra. The pairings, with
`X = (P ⊸ Q) ⊸ R`, `Y = P ⊗ (Q ⊸ R)`, `U_i : A_i ⊸ (B_i ⊗ K_i)`,
`O = C ⊗ Ktree`:

| Operation | Matched typed ports |
|---|---|
| `Capture` | `X.dom.dom ↔ Y.left`, `X.dom.cod ↔ Y.right.dom`, `X.cod ↔ Y.right.cod` |
| `HandleFamily`, each provider `i` | `client.dom[i].dom ↔ U_i.dom`, `U_i.cod.left ↔ client.dom[i].cod`, `U_i.cod.right ↔ O.right[i]` |
| `HandleFamily`, once | `client.cod ↔ O.left` |

Paths match recursively: tensor children preserve polarity and order; an
arrow reverses polarity in its domain. For an **abstract** operand (a
variable, or a spine headed by one) the pairing is realized by a scoped
typed port table (`ports`): the operand's wire bundle is indexed by type
path, and each connection delivers a source bundle to the matching
port. The neutral readout `λa. let (p,k) = d(a) in k (H p)` therefore
agrees with the ordinary application `λa. a (λy. H y)` (both
`[1, 0, 3, 2]`), and both inverse laws at widths `(Q, Q⊗Q, I)` and
`(I, Q, Q⊗Q)` are the six-wire identity `[3, 4, 5, 0, 1, 2]`.

**Coherent cases are lowered per alternative.** When a `Source.case`
shares handled interfaces across its arms, each arm becomes an
arm-local `HandleFamily` over the same providers (their context used once
per sector, as the case rule requires), and the arms are prepared and
joined by the coherent block planner (`_cs_prepare_branch`,
`complete_branch`, `plan_use_block`) under the original tag; the result
`tag ⊗ (C ⊗ Ktree)` is reassociated by typed projections to
`(tag ⊗ C) ⊗ Ktree`. Providers may run in different orders per arm, be
handed to abstract functions, or be opaque. The shared-call schedule
(`_emit_coherent_shared_call`) is kept as an optimization when one common
call serves both arms. On exit the block's result sits at **its own
slot**, a live binding the block neither read nor produced (a sibling pair
component in `(y, case b {v | v})`, a retained value's question beside
`k (case …)`) keeps the position it had, and the wires the block consumed
(its tag, the owned context, its inputs) and the spares follow in
`Frame_{delta,K}`'s constructor ordering as before (`Emit-CS exit`).

**One scope-import rule for retained values.** A retained value never
crosses a scope as wires. Wherever a derivation takes a value out of the
scope that holds it -- into a coherent alternative (`_emit_case_with_handles`,
`_emit_coherent_block_arms`), into a retained lambda
(`_retain_lambda_fragment`), into a nested provider -- the inner compilation
is given one *import record* per value (`compile(_fragments_in=…)`): the
value's pending commands and undischarged phase, its typed captured
context (each component addressed to the inner scope's own wires), its
open ports, the port tables it owes deliveries into (`port_targets`, the
same logical port and provider identities as the enclosing scope), and the
enclosing providers it calls (`iface_calls`, with the answer plan for a
callable answer). The inner scope binds the value under an internal
`Deferred` variable -- typed by the function; its judgment's domain is the
context it names (the inner scope's own lines for those components) and it
adds no wire of its own -- with its own mutable copy of the record, so one
alternative can never spend another's ports. What the inner scope did to the imported identities
is exported back when it closes (`_artifact_sink["port_views"]`,
`"proxy_exports"`, `"frozen"`): cells of an imported port table that
changed are settled into the enclosing table, an enclosing provider's extra
that the inner scope obtained is exported to the enclosing interface, and a
value the inner scope did not consume is **frozen**. `_settle_scope` applies
the exports at the end of the value's run in the enclosing scope.

**Enclosing interfaces are one logical resource.** An enclosing handled
interface that an imported value calls, or that a provider of an
alternative-local family names (transitively through the providers those
interfaces run, `_scope_ifaces`), is imported into every alternative as a
**proxy under its enclosing identity** (`_fragments_in["ifaces"]`, keyed by
the interface object, with a zero-wire **alias** in the alternative's term,
`Deferred(name, A ⊸ B, ctx)`, so no alternative claims the interface's
wires). A call is **discharged** inside an alternative when the alias is
applied there (directly in a provider body, or by an imported value applied
in the arm): the aliased provider's own physical resources then enter the
alternative with the call -- they are the alias's or the value's
`Deferred.ctx` judgment, each owner once -- and its extra leaves on the
common boundary as an export leaf, presented as a **projection of the
call's egress** (`Export(kind="extra")`: a dimension-1 ingress, the result
descending from the call's receipt, `_HandledIface.export_cut`). A call
owed only by a lambda the alternative returns stays with the enclosing
owner: the frozen record carries the obligation by identity
(`iface_calls` keyed by proxy id), `_rehost_frozen` restores it against the
enclosing interfaces (`hosts`), and the call runs when the re-hosted value
is applied after the case, reading the provider's resources from the scope
that owns them. The discharge cut of a retained value lists the provider
resources its owed calls consumed, transitively, beside the argument and the
value's own context (`_reachable_ifaces`, `_binding_factors`).

**Port views across an alternative.** A port table an imported value
delivers into is imported as a view; its export (`Export(kind="port")`)
presents, per cell: a cell still holding the line it was imported with and
consumed by no cut of the alternative as a context binding the alternative
routes out (an ingress factor), a cell the alternative delivered into as a
projection of the delivering cut (no ingress), and the line a delivery
**displaced** -- the port's previous line, spent -- beside them, so the
alternative's two polarities balance. A cell whose line the value returns
as its result is spent by the application (`_apply_fragment_fc` clears it)
and is not part of the view. After the block the enclosing table takes the
common lines for its open cells, the displaced lines stay spent, and spent
cells are cleared.

**Freezing and re-hosting.** A retained value that leaves a coherent
alternative unconsumed -- an extra returned from the case, applied to the
returned tag, used in a later case, handed to an abstract head, captured, or
fed to a nested family -- is frozen per alternative (`Freeze`: the value's
live context lines are presented, typed, on the common output boundary; its
commands and ports are recorded under a leaf id), and after the block the
enclosing scope re-hosts ONE retained value from the alternatives' records
with its context on the common lines (`_rehost_frozen`, restoring
`port_targets` and `iface_calls`). Its commands are drawn once, where it is
actually consumed: `k b_out` flips the returned tag after the selection;
`(c, k)` realizes the eager lambda layout at the export; `r k` realizes it
on the abstract head's own domain slot; a later case imports it into its
alternatives again. There is no syntactic consumer plan: the body after the
case is compiled as it is written, and the typing rules decide where each
connection is made. So
`let ((tag, ans), (kf, kg)) = … g (f x) | f (g x) … in (…, (kf y, kg z))`
is `diag(ZH, HZ) ⊗ X ⊗ S` exactly, with the extras' gates after the
block, drawn once each; an extra applied *inside* an alternative has its
gates under that sector's tag.

**A retained value in a coherent case's shared context** (`case b2 {k w |
k w}` with `k` a handle) is not packed with the context. The case is
rewritten with the value's live context lines as typed components (only the
lines its commands still act on, `_relevant_lines`), each alternative
imports the value under a `Deferred` variable with its own record (above),
and applies or freezes it where its derivation does, under its own tag; the
value is consumed once on every path. A value that owes deliveries into
enclosing ports or calls of enclosing providers travels with those
obligations (the alternative's record delivers into the same port table and
calls the same provider through a scoped proxy, `_HandledIface`); as an
optimization, when both alternatives apply such a value on one shared port
the application is scheduled once in the enclosing scope
(`_emit_coherent_shared_call`).

**Deferred provider calls with callable answers.** A retained computation
that calls an enclosing interface whose answer `B` is (or holds) a
callable records, per callable leaf, the question the computation
delivered into that leaf's domain port and the leaf's answer lines
(`iface_calls` carry a `b_plan`); when the value is connected the provider's
issued answer tree is consumed by those ports -- `u z = (λl. H l, z)` under a
capture puts `H` on `y` and returns `x` as `K`. A recaptured continuation
keeps the deliveries its outer value owed (`carried_targets` become the
merged value's port targets).

**A retained value handed to an abstract head** (`r k` with `k` a handle)
is realized on the head's own domain slot — the head's question line is
the value's input, the answer position its output — exactly as the eager
lambda operand `r (λt. S t)` is compiled onto the head's carrier, and the
application's egress-by-roles rule then publishes `[result, operand]`.

**Port lineage.** Every delivery into a port cell is recorded
(`port_lineage`); a retained computation's hole ports are read from the
lineage of its binder's cells in the sub-compilation, not from a syntactic
search for a direct call. A fragment may name an outer retained
continuation: the outer value is IMPORTED into the fragment's compilation
by the scope-import rule above (its pending commands and undischarged phase
act on the fragment's lines, its flushed upstream is never replayed, its
owed deliveries and provider calls travel with it), and the fragment's
exports settle the outer scope when the fragment runs. A fragment may
call a **handled interface of the enclosing family** (`let%handle f = u in
let (p,k) = d(λh. f (h x)) in k p`): the interface is an abstract function
on scratch lines inside the value, the lines it delivers into the
interface's argument port are recorded (`iface_calls`), and when the value
is connected the providers run on them in dependency order (`g (f (h x))`
runs `f`, binds its answer, then `g`) — on the enclosing binder's own
port, re-opened, so the call pairs the two ports by identity and routes
exactly like the direct `f x`. The retained computation's `[dom | cod]`
bundle is read from the tracked binder's recorded slot and the body's
actual result lines (`lam_layouts`), never from the whole egress, so an
enclosing provider's leftover line is not mistaken for a slot.

**One result representation.** Every continuation producer (`Capture`,
`HandleFamily`, a handled call) issues a `ContinuationResult` whose
tree is `Placed(face) | Retained(handle) | Tensor(left, right)`:

- a **placed** component is data on wires, with a `CutFace` issued at the
  producer and referenced (never copied) by the record — transported at
  materialization with the artifact;
- a **retained** component is a lambda value kept as a *handle*: a key in
  the value environment with no wires, carrying its retained fragment
  (the value's commands over scratch lines with its captured context
  typed) and, when its parameter is an arrow applied once directly inside
  it, the hole's recorded question/answer ports.

`LetPair` over a continuation node projects the tree by typed identity:
a placed child by its face, a retained child as a handle in the body's
environment. The elimination publishes its **own real cut**
(`letpair:capture`, `letpair:handle-family`, `letpair:result-tree`):
ingress = the producer's presented ingress factors beside every other
live context line the body reads from the environment, each a typed
factor on its binder's wires; egress = the body's own egress chart, with
the body's result face inherited. So `let (r,k) = e_1(u, λf. S (f x)) in
let (s,aout) = k t in …` compiled with live `x, a, t` presents all three
input wires (eight codes), with `t` its own factor; nothing is copied from
the producer alone. A node consumed by position (a lambda body, a pair
component, the root) exports itself: every retained child is realized on
a fresh `[dom | cod]` carrier and the egress is one chart of the placed
faces and realized carriers in tree order
(`capture:result:exported`, `family:result:exported`). Lines a producer
consumed and still owns (an abstract provider's slots, the head a client
applied) leave its boundary as **typed spent factors** carrying their
original codes, one per consumed leaf of the context bundle
(`_spent_factors`: a `D3` slot keeps three codes on two wires), so both
polarities count the same states — `λu g. let%handle f = u in H (g f)` at
`u : D3 ⊸ (Q ⊗ Q)` balances at 144, never the 256-state product. Let-shells float
in the normalizer (`let (x,y) = (let (a,b) = M in N) in B →
let (a,b) = M in let (x,y) = N in B`), so a result pair under shells
reaches its elimination directly. Handles are distinct identities even at
zero width (`K : I ⊸ I`).

**Applying a retained value — the `appcut:beta` model.** `k x` for a
handle `k` binds the argument's wires to the fragment's open input lines,
emits every command now connected (per-line order preserved, so for
`a = λh. H (h (H x))`, `let (p,k) = d(a) in k (Z p)` emits
`H; Z; H` on the one live line), and publishes the application's real
cut (`appcut:retained`): ingress = the actual argument's recorded
ingress lifted from its placement with lineage, beside the value's
captured context as typed factors on their live lines — a scatter
schedule by `par`, a **relational** argument (a `JoinRoute`, the
correlated states of a coherent block) by `frames.relational_product`,
which extends every recorded row by the context factors' codes and keeps
the row ancestry, faces, transport and substitutions (the same product
`tensor_splice` uses for a relational body); egress = the computed
result, one factor typed by the codomain with an issued result face. The same rule serves `(g x) f`: the handled call `g x` issues a derived
cut whose result is a **retained** typed record (a zero-wire factor typed
by the arrow, naming the handle), and the enclosing application consumes
that record, connecting `f` to the retained value's question/answer
ports. A higher-order extra `K_i` returned as a pair component, directly
or through a `LetPair` shell, is retained the same way. An interface
handed to an abstract head is delivered to that head's typed ports
(`appcut:interface-delivery`); an abstract client receives every
interface on its ports and its result is read off its result port.

**Coherent cases on the same cuts.** The `Source.case` lowering
`(ctx, tag); DistR; PlusMap(L, R); UndistL` whose shared context carries
one handled interface is compiled as: the common call joined **where its
argument is bound** (the case site, after any preceding `let` such as
`let (b1,x1) = CX(b,x)`), the join being by **bound port identity** (both
alternatives name the same context component); every other live context
component (`((f, x), y)` with `y` untouched or used by one alternative) is
carried through both alternatives as a typed projection of the post-call
context; when the alternatives prepare the argument differently, their
preparations run first as a tag-controlled case producing the argument,
then the common provider once, then each alternative's post-call work
under its own tag; the extra leaves the case once. The case occurrence
publishes the same elimination cut as `LetPair` (`seq:coherent-shared-call`):
the first stage's ingress beside the carried context and the tag, the
post-call case's egress with its face. A branch's relative phase stays under its tag
(`Z X Z X (f x)` on one branch is `Z` on the tag; `|+⟩_b|000⟩ ↦
|−⟩|+⟩|00⟩`). `python/tests/test_continuations_spike.py` pins all of this
with exact (phase-included) operators in both permutation modes;
`docs/LIMITATIONS.md` §12 lists the named refusals.

### Exponentials of Involutions

For a structural involution `P : A → A` where P² = id:

```python
from lang.terms import ExpSwap, ExpInvolution

# exp_i(θ, P) : A → A where P : A → A is involutive
# Typing: if P : A → A and P² = id, then ExpInvolution(θ, P) : A → A
ExpInvolution(theta, body, ty_total)

# Atomic exponential of SWAP (building block)
ExpSwap(theta, i, j, ty_total)  # exp(iθ · SWAP) on wires i, j
```

**Type signature:**
```
ExpInvolution : (θ: float, P: Term, ty: Ty) → Term
  where P : A → A and P² = id
  result type: A → A
```

At compile time, `ExpInvolution`:
1. Compiles body P to a unitary matrix U
2. Verifies U is involutive (U² ≈ I)
3. Computes `M = cos(θ)·I + i·sin(θ)·U` via direct unitary synthesis
4. Emits the result as a `Unitary1qBox`/`Unitary2qBox`/`Unitary3qBox` (up to 3 qubits)

---

## Permutation Module

```python
from core.perm import WirePerm, is_involution, decompose_involution

# Create permutation
p = WirePerm([1, 0])    # Swap wires 0 and 1

# Check involution
assert is_involution(p)  # p ∘ p = identity

# Decompose into transpositions
swaps = decompose_involution(p)  # [(0, 1)]
```

---

## Compilation

### Basic Compilation

```python
from compile.to_pytket import compile, Compiled

result: Compiled = compile(term, materialize=False, explain=False, env=None)

# Parameters:
# term         — the Term to compile
# materialize  — if True, emit SWAP gates for wire permutations
# explain      — if True, populate result.log with compilation trace
# env          — optional Env (dict[str, (int, int)]) mapping variable names
#                to (start_wire, width) for open terms with free variables

# Result fields:
result.circuit          # pytket Circuit
result.perm             # WirePerm (final wire permutation)
result.log              # List[str] if explain=True
```

### Higher-Order Compilation

Higher-order terms (Lam, Apply, FunVar) are compiled directly via **cup/cap wiring**:

- A function `A ⊸ B` is physically width(A) + width(B) wires
- `Lam` exposes argument wires as input boundary
- `Apply` connects argument wires to function's input slot (boundary splicing)

```python
from compile.to_pytket import compile

# compile() handles higher-order terms directly
result = compile(lam_apply_term)
```

#### Nested Apply Chains (curried β-reduction)

For curried application `Apply(Apply(...(Apply(Lam(x_1, Lam(x_2, ... Lam(x_n, body))), v_1)...), v_n)`,
the compiler fully β-reduces the chain in one pass via `_peel_apply_chain`.
This produces `body[v_1/x_1, ..., v_n/x_n]` and avoids mixing β-reduction
with boundary-splicing at different levels (which would cause wire-layout
mismatches).

Bailout: if any inner Lam doesn't actually reference its bound variable
(checked via `_contains_var`), the chain reduction stops to protect
deferred-Lam semantics for terms like qswitch/select_2 that store
function values in Pairs for later use.

#### Deferred Lam Propagation through PlusMap Branches

When a function value is bound by an outer `Apply(Lam(f, body), value)`,
the compiler stores the value in `term_env[f]` and tracks its physical wire
positions in `deferred_fns`. When an inner `PlusMap` or `NPlusMap` branch
references `Var("f")`, the open-branch path:

1. Detects free variables via `_ordered_free_vars`.
2. Substitutes deferred Lam terms via `_substitute(branch, name, lam)`.
3. Normalizes (`_normalize`) the substituted branch.
4. Sub-compiles with a fresh env, then emits commands under multi-control.

This mechanism handles arbitrarily nested PlusMap/NPlusMap without losing
deferred values. It's the same code path for binary `PlusMap` and n-ary
`NPlusMap` — making the two semantically equivalent for n=2.

#### Wire-Level Identity (`WireIdentity`)

For type coercions where the bit-level encoding is unchanged but the
Granthi type interpretation differs (e.g., `n_dist` / `n_factor` for n-ary
sums), the `WireIdentity(dom, cod)` Term compiles to zero gates. The type
checker requires `width(dom) = width(cod)`.

### Post-Compilation Output Optimization (opt-in)

`backends/optimize.py` is a separate, opt-in backend stage that runs
**after** one successful `compile(..., materialize=True)` and rewrites a
fresh copy of the final pytket circuit using standard pytket passes.  The
compiler is never re-entered and its evidence is never touched: frames,
ports, selected boundary, provenance, coherent-sharing certificates, and
the audit registries describe the single compilation and are retained
untouched on `OptimizedOutput.source`.

```python
from compile.to_pytket import compile
from backends.optimize import optimize_compiled, full_cx_config

compiled = compile(term, materialize=True)          # exactly once
optimized = optimize_compiled(compiled, config=full_cx_config())

assert optimized.source is compiled                 # compiler evidence
circuit = optimized.circuit                         # selected output
phase = optimized.global_phase                      # == float(circuit.phase)
report = optimized.report.to_json()                 # auditable, JSON-primitive
```

**Semantic contract.** A transformed circuit is accepted only when its full
ambient operator equals the source's **exactly** — `rtol=0`, including global
phase and wire order.  Granthi distinguishes `(iX)(iX) = -I` from `+I`, and a
phase that is global on an isolated payload becomes relative once the payload
is controlled or placed in an additive block, so no up-to-phase oracle is
used anywhere in this stage.  Every candidate's implicit qubit permutation is
made explicit (`RemoveImplicitQubitPermutation`) and asserted identity before
it is scored; the optimizer never writes a QPL `WirePerm` or transports a
frame.

**Version 1 (`qpl-pytket-output-optimization-v1`).**

- Portfolio `full_exact_cx_v2`: 35 transformed attempts (18 base profiles
  and 17 early-`DecomposeBoxes` variants) in a fixed normative order, each
  started from a fresh copy of the source.  Hard-excluded passes
  (`PauliSimp`, `CliffordResynthesis`, `ZXGraphlikeOptimisation`,
  `RemovePhaseOps`, state-specific simplifiers, mapping/routing, …) cannot be
  registered.  `OptimisePhaseGadgets` is exact but, in pinned pytket 2.11,
  returns a different gate realization on every process; it is held in
  `NONREPRODUCIBLE_PASSES` and cannot be registered either, so the selected
  circuit for a given source is byte-identical across runs **on one
  machine**.  Across machines it is not: the remaining synthesis passes
  resolve floating-point ties differently on different CPUs, so two
  machines can select two different gate realizations of the same exact
  unitary (observed 2026-12-07 on identical pytket wheels).  This is why
  demo goldens print the optimized circuit in a delimited block that
  `artifact/reproduce.sh` checks by its oracle verdict rather than by
  bytes (the 43-attempt
  `full_exact_cx_v1` table of the design handoff, which included it, was
  never released).
- Target `cx_tk1_v1`: the scoring baseline (a finalized copy of the source)
  and every candidate are lowered to `{CX, TK1}` by one common finalizer
  before scoring, so counts are never compared across bases.
- Cost model `cx_tk1_lex_v1`: lexicographic
  `(n_2qb_gates, depth_2q, n_gates, depth)`.  The minimum over the scoring
  baseline and all accepted candidates is selected; the scoring baseline
  wins every tie; equal transformed scores break on `attempt_index`.
- Verification `strict_exact_matrix`: the only policy.  The exact oracle is
  admitted only for `n ≤ 10` qubits within the allocation budget, checked
  before any `get_unitary()` call.  An over-cap circuit (the sealed census
  contains one: `qswitch_eta_sealed`, width 14) receives no transformed
  winner: the untouched source is returned with `target_satisfied=False`
  and 35 `verification-unavailable` records, or, under
  `failure_policy="raise_if_no_validated_target"`, a typed
  `NoValidatedTargetError` carrying the source and the report.
- The report records the pytket version, the full configuration, the source
  fingerprint (SHA-256 over canonical JSON with box UUIDs stripped), one
  ordered record per attempt with pass parameters, permutation repair
  before/after, box-decomposition counts, the exact-unitary error, and the
  deterministic winner.  Reproducible runs contain no wall-clock fields.

A candidate pass exception, predicate failure, command-growth-limit breach,
target-invalid gate, or exact mismatch rejects that candidate only; the
portfolio continues.  A breach of the optimizer's own invariants (source
mutation, registry mutation) raises `OptimizerInvariantError` under every
policy.  The audited standard-pass ("TCB") policy and the operational
candidate timeout are deferred to a later schema version and are rejected
as configuration errors in version 1.

**From OCaml.** `Qpl_surface.Bridge.optimize_output := true` makes
`Bridge.compile`, `compile_show`, and `compile_show_materialized` send the
bridge opt-in (and `materialize: true`), so the printed gates, gate count,
and permutation describe the selected circuit.  `eq_circ`,
`compile_framed`, and the involution/control verifiers never optimize.
Every shipped demo sets the switch at its entry point; test harnesses
leave it `false`.

Tests: `python/tests/test_output_optimization.py` (configuration, input,
immutability, exact-phase, permutation, portfolio, selection, failure,
import, and bridge gates) and
`python/tests/test_output_optimization_source_census.py` (every sealed
Source fixture, coherent-sharing certificate preservation).  Both carry the
`optimization` marker and are skipped by default for speed; pass
`--run-optimization` (or set `QPL_RUN_OPTIMIZATION=1`) to run them.
`artifact/reproduce.sh` always runs them.

---

## Involution Certification (exp_i)

The compiler provides involution checking for `ExpInvolution`. The body can be any
term that compiles to an **involutive unitary** (U² ≈ I), including gate-containing
bodies (e.g., `TwistPlus` which emits an X gate, or `H` which is self-inverse).

```python
from lang.terms import TwistTen, ExpInvolution
from lang.types import Q, Ten
from compile.to_pytket import compile

# TwistTen (SWAP) is involutive: SWAP ∘ SWAP = id
swap = TwistTen(Q(), Q())
ty = Ten(Q(), Q())

# Create exp(iθ · SWAP)
term = ExpInvolution(theta=0.5, body=swap, ty_total=ty)

# Compile - verifies involution and emits Unitary2qBox
result = compile(term, materialize=True)
# Produces a single Unitary2qBox via direct unitary synthesis
```

If the body is not involutive (U² ≠ I), compilation raises an error.

**Note:** Both `TwistTen` and `TwistPlus` work as ExpInvolution bodies.
`TwistPlus` emits an X gate (tag flip) which is correctly handled by
the unitary synthesis path.

---

## Example: Building and Compiling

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

## Example: QSwitch via Core API

```python
from lang.terms import H, S, Seq, CS, CH, X
from lang.types import Q, Ten
from compile.to_pytket import compile

ty = Ten(Q(), Q())

# QSwitch(H, S): case ctrl of Left => S;H | Right => H;S
# Anti-control pattern: X; controlled-gates; X for left branch
qswitch_hs = Seq(
    X(0, ty),         # flip tag for anti-control
    CS(0, 1, ty),     # controlled-S (left branch)
    CH(0, 1, ty),     # controlled-H (left branch)
    X(0, ty),         # restore tag
    CH(0, 1, ty),     # controlled-H (right branch)
    CS(0, 1, ty),     # controlled-S (right branch)
)

result = compile(qswitch_hs)
# 6 gates on 2 qubits
```

---

## Example: Structural Operations

```python
from lang.types import Q, Ten, Plus
from lang.terms import TwistTen, TwistPlus, DistR
from compile.to_pytket import compile

a, b, c = Q(), Q(), Q()

# TwistTen: Q ⊗ Q → Q ⊗ Q (pure wire permutation)
twist_ten = TwistTen(a, b)
result = compile(twist_ten)
assert result.circuit.n_gates == 0  # No gates!
assert result.perm.new_to_old == [1, 0]  # Swaps wires

# TwistPlus: Q + Q → Q + Q (X gate on tag bit)
twist_plus = TwistPlus(a, b)
result = compile(twist_plus)
assert result.circuit.n_gates == 1  # X gate on tag
# Identity wire perm (tag flip is symbolic, lowered to X gate)

# DistR: Q ⊗ (Q + Q) → (Q ⊗ Q) + (Q ⊗ Q) (pure permutation)
dist = DistR(a, b, c)
result = compile(dist)
assert result.circuit.n_gates == 0  # No gates!
```

---

## Running Python Programs

```bash
cd quant_proto_phase01
PYTHONPATH=python/src python my_program.py
```

---

## Further Reading

- `API_REFERENCE.md` — Complete API signatures
- `IR_DESIGN.md` — IR architecture and compilation semantics
- `ocaml/demos/` — the demo suite: PPX/Source-authored programs through
  the full pipeline (e.g. `abstract_qswitch_oterm_e2e.ml`,
  `qswitch_instantiated_e2e.ml`, `source_quickstart_e2e.ml`)
- The working abstract QSwitch example is the PPX/Source program
  `cp_qswitch` (`ocaml/counterparts/surface_programs.ml`), sealed as the
  `qswitch_abstract_sealed` fixture and compiled to its 8-wire carrier
  by `python/tests/test_lam_direct_boundary.py`
