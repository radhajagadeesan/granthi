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

In OCaml Source, `Op.h` acts on `q` and `Op.h_bool` acts on `qbool`
(the two summands of `Unit + Unit`). Each lowers to one Hadamard. On a
Boolean the first column is (1, 1)/√2 and the second is (1, −1)/√2.
The PPX names are `h` and `h_bool`. A Boolean can go directly into a
coherent case, which returns the selector alongside the branch result.

```ocaml
let%source controlled_phase (arg : (qbool, q) tensor) =
  let (b, x) = split arg in
  case (h_bool b) ~zero:x ~one_:(z x)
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

**The reference lowering (`compile/cutgraph.py`).** A program that
contains a `Capture`, `HandleFamily`, or sealed `CasePar` is lowered by
one typed cut graph for the whole derivation and only then given wires.
The same graph connects ordinary public lambdas that call their function
arguments or return function values, including functions inside tensors.
A public call with an empty environment uses the same ports as a call
with the environment omitted. The lowering follows the one-rule-per-constructor
architecture: it works with logical lines and ports, finishes every
connection -- across lambda, scope and case boundaries -- before any qubit
number is chosen, and hands the result to the existing gate emitter and
frames.

`CasePar` scopes the certified binary case encoder when the common result
can have function type. The ordinary deferred sink lambda projects the
case's issued pair, applies the supplied `B ⊸ 1` to its through face, and
returns the shared result slot. That cut uses the same face matcher as
other applications. The result of the sink has zero ports, so this
packaging emits no gates.

```text
Line      a logical wire: 'input' (a root qubit), 'fresh' (an allocated
          line), 'placeholder' (an open input, bound later to the line
          that supplies it); each carries its own command timeline
Cell      a port position: the line it holds, its neutral (own) line
Command   gate / phase / swap on logical lines, under a guard (tag words)
Value     Data | Unit | Pair | Fun (open: dom port + result; closure:
          Lam + captured env; call: provider + K promise) | Promise
Sector    a coherent region: its tag words, its view of where each line
          sits, the extras it settled
```

| Constructor | Lowering |
|---|---|
| Variable | the binding's value; an abstract function is a port tree built from its type (an arrow in a domain reverses polarity: question lines, answer cells); the signed tree is followed recursively at every arrow and never flattened |
| Pair / LetPair | the ordered product of the components; projection splits a value by its declared widths |
| Lambda | a closure (the term with its captured environment); it is the same record as a root, a pair component, an operand or an exported value |
| Application | an abstract head: deliver the operand into its domain port and expose its result; a closure: lower the body with the operand bound; a family interface: run the provider where it is applied and settle its extra; a promise: a deferred application on placeholder results |
| Sequence / gate | a gate on a value in the canonical chart is one command; any other first-order morphism is a *leaf block*: compiled by the ordinary emitter, its commands imported on the block's lines, and the value's issued chart connected to the leaf's certified ingress first -- equal charts need nothing, otherwise one exact basis permutation (`align_permutation`) on the block's lines; `GlobalPhase` is a phase command |
| Capture | `X : (P ⊸ Q) ⊸ R` applied to a hole whose question is a port over `P` and whose answer is the signed value over `Q` (placeholders at data leaves, an open function at an arrow); the continuation is the open function from the answer's *sink* to `X`'s result -- a data leaf binds its placeholder, a callable leaf is a function-shaped sink whose question is what the body supplied through that arrow (the lines it delivered, or the function its operand must be) |
| HandleFamily | each interface is a call record (provider, `B`, `K`, promise); the client receives the interfaces in the declared shape and the node returns `C` beside the extras tree |
| Coherent case | the lowering consumes only a *certified case plan* (`compile/caseplan.py`), issued at the bridge boundary when the bridge builds the expansion `head; (DistR \| WireIdentity); (PlusMap \| NPlusMap); (UndistL \| WireIdentity)` of a sealed `case`, `case_bool`, `case0` or `Datatype.cases` (a term built without the bridge is certified by the same function when lowered). Each sealed encoder is matched by its EXACT shape and the scrutinee's input path is the encoder's, never read off the types (a one-label `D1 ⊗ Q` reads both ways): `DistR; PlusMap; UndistL` is `Source.case`/`case_bool` with the scrutinee right of `(context, scrutinee)`; `WireIdentity(t ⊗ Γ, ⊕ᵢ(I ⊗ Γ)); NPlusMap; WireIdentity` is `Datatype.cases` with the scrutinee left of `(scrutinee, context)`; the two-stage `PlusMap; UndistL` and `NPlusMap; WireIdentity` are the context-free `case0`/`case_bool0`/`Datatype.cases0`, whose whole operand is the scrutinee (`python/tests/test_caseplan.py` pins the four shapes and refuses the lookalikes). The plan carries the shared context type, the arm ownership of the summand tree, the common result type with the scrutinee-through ALWAYS the left output component `(scrutinee, result)` -- never inferred from which component looks like a sum, so an arm returning a `Q ⊕ Q` beside a width-zero `D1` scrutinee is read correctly -- and, per arm, the proof that the selected payload is returned untouched (`let (ctx, payload) = Id in UNPACK in (payload, body)`); each case is one *decision occurrence* (minted per case; a guard element is (tag line, bit, occurrence), so two cases selecting on one physical line are two decisions and never share a sector or a command); the sector-to-arm relation comes from the typed summand structure (`arm_groups`: the map tree is walked against the sum type, an arm owning every leaf of the summand it faces; an n-ary map has one arm per leaf) and the legal rows come from the scrutinee's ISSUED chart (its sectors' codes when it carries one -- a distributor's shared layout -- the chart's label order otherwise; an illegal row has no arm); the *selector* is read on the scrutinee's through path, disjoint from the arm's targets: the scrutinee wires whose bit is constant within every leaf when they separate the leaves (tag-only controls), the complete legal row otherwise (exact controls); one sector per selector word of each arm's leaves (a word prefix is recovered by the scheduler's merge of complementary words); the one-label datatype case has a width-zero selector and runs its sole arm with an empty guard, so `case tag : Q ⊕ (Q ⊕ Q) {left | right}` runs the right arm under 01 and under 10 without recoding the tag; each arm is lowered over the same bindings under its word and receives (context, summand payload) -- the certified Source arm encoding (`Source.make_branch`, `case0`, `Datatype.cases`: `let (ctx, payload) = Id in UNPACK in (payload, body)`, UNPACK a chain of tensor eliminations of the shared context) is the proof that the arm's action is `body` on the shared context tensored with identity on the summand, so the payload lines it is handed return to the same wires; a raw arm that acts on a grouped or non-canonically charted payload is a named refusal; the scrutinee is a through face: it is returned with its issued chart; the exit routes each arm's payload back and joins the `C` results onto one slot under the arms' words, aligning an arm whose issued chart differs from the first's onto it under its word; a function leaving the block is *completed on a common argument carrier* in every sector (its full connected boundary, captured dependencies and provider cuts included, under that sector's word) and exported as one open function whose domain port is the sink of that carrier; every port cell any arm delivered into is reconciled to one content per position; the extras the arms settled are joined likewise and settled once for the enclosing scope (a callable extra's completion may settle enclosing extras in turn, collected until none remain) |

**Faces and the one typed match.** Every data leaf of a port is a *face*
(`PortLeaf`: cells, logical type, chart). An abstract function's domain on
the public carrier is a FIXED face requiring the canonical chart of its
type; a hole's question, a continuation's or a promise's open input is a
FLEXIBLE face that adopts the chart of the producer connected to it. A
data value is a producer face and its chart is REQUIRED: `Data.frame` is
the issued chart over exactly its lines, None only while the lines are
open (a face whose chart is selected when it is supplied), or a
`Projection` of a joint chart. A value is issued the canonical chart of its
type in exactly one place -- `value_from_lines` at its typed introduction
(a program input, a question delivered into a hole) -- and no consumer
reconstructs a chart from a type: a producer that presents no chart is a
refusal, not a default. A compound value presents one joint face
(`joint_frame`: the tensor product of its components' charts, or the
parent chart when the components are projections of one joint chart). A
joint chart is split at a tensor (`split_frame`) by the producer's ACTUAL
wire selection: a wire belongs to the component whose semantic label its
bit is a function of (a constant wire fills the component still short of
its width), and the split is certified by the ORDERED rows -- the parent's
rows must be reproduced, row by row, by the components' codes placed on
their wires -- so `undist_right` at `Q, One, Q ⊕ One`, which issues
`[tag, x, payload0, payload1]`, hands the qubit to its consumer on wire 1
and the sibling its issued chart `(0, 4, 5, 6)` on wires 0, 2, 3; a chart
whose unordered support is a product but whose rows are not (`Q ⊗ Q` with
rows `0, 1, 3, 2`) and a chart with a correlated wire (a parity) yield
projections of the joint chart instead, and a projection reaching a fixed
consumer, a primitive or export componentwise is a named refusal (the
joint chart is the face). `python/tests/test_cutgraph_faces.py` pins these
chart laws. `connect` delegates every leaf to
one match (`match_face`): a fixed consumer receives the producer's lines
in its own chart, drawn as one exact basis permutation when the charts
differ (`align_permutation`); a flexible consumer adopts the producer's
chart (recorded per open line, `adopted`); a producer whose lines are
still open records the fixed consumer's requirement on the open face,
discharged on the producer's lines when the face is supplied -- through
`connect` of a continuation's sink, through a promise's settlement
(`lines_of(Promise)`, `apply(Promise)`), or, when the supplier is itself
open (a case exit's common argument), carried on to the new open lines. A
primitive is a fixed consumer of its operand: an open component is fixed
there to the canonical chart of its leaf (`fix_open_components`), and a
compound operand -- `twist_plus ⊗ id` applied to a distributed value
beside an independent qubit -- enters the leaf through its joint face, so
the distributed component's shared chart is aligned to the leaf's
certified ingress. Every fixed consumer -- an abstract port, a leaf block's
certified ingress, the ABI's export face -- is served by ONE cut transport
(`to_face`): the common register holds both issued spans, a narrower side
is extended by reserved lines held at |0> (fresh lines on the producer's
side, the consumer's own low wires on the consumer's), the words are
paired in logical row order and completed to one reversible basis
permutation (nothing when the charts agree), and a wider producer's extra
wires are left at |0> as leftovers. The match is one record (`MatchedCut`:
the register, the lines that present the consumer's face, the leftovers,
the register's post-transport chart) and it is the AUTHORITY for placement:
binding, emission and receipt publication consume it, no caller places
lines by its own `width(ty)`. A deferred supply (a continuation's open
answer, a promised result) is bound through the same match
(`bind_open_face`): when the supply's span differs from the face's
incidences, the supply is first carried onto the chart the face's fixed
consumer requires (the canonical chart of the face's type when it has
none) and the placeholders are bound to the lines the match selected --
never to a zip of raw supplier lines. The demand is compared as ORDERED
charts, equal spans included: a planner that reads an open face before it
is supplied (a coherent case planning its guards on a continuation's
answer, a primitive on an open operand) records the chart it planned on as
its demand (`fix_open_components`), and the eventual supply is carried onto
that chart before any placeholder is bound, so the planned guards read the
words they were planned on. A projected demand keeps its ordered group
through an open-to-open connection. An independently encoded component
matches on its own issued wires. A correlated tensor matches as a whole
before projecting any requested component. Every match belongs to the cut occurrence
whose connection drew it (`Lowering.owning`; a deferred callback re-enters
the occurrence that issued its requirement), and that occurrence's
receipt -- and no other's -- publishes the matched register with its
post-transport chart. A coherent case passes its
scrutinee's issued face through whatever its span (the certificate fixes
the through path; the guard reads the issued legal words), and the join
completes every arm on one common boundary -- the first arm's face on the
widest issued span. An open arm first records its demand at the certified
result type. Each arm matches onto the common chart under its own word.
A family extra settles directly in the sector that introduced it. A case
exit reconciles only the settlements from an enclosing scope. So `dist_left` at `D3, One, Q` (a
three-wire producer into a four-wire ingress), `dist_left` at `D3, Q ⊗ Q,
Q` (a five-wire producer into a four-wire ingress) and `undist_right` at
`Q, D5, D1` (a five-wire issued egress for a four-wide result, carried onto
the export face) are all wiring. A leaf's output is one value under the
leaf's WHOLE issued egress chart, whatever its span; the split at a tensor
follows the producer's wire selection and a component may occupy more
wires than its canonical width until a fixed consumer takes it. So the
distributor's shared chart (right-sector codes 8, 9, 12, 13) handed to a
continuation whose body passes it to an abstract `j : o ⊸ q` is aligned
onto `j`'s canonical port when the continuation is applied, and the final
application's receipt records the shared chart it consumed.

**Connections.** A port cell's content is recorded per sector while a case
is open (the root scope records it on the cell itself, exchanging the two
channels' lines); delivering into a cell that already holds a line in that
sector is a guarded swap into the cell's place; supplying an open input a
second time from another sector swaps that sector's line into the
placeholder's qubit, and the supplying sector's view is updated so a later
use of the displaced line finds it. A placeholder supplied once is the
supplying line's qubit (no gate). Binding a placeholder checks for wire
loops and for cycles in the unconditional command order, naming the cycle
(`python/tests/test_cutgraph_cycles.py`).

**Scheduling.** Every line records its commands in order (a tag line
records the commands it only controls as guard occurrences); a bound
placeholder's chain continues at the point of its binding, and a later
guarded supply orders the supplying sector's preparation before that
chain. Before the order is chosen, *shared-call hoisting* (an optimization
the architecture permits) merges two identical commands on the same
resolved qubits under words of ONE decision occurrence that differ only in
their last bit into one command under the common word when, on every chain
holding both, everything between them lies in a sector disjoint from the
later one's (and so commutes up to the earlier) and no guarded supply
intervenes; the merged command takes the earlier occurrence's slot on
every chain, and its guard occurrences on the released tag disappear, so a
command the exported value applies to the tag itself (`k b_out` with
`k = not_bool`) is one unguarded `X`, not a gate controlled by its own
target. Two decisions on one physical line never share a command:
`case b {x | S (H x)}` followed by `case b1 {H x1 | x1}` on the returned
tag is `diag(H, S H)` with two controlled `H`s, not `diag(H, H S)`. The
gate order is then a topological order of the dependency graph in which
commands of disjoint sectors are unordered (sectors of different decisions
on one line are not disjoint); a cycle is the named refusal "causal
schedule" with its witness. A second greedy pass merges on the chosen
order. `case b {g (f
x) | f (g x)}` with `f = H`, `g = Z` is `X; CH; X; Z; CH` -- one `Z`
serving both orders -- and `cont_coherent_k`'s shared provider is one
`CX`, one `H`.

**Charts.** A first-order leaf's issued egress chart (`Compiled.output_frame`
of the leaf's own compilation, transported by its pending routing) travels
with the value's lines (`Data.frame`), is connected to the next leaf's
certified ingress (above), survives the coherent join (the arms' charts are
aligned onto the first's under their words and the common chart is kept),
and is published through export in place of a chart reconstructed from the
type: `dist_l` on `((Q ⊗ Q) ⊕ Q) ⊗ Q` keeps the
shared layout (the narrower summand leaves the wider one's payload wire
unused), and that is the chart the program reports. `Compiled.input_frame`
and `output_frame` use the coordinates of the circuit actually returned:
with a pending route `P`, the output chart is the carrier chart transported
by `P`, so `U(G) E⁻ = E⁺ M` holds on the raw circuit and materializing the
route leaves both sides unchanged. A closed arrow value has the `I`
ingress. `Compiled.selected_boundary` is the same pair of charts
(`origin = "cutgraph:export"`, derived authority), and
`compile_with_artifacts` on a closed continuation program returns that
root artifact followed by the *issued cut receipts*: one `Artifact` per
capture result (`cutgraph:capture:result`), per family (`cutgraph:family`)
and per application of an open function or a promised extra
(`cutgraph:appcut`), each with a real `cut_id` and a derived
`SelectedBoundary` whose ingress is the typed factors read before the
cut's connections (a provider's or abstract head's carrier, a closure's
captured resources, the argument, and the provider dependencies of a
captured interface). The egress includes the issued result and the spent
ingress groups in their post-transport charts, as ambient charts in the
coordinates of the returned circuit. Each match records the physical
placement selected in its sector. A coherent join publishes its completed
face in the enclosing sector. An independent residual can be projected
from its group. A correlated residual remains linked to the declared
result on their shared coordinates. Every factor is published with its issued chart (an open face's
with the chart it adopted when supplied); a factor without one, or two
factors of one cut on one qubit, is a refusal, never a canonical codebook
synthesized from a type. A face open at the time of the cut has no
presence in the receipt: it is the cut's open side, placed by a later cut.
The receipt's `input_frame` / `output_frame` are the cut's own faces (the
`D3` family's two faces both count 144 states; the distributed argument's
receipt records 8, 9, 12, 13), never the root's; its `ingress_face` /
`egress_face` are the cut's exhaustive `CutFace`s in the face's own
coordinates on its placement, and `ingress_interface` / `egress_interface`
the `InterfaceEmbedding`s of those faces on the register. One compilation
supplies the operator and its evidence.

**Public carrier.** A closed lambda root is laid out as `[dom | cod]`,
and a curried spine `λx. λy. λg. M` exposes every binder in order
(boundary exposure); the innermost body is the program. The result's
lines occupy the cod positions in type order. A root port cell's position
shows the line delivered into it and, when that line is a root input, its
own position shows the port's displaced line (the two channels exchange
places). On the remaining curried arrow spine, a question passed through
to an argument port enters at its own typed slot, just as it would with
an explicit final binder. The receiving port is its destination. For
example, when the result is a function `Q ⊸ Q` that forwards its question
to a supplied function, the environment supplies that question at the
first result position. For a tensor containing functions, the compiler connects the
whole result to a consumer of its declared type. The consumer supplies
each function's questions at the corresponding result slots, including
the questions of a closure returned beside data. Reordering a returned
function moves its question inputs and its answer outputs together.
Every remaining position takes
the remaining qubits in ascending order; those positions are *spent* and
their order is path-dependent, which is why the oracles compare the
result positions exactly and the spent positions up to permutation. A
morphism-shaped root (`Apply(prog, Id(ty))`) compiles in place with the
result at the front.

The neutral readout `λa. let (p,k) = d(a) in k (H p)` agrees with the
ordinary application `λa. a (λy. H y)` (both `[1, 0, 3, 2]`), both inverse
laws at widths `(Q, Q⊗Q, I)` and `(I, Q, Q⊗Q)` are the six-wire identity
`[3, 4, 5, 0, 1, 2]`, `d(λh. S (g h))` and `d(g)` route alike, and a
branch's relative phase stays under its tag (`Z X Z X (f x)` on one branch
is `Z` on the tag; `|+⟩_b|000⟩ ↦ |−⟩|+⟩|00⟩`).
The [bridge suite](../python/tests/test_source_continuations_bridge.py)
checks the 92 OCaml-emitted fixtures in both routing modes. It pins exact
operators or legal basis columns with phase, as well as cut receipts and
the signed result slots of escaped higher-order values. The
[lowering suite](../python/tests/test_continuation_lowering.py) and the
[continuation regressions](../python/tests/test_continuations_spike.py)
cover additional compositions. The
[generated tests](../python/tests/test_continuation_generated.py)
compare generated programs with independently built plain references.
[Limitations §12](LIMITATIONS.md#12-continuations-and-higher-order-case)
records the named refusals and the open proof obligations.

### Lambda export frames

A lambda's selected egress (`select_frames`, the `Lam` rule) is its
`[dom | cod]` carrier with the body's **own** selected egress at the cod
positions, beside the canonical chart of the binder; the arrow's canonical
chart is used only when the body's selection is not a chart of the cod on
exactly the cod wires. The lambda's **effective** egress
(`_lam_effective_egress`, reported through the occurrence's frame override
once the body has run) uses the body artifact's effective output chart
instead -- cut transports included: `λs. λx. twist_plus (dist_left (s, x))`
enters the twist through the alignment of the distributor's shared chart to
the twist's canonical ingress and leaves through that alignment again
(`A†; X; A`), so the body's chart is the transported one, not the twist's
canonical egress. So `λs. λx. dist_left (s, x)` publishes the distributor's
shared layout (the narrower summand leaves the wider one's payload wire
unused) and the twisted program publishes the transported chart; both are
the layouts actually emitted, and every legal input column lands where the
published chart says (`python/tests/test_lam_export_frame.py`, both
permutation modes).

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

On up to three qubits, `ExpInvolution` checks U² ≈ I. At exactly
θ = ±π/2 it can emit the fully placed body circuit directly with an
additional scalar phase ±i. This keeps a basis permutation visible
when the result is used under control.

Structural synthesis changes basis to a diagonal involution, applies
phase according to the parity of its sign bits, and restores the
original basis on the same register. When a parity pivot is active on
every input, `Rz(-2a)` applies the sign phase and its scalar together,
where `a = θ/π`. A small certified candidate must
agree with the full placed generator, including padding and phase.
The compiler checks CX/TK1 counts for the standalone circuit and with
one and two positive controls. It selects the candidate if at least
one count falls and all three costs stay within the dense alternative.
Small bodies also have a unitary-box fallback for
`cos(θ)·I + i·sin(θ)·U`. Wider bodies require a structural certificate.

### Addressed Focus and Restoration

Composition records the two ends of a view separately. A gate-free
return may still reorder wires. Only the adjacent ends of two operations
share a connection. Each outside end keeps its own wire order. A joined
chart may present a product in a different row order if the chosen factors
cover every joint state on disjoint wires. The join retains its original
rows and their provenance. A projection missing joint states cannot supply
that product.

The optional typed rewrite recognizes a closed view, an action on selected
ports, and its inverse view. It records the placed branch permutations of
each independent selector. The rule covers one selector beside live data
and products of selectors whose address and payload supports are disjoint.
For an explicit restore it checks the reference wire order and the inverse
branch permutations.

A selector fixes unused physical tag words. The completed address table
therefore includes the action's target ports with the selector idle.
The binary planner shares equal subtrees and merges disjoint subtrees with
one controlled word exchange. When needed, it tries exchanging the default's
valid label with the last valid label before partitioning, keeping every
unused word fixed. A single label exchange uses the exact guarded-flip
emitter shared with guarded basis permutations.

The replacement agrees on the action's ordered support for every physical
address. It can move residual data and relabel the stable address during
the view. The action leaves those wires alone and the inverse view restores
them. An unrecognized address table or a restore without a certificate
retains the existing lowering. The ordinary cost gate compares complete
emissions before accepting a rewritten circuit.

### Fusion with open actions

With `rewrite=True`, the compiler considers fusion before ordinary emission
or continuation lowering specializes a candidate. The rule uses the
following equation for a closed first-order operation `V` with a certified
inverse. A semicolon denotes execution in program order.

```text
V (let (a, b) = p in (x ; inverse V))
    = let (a, b) = p in x
```

Since `V` is closed it can move inside the split. The adjacent inverse and
forward operations then cancel. The compiler reduces nominal applications
and tensor bindings to expose this boundary. It compares the typed operation
with the operand of the explicit inverse up to binder renaming, retaining
the checks for exponential operands. It does not commute an operation
through a choice, a capture or a user action. Equal endpoint types alone
are insufficient.

For example, two visits to the same view can share one exposure and one
return. The first answer still feeds the second question, even when both
actions are unknown linear parameters. The compiler preserves the original
root binders when lowering a captured program. A lambda uncovered by
simplification can be a returned function whose ports belong in the result.

The compiler prices this candidate against the result of ordinary rewrites
on the specialized program. All candidates use the same placement and clean
workspace options. They must agree on both frame embeddings. The existing
circuit wins ties. A missed certificate leaves all other candidates available.

With rewriting disabled, nested tensor splits still transport the body's
issued result faces through the packing permutation. Unanswered function
ports remain on the joint boundary. For full binary products the compiler
indexes the retained bits and the body row directly, preserving the order
and provenance of the explicit join without enumerating its states. Sparse
and correlated cases without this certificate retain the general join.

`test_open_composition.py` checks the two join implementations against each
other inside a block and checks public question and answer lines across
successive calls. `test_open_signed_calls.py` connects the open circuit to
independent gates and checks both the resulting operator and its phase.
`test_open_fusion.py` tests the complete open ports, the action order
and phase, and a mismatched restore.

### Closed higher-order views and finite label changes

With `rewrite=True`, the compiler first specializes certified uses of
closed providers. Algebraic rewriting then runs on that representation.
No Source annotations are required.

* **Recover a representation scope.** Specialize the nominal function
  arguments just far enough to see the provider's split and the use of its
  restore function. If the split exposes `V s = (x, r)` and the consumer
  produces `V† (A x, B r)`, record `RepresentationScope(V, A ⊗ B)`.
  The common case has `B = id`. Each lane must be independent. The inverse
  must name the actual closed forward term up to renaming its binders.
  The same check applies to an inlined split. An opaque restore stays in
  place even if the compiler can optimize a separate view feeding it.
  The algebraic pass can subsequently fuse recovered uses of the same view.
  Repeating an equal action cancels only with an involution certificate
  for the full action, including any scalar phase.
* **Try carrying a label permutation forward.** On a sum of units, accumulate
  successive tag permutations in execution order. For a pending permutation
  `P` and an involution `Q`, the rotation uses the relabelled table
  `Q′[i] = inverse(P)[Q[P[i]]]` and the original angle. This implements
  `P ; exp(iθQ) = exp(iθQ′) ; P`. Scalar phases are retained. Emit the
  accumulated permutation before an unsupported operation and at the end.
  Missing entries of a short table and unused tag words are fixed points
  of the permutation. A rotation still contributes its phase on them.

These two rules target closed first-order operations after function arguments
are supplied. They leave open terms, exported functions, positional lambdas
and the dedicated continuation and case-parallel lowering alone. The
compiler checks the exact endpoint types and both frame embeddings. A
successful specialization replaces the source as the baseline. If the
scope cannot be lowered or its emitted interface disagrees with the source,
the compiler retries the source and discards the failed trial's evidence.

When algebraic rewriting changes the program, the compiler compares the
rewritten circuit to the plain emission of this same baseline. It omits
the second pair of compilations for the unspecialized spelling. As a
result the cost check bounds algebraic rewrites against the specialized
baseline. It gives no universal size bound against the original spelling.

Moving label permutations can increase cost. The compiler prices this
alternative and open-cut fusion independently against the current winner,
with the same placement and clean-workspace budget. The final comparison
includes pending output swaps when physical output positions are required.
It minimizes CX, then TK1, then the number of clean work qubits, then CX
depth. A tie, an unsupported alternative or a failed cost comparison keeps the previous
winner. The published circuit and occurrence records come from the same
trial. This comparison is outside the existing choices within each trial.
Disabling `rewrite` bypasses both specialization and open fusion.

---

## Clean workspace for coherent selection

The Python backend accepts a **maximum** number of private, clean qubits.
Omitting the option preserves the existing compiler. An explicit zero enables
the transformations that require no extra wires. This option is independent
of the existing `rewrite` flag and requires no Source changes.

```python
from compile.to_pytket import compile, compile_with_artifacts

result = compile(term, clean_workspace=5)
result, cuts = compile_with_artifacts(term, clean_workspace=5)
print(result.perm.n, result.work_qubits, result.circuit.n_qubits)
```

For a carrier of width $m$ and an allocation of $s$ qubits, initialize the
last $s$ wires to zero. Including deferred output routing, the contract is
$\widehat U(|\psi\rangle\otimes|0^s\rangle) =
(U|\psi\rangle)\otimes|0^s\rangle$. This holds coherently, including phase.
There is no interface for arbitrary initial states on those work wires.
Use `result.physical_perm` on the executable. It extends `result.perm` by
the identity on `result.work_qubits`. The public frames, cut records and
function ports describe only the carrier. Compile composed terms together
to share one pool across scopes, calls and branches.

`Bridge.compile_framed ~clean_workspace:5 term` reports `fr_perm.n` for the
carrier width and `fr_physical_qubits` for the executable width. The JSON
request key is `clean_workspace`. With that key, the response also reports
`physical_qubits`, `work_qubits` and `physical_perm`.

**Typed preparation.** A complete set of nonidentity XOR translations of a
full binary unit-label sum, each exponentiated at $\pi/N$ and preceded by
the phase $-(N-1)\pi/N$, denotes $2|+\rangle\langle+|-I$ on the uniform
state. The compiler verifies the labels, masks and angles, then conjugates
a single phase mark by Hadamards. It retains the scalar sign even under a
control. Padded sums and incomplete tables do not qualify.

**Physical synthesis.** After composition and placement, the compiler
identifies contiguous exact controlled bit flips with a common, unchanged
control prefix. Separate control words describe orthogonal sectors. Order
within a sector is preserved. A commuting shell of flips surrounding a
central flip can drop controls that the shell preserves and the center
requires. When such a control fails, the center is idle and the shell cancels.
Unrecognized instructions end the region. An address write cannot cross a
test of that address. Every temporary conjunction is paired with its adjoint
after restoring its arguments, including any change for a sibling branch.
The same suffix is reused after each lifetime. No input or spectator is
assumed clean.

The local selection compares exact native counts in order of CX, TK1,
extra wires and CX depth, keeping the prior region on a tie. The search
tries direct controls and bounded prefix sharing, including alternative
bit orders on small tables. This local comparison does not guarantee minimum
depth of a whole program. Arbitrary unitaries, synthesis across opaque
boxes and general factorization of tensor-indexed tables are outside this pass.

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
result.perm             # logical output i is on carrier wire perm.new_to_old[i]
result.physical_perm    # extends that map over any clean suffix, which stays fixed
result.fixed_outputs    # True only when the caller requested physical placement
result.log              # List[str] if explain=True
```

### Logical and physical outputs

By default the executable consists of the circuit **and its wire assignment**.
A consumer connects logical output `i` to wire `result.perm.new_to_old[i]`.
For example, the transposition of two qubits has no gates and the map
`[1, 0]`. Applying the next gate to logical output zero means applying it
to physical wire one. A coherent conditional transposition still needs a
controlled operation. Only the part common to all selector words may move
into the assignment. Unused words keep their specified action.

For example, suppose a Boolean selects two permutations of a register.
The compiler can carry the permutation for zero in the wire assignment
and use native controlled swaps for the difference when the bit is one.
This step uses no clean wires and also runs with Source rewriting off.
It preserves selector flips and stops at an edit of the data or a change
of control. Consequently even an unrewritten program can emit fewer
controlled swaps than the sum of its component circuits.

Use `materialize=True` for a device or interface that requires the logical
outputs at predetermined physical wire numbers. This emits the outstanding
routing at the boundary. For small circuits `result.logical_unitary()`
includes the output assignment, any work wires and the global phase.
`result.circuit.get_unitary()` alone describes the physical gate body.
The raw output frame already follows its physical wires. Use
`result.logical_output_frame()` to compare frames in logical order.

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
**after** one successful `compile(...)` and rewrites a
fresh copy of the final pytket circuit using standard pytket passes.  The
compiler is never re-entered and its evidence is never touched: frames,
ports, selected boundary, provenance, coherent-sharing certificates, and
the audit registries describe the single compilation and are retained
untouched on `OptimizedOutput.source`.

```python
from compile.to_pytket import compile
from backends.optimize import optimize_compiled, full_cx_config

compiled = compile(term)                            # symbolic by default
optimized = optimize_compiled(compiled, config=full_cx_config())

assert optimized.source is compiled                 # compiler evidence
circuit = optimized.circuit                         # selected body
perm = optimized.physical_perm                      # selected output map
phase = optimized.global_phase                      # == float(circuit.phase)
report = optimized.report.to_json()                 # auditable, JSON-primitive
```

**Semantic contract.** For source body `C` and output map `P`, every
accepted candidate `(C2, P2)` satisfies `P2 C2 = P C` in logical output
order, with zero relative tolerance and the configured absolute tolerance.
This equality includes global phase. A scalar can become a relative phase
under quantum control. Arbitrary permutations of the outputs are never
accepted. Both sides include their exact declared assignments.

In symbolic mode the common finalizer extracts unconditional exchanges and
implicit pytket output permutations before rebasing. The optimizer scores
the body, preserves the clean suffix, and reports the chosen assignment.
Use `optimized.output_frame`, `optimized.output_ports` and
`optimized.selected_boundary` with that body. The original source and its
certificates stay available unchanged. In fixed mode any pending candidate
permutation is implemented before scoring. Fallback retains the source
assignment in either mode.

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
bridge opt-in. Only `compile_show_materialized` requires fixed physical
outputs. The printed gates, gate count, and permutation describe the
selected circuit.  `eq_circ`,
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

The dense path accepts any body of up to three qubits that compiles to an
**involutive unitary** (U² ≈ I), including `TwistPlus` and `H`.
Wider bodies use the structural path described above.

```python
from lang.terms import TwistTen, ExpInvolution
from lang.types import Q, Ten
from compile.to_pytket import compile

# TwistTen (SWAP) is involutive: SWAP ∘ SWAP = id
swap = TwistTen(Q(), Q())
ty = Ten(Q(), Q())

# Create exp(iθ · SWAP)
term = ExpInvolution(theta=0.5, body=swap, ty_total=ty)

# Compile the exponential on Q ⊗ Q
result = compile(term, materialize=True)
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

## Type sharing on the OCaml bridge

Normal bridge calls, including framed compilation and comparisons, send each
term using `Bridge.term_for_transport`. The Python entry point
`bridge.parse_term` accepts both this encoding and the original recursive
JSON from `Bridge.term_to_json`. Keep using the latter for readable fixtures
and for other tools that expect a top-level `node`. Deploy the new reader
before using the new writer.

A compact encoding of the identity on a pair of qubits is

```json
{"format":"granthi.types.v1","types":[["Q"],["Ten",0,0]],"term":{"node":"Id","ty":1}}
```

Each operand has its own table. A row is `["Q"]`, `["Unit"]`, or a constructor
(`Ten`, `Plus`, `Arrow`) followed by two ordered indices into earlier rows.
The order for arrows is domain then codomain. Only type annotations,
including entries in type lists, become indices. Wire numbers, angles,
term occurrences, decision occurrences and binders retain their original
meaning. With no explicit type annotations the encoder emits a plain term.

The encoder uses the [shared type fold](COMPILER_WORK.md#cost-of-the-bookkeeping)
to intern a constructor and its ordered child indices. It maps variables to
Q before assigning their indices. The table is built directly from the original
types, without printing any expanded type trees. The reader checks the format and each reference and constructs
immutable types directly in table order. Both paths use the same term reader,
type checking and lowering. Table size follows the distinct type subtrees,
while generating and lowering the program still has its own costs.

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
  by `python/tests/test_lam_direct_boundary.py`. The public action on
  supplied operations and the transformer variant are checked in
  `python/tests/test_open_signed_calls.py`.
