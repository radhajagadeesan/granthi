# Granthi Programming Guide

**The authoritative guide to writing Granthi programs (v1.0.1).**

Granthi programs are written in the ergonomic `let%source` Source syntax:
ordinary OCaml syntax, checked and elaborated by a PPX rewriter into the
sealed `Qpl_surface.Source` calculus, then compiled to pytket circuits.
[`ocaml/examples/doc_examples.ml`](../ocaml/examples/doc_examples.ml)
runs the guide's core programs through the PPX and compiler. The
[Source frontend fixtures](../ocaml/test/source_frontend/pass/) and
[sealed continuation fixtures](../ocaml/test/continuations/continuation_programs.ml)
also exercise the continuation forms in this guide.

Internals (the sealed calculus itself, the Raw/Linear layer, the Bridge,
the Python backend) are *not* user syntax; see
[`OCAML_DSL.md`](OCAML_DSL.md) and
[`COMPILER_API_GUIDE.md`](COMPILER_API_GUIDE.md) if you need them.
Known restrictions live in [`LIMITATIONS.md`](LIMITATIONS.md), the sole
current limitations authority.

---

## 1. Setup and a first program

Prerequisites: OCaml 4.14 with `dune` and `ppxlib` (≥ 0.37), and Python
3.10+ with `numpy`, `pytest`, and `pytket` (the backend; OCaml tests call
into it, so install Python first). From the repository:

```bash
# Python backend
cd quant_proto_phase01
pip install -r requirements.txt

# OCaml frontend
opam install dune ppxlib      # inside an OCaml 4.14 switch
cd ocaml
dune build
dune test
```

A Granthi source file needs the PPX in its `dune` stanza:

```lisp
(executable
 (name my_program)
 (preprocess (pps qpl_source_ppx))
 (libraries qpl_surface))
```

The smallest program applies a certified gate to a qubit:

```ocaml
let%source hello (x : q) = h x
```

`let%source` introduces a Source binding.  Every parameter carries a type
annotation from the Source grammar; the body is checked for linearity and
typing by the rewriter and re-checked by the sealed calculus.  The result
is an ordinary OCaml value — a closed Source term — which you can hand to
the compiler:

```ocaml
match Qpl_surface.Bridge.compile_show (Qpl_surface.Source.emit hello) with
| Bridge.CompileOk (perm, gates) -> Printf.printf "%d gates\n" gates
| Bridge.CompileError e -> prerr_endline e
```

To print the optimized form of the circuit instead — the backend's
exact-verified CX/TK1 rewrite, which is what the shipped demos show — set
`Qpl_surface.Bridge.optimize_output := true` before compiling.  The
compiler's own output and its semantic evidence are unchanged by this
switch; only the printed circuit and gate count are.

## 2. The type grammar

Source parameter and annotation types:

| Syntax | Meaning |
|---|---|
| `q` | one qubit |
| `qbool` | the coherent boolean (a two-label sum, one wire) |
| `('a, 'b) tensor` | pair of resources |
| `('a, 'b) plus` | binary sum of Source types |
| `('a, 'b) lolli` | linear function (a wire bundle, physically real) |
| `M.t` | a declared datatype (§6) |
| `'v` | a type variable, introduced by a visible witness parameter (§8) |

### Mapping a sum

A binary sum can carry any Source type, including a function. Match both
sides and return the same constructor on each side. The two payload types
can change independently. Here `offer` calls `u` on the left and carries
it on the right. The result has type `(q, (q, (q, q) lolli) tensor) plus`.
The next match calls the function on the right.

```ocaml
let%source offer (p : ((q, q) plus, (q, q) lolli) tensor) =
  let (s, u) = split p in
  match s with
  | Left x -> Left (u x)
  | Right y -> Right (y, u)

let%source finish (s : (q, (q, (q, q) lolli) tensor) plus) =
  match s with
  | Right p -> Right (let (y, u) = split p in u y)
  | Left x -> Left x
```

Each arm must use its own payload once and consume exactly the same outer
variables as the other arm. The scrutinee's variables are already spent.
The arms can appear in either order. `Left` and `Right` reconstruct the
matched side only. There is no independent injection or extraction of a
function alongside its tag.

For closed actions, `Op.plus f g` maps `f` on the left and `g` on the
right. For instance, returning `Left (x,u)` and `Right (y,u)` in `offer`
instead distributes the shared argument `u` into either alternative.
The converse distributor still needs `Ground_sum` evidence.

## 3. Linearity

Every bound variable is consumed **exactly once**.  Violations are
compile-time errors located at the offending token:

- a dropped `split` binder: *"r is bound here but never used"*;
- a variable consumed twice: *"variable x is used on both sides here"*
  (whether through a pair or through function/argument positions of an
  application);
- case/match branches that consume different variables: *"both case
  branches must consume the same nominal linear context"* — branches
  share one context and each branch must consume all of it.

## 4. Tensors, functions, application

Pairs are ordinary tuples; tensor elimination is `let (a, b) = split …`:

```ocaml
let%source quickstart (p : (q, q) tensor) =
  let (l, r) = split p in
  (h l, s r)
```

Linear functions are parameters of `lolli` type, applied like ordinary
OCaml functions (application nests and curries):

```ocaml
let%source compose2 (f : (q, q) lolli) (g : (q, q) lolli) (x : q) =
  f (g x)
```

A `lolli` parameter is a wire bundle — a physically real function value —
and application is boundary splicing with another concrete circuit, not
"instantiation" of a template.

## 5. Coherent case

### Over `qbool`

`case` is tag-preserving: the scrutinee's tag survives in the result,
paired with the branch value.  Both branches must return the same
first-order type and consume the same context:

```ocaml
let%source fixed_control (p : (qbool, q) tensor) =
  let (c, target) = split p in
  case c
    ~zero:(h target)
    ~one_:(s target)
```

The quantum switch is the canonical example — both branches consume both
functions, in opposite composition orders:

```ocaml
let%source qswitch_hs (p : (qbool, q) tensor) =
  let (b, x) = split p in
  case b
    ~zero:(h (s x))
    ~one_:(s (h x))
```

### Over a general first-order sum

`~left_:`/`~right_:` scrutinize any first-order `('a, 'b) plus`:

```ocaml
let%source sum_case (s : (q, q) plus) (y : q) =
  case s
    ~left_:(h y)
    ~right_:(z y)
```

### Returning a general Source value with `casepar`

`casepar` uses the same labels, scrutinee types, and shared branch context
as `case`. Both arms consume the same nominal resources and produce the
same type `A`, which may contain function types. With first-order scrutinee
`B`, the result is `((B, one) lolli, A) lolli`. Applying it to a sink of
type `(B, one) lolli` connects the unchanged scrutinee to the sink once and
yields the coherent result of type `A`. The sink has zero output ports.
The existing coherent control preserves relative phase.

```ocaml
let%source apply_choice
    (b : qbool) (f : (q, q) lolli) (k : (qbool, one) lolli) (x : q) =
  ((casepar b ~zero:f ~one_:f) k) x
```

The sealed API takes an `S.t` for `A` at `casepar`, `casepar0`,
`casepar_bool`, and `casepar_bool0`. Use `S.one` to declare a sink in the
sealed API. The `*0` forms take closed branches. The tensor-returning
`case` still uses a `P.t` result witness.

## 6. Datatypes: the Qudit(n) abstraction

Declare a nominal n-state datatype with ordinary variant syntax:

```ocaml
type traffic = Red | Amber | Green [@@source.datatype]
```

This generates a sealed module `Traffic` (capitalized type name) with
`Traffic.t`, `Traffic.p` (its type witness), arity, and labels.
Constructor order is declaration order and is the sole label/code
authority.  The hidden representation is an internal first-order sum;
no injection, observation, equality test, or representation access is
exposed — constructors are *labels*, not runtime state preparation.
Declarations are generative: two same-arity datatypes are distinct
types.

### Selection

`select` dispatches certified operations by label (one operation per
constructor, checked at the exact arity):

```ocaml
let traffic_gate = Traffic.select ~target:P.q [ Op.h; Op.s; Op.t ]

let%source dispatch (p : (Traffic.t, q) tensor) = traffic_gate p
```

### Matching

Exhaustive `match` on a datatype scrutinee, with the tag preserved in
the result:

```ocaml
let%source signal (d : Traffic.t) (y : q) =
  match d with
  | Red -> h y
  | Amber -> s y
  | Green -> t y
```

Arms may appear in any order (declaration order is authoritative), must
cover every constructor exactly once, carry no payloads or guards or
wildcards, return one first-order type, and consume one shared context.
Each violation has a located diagnostic (missing constructor, duplicate
arm, unknown constructor, constructor of another datatype, wildcard,
context mismatch, higher-order result).

### Permutations and involutions

A certified label permutation lists, at position *i*, the destination of
constructor *i* (forward: |i⟩ ↦ |p(i)⟩):

```ocaml
let rotate = Traffic.permute [ Amber; Green; Red ]     (* Red→Amber, … *)

let swap_red_amber = Traffic.involution_permute [ Amber; Red; Green ]

let partial_swap = Op.exp_i (Float.pi /. 4.0) swap_red_amber
```

`permute` validates length, range, and bijectivity; `involution_permute`
additionally proves p(p(i)) = i — a 3-cycle is a valid permutation but is
rejected as an involution.  For non-power-of-two arities the padding
states of the tag register are untouched.  Group structure is *derived*,
not assumed: shifts and negations are declared permutations, and modular
addition is `Zn.select ~target:Zn.p [shift_0; …; shift_(n-1)]`.

## 7. Host operations

The gate names `h s t x y z cx not_bool` are built in.  Any other
lowercase identifier applied in a source body is a **host operation** — a
certified `('a, 'a) op` value defined in ordinary OCaml with the sealed
`Op` combinators (`Op.compose`, `Op.tensor`, `Op.twist`, `Op.exp_i`,
`Op.rz`, `Op.phase`, `Op.seal`, datatype `select`/`permute`, …), then
used by name:

```ocaml
let partial_twist = Op.exp_i (Float.pi /. 4.0) (Op.involution_twist P.q)

let%source blend (p : (q, q) tensor) = partial_twist p
```

A non-endomorphism host operation (a distributor, a coherence whose
domain differs from its codomain) is applied with an explicit annotation
that fixes both types before OCaml inference:

```ocaml
let dl = Op.dist_left P.q P.q P.q

let%source distribute (p : (((q, q) plus, q) tensor)) =
  (dl : ((((q, q) plus, q) tensor,
          ((q, q) tensor, (q, q) tensor) plus) lolli)) p
```

The `Op.dist_left` and `Op.dist_right` helpers take `P.t` witnesses.
For general `S.t` types use [a reconstructing match](#mapping-a-sum). The
public inverse distributors take `Ground_sum.t` witnesses for each of
their three type parameters. Lift a ground type with `Ground_sum.of_ground`
and combine such types with `Ground_sum.plus`. A tensor containing a
non-ground sum does not have this witness.

This is how the formal closed-operation environment Σ is realized:
operations are lexically resolved OCaml bindings of sealed `Source.op`
values.  There is no runtime operation registry.

## 8. Polymorphism with visible witnesses

A type variable in Source annotations is introduced by an explicit
leading witness parameter `(a : 'a P.t)` — an ordinary, visible OCaml
parameter.  There are no hidden arguments.  The polymorphic quantum
switch:

```ocaml
let%source qswitch (a : 'a P.t)
    (f : ('a, 'a) lolli) (g : ('a, 'a) lolli) (p : (qbool, 'a) tensor) =
  let (b, x) = split p in
  case b
    ~zero:(f (g x))
    ~one_:(g (f x))
```

Instantiate by applying the witness: `qswitch P.q`,
`qswitch (P.tensor P.q P.q)`, ….

## 9. Continuations: capture and handled interfaces

Capture and the handling family connect typed ports of their operand
programs. Their wiring adds no quantum operation. The compiler preserves
the operand operations and phases. Pending wire permutations can be
materialized as SWAPs. The existing coherent case selects the result of
[`casepar`](#returning-a-general-source-value-with-casepar).

### Capture

`Source.capture` is the paper's `d_{P,Q,R} : ((P ⊸ Q) ⊸ R) → P ⊗ (Q ⊸ R)`:
applied to a computation `a` that uses one hole `h : P ⊸ Q`, it returns the
question `p : P` that `a` hands to its hole together with the rest of `a`
as a continuation `k : Q ⊸ R`. The `P` and `R` arguments use
`Ground.t` witnesses, and `Q` uses `S.t`. In the sealed API, use
`Op.apply (capture p_ty q_ty r_ty) computation`. In `let%source`, use
the annotated host-operation form.

```ocaml
let d_q = Qpl_surface.Source.capture Qpl_surface.Source.Ground.q
    Qpl_surface.Source.q Qpl_surface.Source.Ground.q

let%source readout (a : (((q, q) lolli, q) lolli)) =
  let (p, k) = split
      ((d_q : ((((q, q) lolli, q) lolli, (q, (q, q) lolli) tensor) lolli)) a) in
  k (h p)
```

`readout a` agrees with the ordinary application `a (λy. H y)`: the
answer the continuation receives is `H` of the question.  For a concrete
`a = λh. H (h (H x))`, `let (p, k) = d a in k (Z p)` emits exactly `H; Z; H`
on the one live line. These three gates come from the captured computation
and the supplied answer. Wiring the continuation connects the answer to the
hole's result port and exposes the captured result `R`.

### Binary and variadic handling with `let%handle`

A *provider* `u : A ⊸ (B ⊗ K)` answers a question of type `A` with `B` and
additionally produces an *extra* `K`.  `let%handle` binds the stripped
interface `f : A ⊸ B` in its body and collects the extras beside the
body's result:

```ocaml
let%source relay
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli) (x : q) =
  let%handle f = u and g = v in
  g (f x)
```

`relay u v x : (q, (q, q) tensor) tensor` places the body's result
`C` beside `K_f ⊗ K_g`. Extras follow **binding order** in both
`g (f x)` and `f (g x)`. A group contains one or more providers.
With one binding the result is `C ⊗ K`. With three it is
`C ⊗ ((K₁ ⊗ K₂) ⊗ K₃)`.

Every right-hand side is elaborated in the enclosing context. In
`let%handle f = f in f x`, the right-hand side names the enclosing
provider and the body names its new stripped interface. The body uses
each interface linearly, so it may pass an interface to another function
as in `(g x) f`. Provider arguments `A_i` and the body result `C` must
be ground. Answers `B_i` and extras `K_i` may be general Source types,
including functions that can be applied later.

```ocaml
let%source regroup
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli) (x : q) =
  let (answer, (ku, kv)) = split (let%handle f = u and g = v in g (f x)) in
  (answer, (kv, ku))
```

Split patterns nest: `let (answer, ((k1, k2), k3)) = split ... in ...`
projects a nested tensor, and the body may reorder what it received.

### Sealed family descriptors

`Family.port a b k` takes a ground witness for `A` and general witnesses
for `B` and `K`. It describes a provider `A ⊸ (B ⊗ K)`, its
interface `A ⊸ B`, and its extra `K`. Combine descriptors with
`Family.both left right`. The same binary tree groups the providers,
the interfaces, and the extras.

```ocaml
open Qpl_surface.Source

let qubit_port = Family.port Ground.q q q
let binary = Family.run (Family.both qubit_port qubit_port) ~result:Ground.q
```

Apply the resulting sealed operation with `Op.apply` to a pair of
the provider tree and a client lambda that consumes the interface tree.
For provider tree `U`, interface tree `F`, and extras tree `K`, the
operation has domain `U ⊗ (F ⊸ C)` and result `C ⊗ K`.
An explicit right-nested descriptor such as
`Family.both first (Family.both second third)` groups the extras as
`K₁ ⊗ (K₂ ⊗ K₃)`. `let%handle` uses the left-associated tree.

### Handling across a coherent case

A coherent case may call a handled interface in both arms over the same
shared context. In the following program `f x` is shared, the extra
leaves the case once, and `z` is controlled by the tag.

```ocaml
let%source coherent_call (u : (q, (q, q) tensor) lolli) (b : qbool) (x : q) =
  let%handle f = u in
  case b ~zero:(f x) ~one_:(z (f x))
```

The sealed fixtures also exercise cases whose arms call interfaces in
different orders or prepare their arguments differently. An extra can
itself be a function. In the tests it is returned or applied to the
case's answer, its through tag, or data used by a later case. A capture
may call an enclosing handled interface. See
[`LIMITATIONS.md`](LIMITATIONS.md) §12 for the current compiler coverage.

### Witness kinds

Polymorphic programs introduce type variables through witness parameters
(§8).  Three kinds exist, and the rewriter knows which sites each serves:

| Witness | Covers | Serves |
|---|---|---|
| `(a : 'a Ground.t)` | `q`, `qbool`, declared datatypes (`M.ground`), tensors of these | every site |
| `(a : 'a P.t)` | first-order data, sums included | first-order sites such as sums and `case` results, and general sites via `S.data` |
| `(a : 'a S.t)` | any Source type, arrows included | general sites such as capture answers, provider answers and extras, and `casepar` results |

A ground site — a capture's `P` and `R`, an interface's argument `A`, a
handle body's result `C` — needs `Ground.t` evidence. `qbool` and
declared datatypes have their own ground witnesses. A sum assembled with
`P.plus` supplies first-order evidence. `S.plus` admits general payloads,
including `S.t` variables, in a reconstructing match. The generic client

```ocaml
let%source instrument
    (a : 'a Ground.t) (b : 'b S.t) (k : 'k S.t) (c : 'c Ground.t)
    (u : ('a, ('b, 'k) tensor) lolli)
    (client : (('a, 'b) lolli, 'c) lolli) =
  let%handle f = u in
  client f
```

has result `'c ⊗ 'k` and instantiates at arrow-valued `B` and `K`:
`instrument Ground.q (S.lolli q q) (S.lolli q q) Ground.q`.

## 10. Diagnostics summary

The rewriter reports, at precise source locations: unknown types,
invalid sum reconstruction, unbound variables,
dropped/duplicated variables, overlapping application contexts,
case/match context mismatches, unequal results in homogeneous cases,
non-first-order results for `case` and datatype `match`, mixed case label sets,
non-sum scrutinees, non-exhaustive/duplicate/unknown/foreign/
wildcard match arms, bad host-operation annotations, malformed permutation
lists, and for `let%handle`: duplicate or non-variable binders, a provider
not of type `A ⊸ (B ⊗ K)`, a non-ground `A` or body result (including a
`P.t` variable at a ground site), an unused interface, a provider shared by
two bindings, a resource used by a provider and the body, and duplicate or
dropped leaves of a nested split pattern.
The sealed calculus re-checks typing, linearity, context routing, and
the requirements of each form of elimination independently — a frontend bug cannot
produce an ill-typed or non-linear term (semantic fidelity is separately
pinned by circuit-equality tests against handwritten oracles; see
[`VERIFICATION.md`](VERIFICATION.md)).

## 11. Building and running

```bash
cd quant_proto_phase01/ocaml
dune build                       # everything
dune test                        # complete suite, incl. doc examples
dune exec examples/doc_examples.exe   # this guide's programs
dune exec demos/source_quickstart_e2e.exe
```

For the demo catalogue and its relation to the concise counterparts, see
[`../ocaml/demos/README.md`](../ocaml/demos/README.md).  For
reproduction commands and expected results, see
[`VERIFICATION.md`](VERIFICATION.md).

## Appendix: what the expansion looks like (implementation detail)

The rewriter elaborates `let%source` into the sealed calculus, which
uses explicit context-routing witnesses (`U0`/`UL`/`UR`), rank-2 binder
records (`run_lam`/`run_split`), and typed `use` occurrences.  **These
never appear in user programs** — they are the generated target, shown
here only so the expansion is not mysterious.  Display it read-only
with the standalone driver:

```bash
dune exec ppx/qpl_source_pp.exe -- path/to/file.ml
```

For the sealed API itself see [`OCAML_DSL.md`](OCAML_DSL.md); for the
datatype elaboration design see
[`DATATYPE_ELABORATION.md`](DATATYPE_ELABORATION.md).
