# Granthi Programming Guide

**The authoritative guide to writing Granthi programs (v1.0.1).**

Granthi programs are written in the ergonomic `let%source` Source syntax:
ordinary OCaml syntax, checked and elaborated by a PPX rewriter into the
sealed `Qpl_surface.Source` calculus, then compiled to pytket circuits.
Every program in this guide is compiled verbatim by
[`ocaml/examples/doc_examples.ml`](../ocaml/examples/doc_examples.ml),
which `dune test` builds with the real PPX and runs through the real
backend — the snippets here cannot drift from what the compiler accepts.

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
| `('a, 'b) plus` | first-order sum (tag + payload) |
| `('a, 'b) lolli` | linear function (a wire bundle, physically real) |
| `M.t` | a declared datatype (§6) |
| `'v` | a type variable, introduced by a visible witness parameter (§8) |

**First-order restriction:** a sum's components may not contain `lolli`.
The rewriter rejects `((q, q) lolli, q) plus` at the annotation with a
located error; the sealed calculus enforces the same restriction
independently.  This is the soundness fix for the higher-order coherent
case (see `LIMITATIONS.md §4`); it is a canonical-form requirement, not a
loss of expressiveness — function values live in the λ-context, never in
a sum payload.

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

`~left_:`/`~right_:` scrutinize any `('a, 'b) plus`:

```ocaml
let%source sum_case (s : (q, q) plus) (y : q) =
  case s
    ~left_:(h y)
    ~right_:(z y)
```

### Returning a general Source value with `casepar`

`casepar` uses the same labels, scrutinee types, and shared branch context
as `case`. With scrutinee `B` and common branch type `A`, it returns
`((B, one) lolli, A) lolli`. Applying this function to a sink of type
`(B, one) lolli` sends the preserved scrutinee to the sink once and
returns the selected `A`. The sink has zero output ports. The case
itself still uses coherent control and preserves relative phase.

```ocaml
let%source apply_choice
    (b : qbool) (f : (q, q) lolli) (k : (qbool, one) lolli) (x : q) =
  ((casepar b ~zero:f ~one_:f) k) x
```

The sealed API takes an `S.t` for `A` at `casepar`, `casepar0`,
`casepar_bool`, and `casepar_bool0`. The type witness `S.one` lets
an API client declare a sink without introducing or discarding a unit
value. The tensor-returning `case` still uses a `P.t` result witness.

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

Forward distributors take arbitrary first-order `P.t` witnesses. The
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

Granthi's continuation operations connect typed ports of a program you
already wrote; they add no gate of their own, and the program's gates and
phases are preserved exactly.  Two operations exist.

### Capture

`Source.capture` is the paper's `d_{P,Q,R} : ((P ⊸ Q) ⊸ R) → P ⊗ (Q ⊸ R)`:
applied to a computation `a` that uses one hole `h : P ⊸ Q`, it returns the
question `p : P` that `a` hands to its hole together with the rest of `a`
as a continuation `k : Q ⊸ R`.  `P` and `R` must be **ground** (see the
witness kinds below); `Q` is any Source type.  The operation is a sealed
`op`, so it is applied with the annotated host-operation form:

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
on the one live line.

### Handled interfaces: `let%handle`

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

`relay u v x : (q, (q, q) tensor) tensor` is `C ⊗ (K_f ⊗ K_g)`: the body's
result `C`, then the extras **in binding order** — however the body calls
the interfaces (`f (g x)` keeps `(K_f ⊗ K_g)` too).  With one binding the
result is `C ⊗ K`; with three it is `C ⊗ ((K₁ ⊗ K₂) ⊗ K₃)`.  Each
right-hand side is elaborated in the *original* environment, so
`let%handle f = f in f x` is well formed: the provider is the outer `f`,
the body sees the new interface.  The body must consume every interface
exactly once; its result must be ground; `A` must be ground.  An interface
may be passed as a value (`(g x) f`) and an extra may itself be a
function, applied later:

```ocaml
let%source regroup
    (u : (q, (q, q) tensor) lolli) (v : (q, (q, q) tensor) lolli) (x : q) =
  let (answer, (ku, kv)) = split (let%handle f = u and g = v in g (f x)) in
  (answer, (kv, ku))
```

Split patterns nest: `let (answer, ((k1, k2), k3)) = split ... in ...`
projects a nested tensor, and the body may reorder what it received.

A coherent case may call a handled interface in both arms over the same
shared context; the common call runs once, the branch-specific work and
phase stay under the tag, and the extra leaves the case once:

```ocaml
let%source coherent_call (u : (q, (q, q) tensor) lolli) (b : qbool) (x : q) =
  let%handle f = u in
  case b ~zero:(f x) ~one_:(z (f x))
```

Several interfaces may share one case, the arms may call them in
different orders or hand them to other functions, and the argument may
come from different components: each arm is prepared in its own order and
the arms are joined coherently under the tag.  The extras of such a case
may be functions: apply them after the case (`kf later1`), to the case's
own answer (`k answer`), to the returned tag (`k b_out` with
`k : qbool ⊸ qbool`), inside the arms of a later case
(`case tag2 ~zero:(k w) ~one_:(k w)`), inside a later capture or
provider, two of them into one computation (`kg (kf w)`), hand them to
another function (`r k`), or return them unapplied — the connection is made where the
program's typing derivation makes it and the circuit is that of the plain
program.  A
captured computation may call an interface of the enclosing `let%handle`
(`let (p, k) = split (d (λh. f (h x))) in k p` routes like `f x`; the
lambda is written in the sealed API, as `fun` is not surface syntax).  See
[`LIMITATIONS.md`](LIMITATIONS.md) §12 for the lowering by typing rule.

### Witness kinds

Polymorphic programs introduce type variables through witness parameters
(§8).  Three kinds exist, and the rewriter knows which sites each serves:

| Witness | Covers | Serves |
|---|---|---|
| `(a : 'a Ground.t)` | `q`, `qbool`, declared datatypes (`M.ground`), tensors of these | every site |
| `(a : 'a P.t)` | first-order data, sums included | first-order sites (sums, case results) |
| `(a : 'a S.t)` | any Source type, arrows included | general sites (`B`, `K`, function types) |

A ground site — a capture's `P` and `R`, an interface's argument `A`, a
handle body's result `C` — needs `Ground.t` evidence: `P.t` is refused
there, and an `S.t` variable is refused beneath `plus`.  The generic client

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
lolli-under-plus and `S.t` variables beneath plus, unbound variables,
dropped/duplicated variables, overlapping application contexts,
case/match context mismatches, non-first-order branch results, mixed case
label sets, non-sum scrutinees, non-exhaustive/duplicate/unknown/foreign/
wildcard match arms, bad host-operation annotations, malformed permutation
lists, and for `let%handle`: duplicate or non-variable binders, a provider
not of type `A ⊸ (B ⊗ K)`, a non-ground `A` or body result (including a
`P.t` variable at a ground site), an unused interface, a provider shared by
two bindings, a resource used by a provider and the body, and duplicate or
dropped leaves of a nested split pattern.
The sealed calculus re-checks typing, linearity, context routing, and
the first-order restriction independently — a frontend bug cannot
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
