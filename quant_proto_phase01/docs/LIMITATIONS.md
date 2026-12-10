# Known Limitations

**This document is the sole current limitations authority** for Granthi
v1.0.2.  Other documents describe designs or history; when they mention a
restriction, this file's statement governs.

Last updated: 2026-09-07 (v1.0.2).

---

## 0. Seq composition and beta boundaries — both resolved 2026-09-05

General `Seq` composition (two derived legs, command- or phase-bearing
siblings, uncertified permuting legs) is **supported** as of checkpoint
`semantic-seqcut-20260905`: every cut kind selects one `CutTransport` and
composes through the relational `seq_cut` authority, transactionally
(`docs/COMPILER_INVARIANTS.md`, Invariant S). The former Part-L refusals
are replaced by positive semantic gates.

**Noncontiguous-beta — resolved** as of checkpoint
`beta-boundary-20260905` (`COMPILER_INVARIANTS.md`, Invariant B).
Historically the β-reduced Apply recorded only a string default, so the
root's frames fell back to the `type_of`-canonical contiguous frame
padded with function-layout spectators: for the `C` witness this claimed
ingress `(0,4,8,12)` — advertising the function value's first wire as an
external input — where the derivation makes `(0,1,8,9)`, and the
recorded frames leaked against the artifact. The boundary is now
inherited from the argument artifact's exact ingress and the body
artifact's exact egress, with the substitution cut recorded as a
validated `BetaSubstitution` and the closed function-value layout
preserved as a residual port. Witness `C` is exact in both modes, and
the Python suite carries **zero red witnesses**.

### Source higher-order specialization — resolved 2026-09-07 (v1.0.2)

Applying the abstract higher-order quantum switch to closed `H` and `S`
function values historically failed during Raw boundary normalization
with `route par^-: wire 0 is placed twice`.  As of v1.0.2 the sealed
`Source` coherent-sharing form executes directly through the
Complete → Block^cs → Splice → Frame_{δ,K} construction (Emit-CS), and
the abstract/partial/closed specializations compile on their canonical
8/6/4-wire carriers.  `ocaml/test/test_source_semantics.ml` asserts the
H/S-specialized switch is circuit-equal (fidelity 1.0) to an
independently authored direct switch, and the Python coherent-sharing
acceptance suite pins full-operator equality against direct references
in both compilation modes.  The Source elaborator still retains the
manuscript's prescribed context-left `G_Gamma tensor (A+B)` case
expansion; no mirror lowering was introduced.

---

## 1. Sum Type Arity — pytket

**Root cause:** pytket provides `Unitary1qBox` (1 qubit), `Unitary2qBox` (2 qubits), and `Unitary3qBox` (3 qubits) but no general `UnitaryNqBox`. Tag permutation unitaries and full PlusMap block-diagonal unitaries are emitted through these boxes.

**Precise pytket limitation:** `pytket.circuit` exposes `Unitary1qBox`, `Unitary2qBox`, and `Unitary3qBox` only. There is no `UnitaryNqBox` for arbitrary n. If pytket added one, limitations 1a and 1b would be eliminated.

### 1a. Tag permutations: ≤ 8 summands (k ≤ 3 tag qubits)

Tag register width k = ceil(log₂(n)) where n is the number of leaf summands after flattening. `_emit_tag_perm_unitary` supports k ≤ 3.

| Summands (n) | Tag bits (k) | Supported? |
|:---:|:---:|:---:|
| 2 | 1 | ✅ X gate (no unitary box needed) |
| 3–4 | 2 | ✅ `Unitary2qBox` |
| 5–8 | 3 | ✅ `Unitary3qBox` |
| 9+ | 4+ | ❌ `NotImplementedError` |

**Affected operations:** `TwistPlus`, `AssocPlus`, `PlusMap`, `PhasedPlusMap`, and any structural operation that emits a tag permutation on sums with 9+ leaf summands.

### 1b. PlusMap Strategy B: total width ≤ 3 (fallback only)

The compiler now **auto-flattens** nested PlusMap trees to NPlusMap when branches are
decomposable (recursive PlusMap/Case trees, Id on Plus types). Auto-flatten is the
preferred compilation path and handles most cases from the OCaml pipeline.

When auto-flatten fails (opaque branches that cannot be decomposed into per-leaf
morphisms), the compiler falls back to Strategy A or B:

- **Strategy A** (symmetric splits): tag permutation sandwich with MSB control
- **Strategy B** (asymmetric splits): full block-diagonal unitary via `Unitary3qBox`

Strategy B requires total width w = k + payload_width ≤ 3.

**What this blocks:**

- Opaque branches on deeply left-skewed sums with 6+ summands where the
  outer PlusMap has a 5/1 or worse split, **when they reach the dense
  Strategy-B fallback**.
- Higher-order Apply/Lam chains inside PlusMap branches are opaque to
  auto-flatten, but they no longer end at this ceiling in the shipped
  path: the blockwise open-use Block machinery compiles them from their
  completed branches.  The former blocked example,
  `ocaml/demos/ctrl_ho_eta_e2e.ml` (summand payload `I ⊗ ((Q⊸Q) ⊗ Q)`,
  total width 4), **now compiles exactly**: the emitted circuit acts as
  the block-diagonal of its completed branches on the 80-dimensional
  selected boundary, with zero leakage and zero phase, in both
  materialization modes
  (`python/tests/test_release_safety.py::test_F1_ctrl_ho_compiles_and_is_exact_on_its_selected_block`).
- The width-3 ceiling remains real for constructions that genuinely fall
  through to the dense Strategy-B synthesis (no completed-Block route
  and an asymmetric split); no currently shipped demo exercises that
  fallback at width > 3.
- Earlier phrasing "OCaml pipeline's elaborated terms are always
  decomposable" was too strong. Precise statement: **first-order
  elaborated terms are always decomposable**; higher-order branches
  (Apply chains under λ) are opaque to auto-flatten and take the
  completed-Block path instead.

**OCaml-side:** The `omap0`/`oplusmap0` smart constructors accept nested Plus summands
(e.g., `W = I ⊕ Bool` where `Bool = I⊕I`). For flat n-ary sums, prefer `omapn`/`control`.

---

## 2. ExpInvolution: ≤ 3 qubits — pytket

`ExpInvolution(θ, P)` synthesizes the unitary cos(θ)·I + i·sin(θ)·U and emits it via `Unitary1qBox`, `Unitary2qBox`, or `Unitary3qBox`.

| Body width | Supported? |
|:---:|:---:|
| 1 qubit | ✅ `Unitary1qBox` |
| 2 qubits | ✅ `Unitary2qBox` |
| 3 qubits | ✅ `Unitary3qBox` |
| 4+ qubits | ❌ `NotImplementedError` |

**Same root cause as §1:** pytket lacks `UnitaryNqBox`. If pytket added one, this limitation would be eliminated.

---

## 3. Feedback — language design

`Feedback(k, body)` exists as a term constructor but has no compilation path. Any term containing `Feedback` raises `NotImplementedError`.

Reserved for future traced monoidal structure. Not a pytket limitation.

---

## 4. Python Linearity Checking — language design

> ⚠️ **The Python term IR is not a user-facing programming language.** It is a
> low-level compilation backend intended to consume already-well-formed terms
> emitted by the OCaml elaborator. Authoring terms directly at this layer
> bypasses Granthi's type discipline. Use the OCaml surface language under
> `ocaml/` as the entry point.

The Python core API does **not** enforce linearity. `typing_.check.type_of` /
`assert_well_typed` verify widths and domain/codomain matching, but do not
track variable usage. Consequently:

- Variables can be duplicated (contraction) or discarded (weakening) without
  error.
- Ill-formed terms compile to incorrect circuits silently.
- Higher-order case values whose branches are `Lam` values will typecheck and
  compile without error, but `PlusMap` sees zero top-level gates in each
  branch (the internal gates are hidden inside the Lam boundary) and lifts
  nothing — the resulting circuit contains no coherent controlled operations
  and does not implement the intended semantics of either the naïve
  higher-order case rule or the corresponding Granthi Reading. Concrete
  worked example and empirical demonstration:
  `ocaml/demos/qif_cnot_verify_e2e.ml` (header comment).

**Why this is safe by design at the OCaml layer.** The OCaml surface enforces
the **first-order sum-payload restriction** at the case sugars and the
datatype `control` combinators. A type is first-order iff it contains no
Lolli (⊸) anywhere; sum-typed payloads must be first-order. Function values
may be consumed inside a branch, but not returned as a summand of a sum.
This closes the LICS-style causal-loop pathology (e.g., "let (x' ⊗ f) =
qif x then X else id in f x'") because the corresponding sum type
`(Unit ⊗ (Q ⊸ Q)) ⊕ (Unit ⊗ (Q ⊸ Q))` fails `first_order` and is rejected.

Enforcement points:
- **OCaml smart constructors:** `case_hom0`, `case_hom`, `ocase_hom0`,
  `ocase_hom`, datatype `control`, datatype `phased_control`. These
  raise `Invalid_argument` at the call site with a first-order error
  message.
- **Python defense-in-depth:** `_assert_first_order_sum_payloads` in
  `python/src/compile/to_pytket.py` walks the compiled term and rejects
  any sum-producing subterm (`PlusMap`, `NPlusMap`, `Case`,
  `PhasedPlusMap`, `PhasedControl`) whose output type contains Lolli in
  a sum payload. Catches Python-authored terms and any OCaml
  construction that bypasses the guarded sugars.

**Workaround for higher-order-looking code:** eta-expand at the sum-payload
boundary. Where a naive term would put payload `(A ⊸ B)`, use its wire
encoding `(A ⊗ B)` — same physical circuit, no Lolli in the sum. See
`ocaml/demos/qswitch_eta_expansion_e2e.ml`.

**Regression tests:** `ocaml/test/test_first_order_sum_payloads.ml` +
`ocaml/demos/reader_qif_ocaml_attempt.ml`.

---

### 4a. OCaml — prefer case sugars over raw ⊕-Map primitives

The first-order guard is attached to the case sugars (`case_hom`,
`case_hom0`, `ocase_hom`, `ocase_hom0`) and the datatype `control` /
`phased_control` combinators — where the sum-payload type is passed as
an explicit `ty_c` argument. It is **not** attached to the raw ⊕-Map
primitives `omap0`, `omap`, `omapn`, `oplusmap0`, `oplusmap`,
`o_n_plusmap`, because the branch codomain types are GADT type
variables — erased at runtime, so the smart constructor has no
`Rep.t` value to inspect.

Consequence: a user reaching directly for the raw ⊕-Map primitives with
Lolli-carrying branches **will build a term that OCaml accepts** and
that satisfies `emit` / `emit_oterm`. The term will then fail at
`Bridge.compile` with the same first-order error, via the Python
defense. The error is caught — just one pipeline stage later than the
guarded sugars.

**Recommendation:** use the case sugars and the datatype `control`
combinators for all coherent branching. Reach for `omap0` / `oplusmap0`
directly only when you are certain the branches are first-order or you
are consciously accepting the deferred error site.

**Workaround for legitimate higher-order-looking code:** same as above —
eta-expand at the sum-payload boundary.

Not a pytket limitation.

---

## 6. Unequal-width distributivity: RESOLVED by the boundary-frame repair

**Status: fixed.** This section previously recorded that composition
across an unequal-width `DistL` was unsupported, with the
distributivity-naturality square at full-unitary fidelity 0.5.

The witness `ocaml/demos/dist_l_naturality_probe.{ml,output}` (`A = Q`,
`B = Q ⊗ Q`, `C = Q`) now reports **fidelity 1.0**, and the regression
suite checks the square exactly (`rtol=0`) with zero leakage.

What changed: `WirePerm` plus payload-width bookkeeping was never able to
describe the tag-dependent location of a tensor spectator. Compilation
now carries explicit boundary **frames** — exact embeddings with sectors
and sector-conditioned port placements — and reconciles mismatched frames
at each splice with **Align**. A distributor whose two canonical readings
are related by its own wire permutation keeps the canonical frames; one
whose readings differ in width selects a shared narrower layout and is
gate-free, with the conversion moved to the splice.

The cost is visible and intended: splices that previously emitted nothing
now emit an alignment permutation where the frames genuinely disagree
(two `ToffoliBox`es in this witness). See `docs/LAYOUT_FRAME_REPAIR.md`
for the full design and `docs/COMPILER_INVARIANTS.md` for the invariants.

Known remaining inefficiency: adjacent Aligns are not yet cancelled, so a
chain of splices can emit an alignment and its inverse back to back
(the selector's INNER pipeline grew from 13 to 23 commands; the
complete curried selector — abstract or applied — compiles at **25
gates**, which is the optimization baseline). The applied H/S/T selector
has an **independent exact semantic oracle**: the framed action equals
the expected H/S/T dispatch at `rtol=0` with zero leakage, in both
materialization modes
(`python/tests/test_release_safety.py::test_D_curried_selector_is_h_s_t`),
alongside the Align mechanism's own exact framed-semantics and
zero-leakage assertions (`python/tests/test_align_acceptance.py`).  A
dense semantic oracle for the UNAPPLIED abstract function value (the
12-qubit curried λ itself; 16-qubit before the direct-boundary Lam
allocation repair) remains deferred with Align normalization and
is tracked in `docs/ALIGN_NORMALIZATION.md`.  The missing item is a
peephole plus one abstract-value oracle, not a soundness gap.

---

## 8. Coherent ⊕-introduction (`Sum_αβ`) — closed-premise Raw only; no sealed-Source introduction

The formal source calculus contains a coherent ⊕-introduction rule

$$
\dfrac{\Gamma_1 \vdash W_1 : A \qquad \Gamma_2 \vdash W_2 : B}
      {\Gamma_1, \Gamma_2 \vdash [W_1 \mid W_2] : A \oplus B}
$$

that produces an `A ⊕ B` value with a freshly-allocated tag qubit
prepped to `α|0⟩ + β|1⟩`, distinct from `Map_αβ(R_1, R_2) : (A ⊕ B) ⊸
(C ⊕ D)` (which transforms an already-tagged sum).

**What is implemented:** a CLOSED-PREMISE introduction exists at the
internal Raw layer and below — `Linear.sum_ α β r₁ r₂` lowers through
`Bridge.TSum` to the backend `Sum` node per
`docs/SUM_INTRODUCTION_DESIGN.md` (the Flat-Sum realization: canonical-
frame inclusions, inactive-context identity transport, exact-tag branch
coefficients, premise global phase promoted, padding fixed).

**What is deliberately NOT exposed:** the sealed `Source` calculus and
the `let%source` surface expose **no sum introduction at all** (see the
conformance fixture `test/source_conformance/reject/no_sum_introduction`),
and the Raw constructor takes **closed** premises only — there is no
open-premise (free-context) introduction anywhere.  Do not describe
Granthi as supporting general coherent ⊕-introduction at the user
surface.

**Status:** closed-premise Raw/backend introduction implemented and
tested; sealed-surface introduction intentionally absent in v1.0.0.

---

## 9. Legacy `EncodeQubit` / `DecodeQubit` — explicitly excluded

`EncodeQubit` and `DecodeQubit` (defined in
`python/src/lang/terms.py`) are Python direct-API primitives that
encode a qubit into a two-wire one-hot representation
(`Q → I + I` via CX + X, and back). This encoding is **superseded** by
the current log-tag layout, under which `Plus(one, one)` is a single
tag qubit with no payload — so the one-hot two-wire semantics does not
match the shipped representation.

These primitives are **outside the active formal interface**: they are
not exposed through the OCaml surface, not carried by the OCaml → Bridge
JSON encoding, and not reachable from the OCaml-only entry point that
the artifact prescribes for user-facing use. They remain in the Python
term IR only to keep the Python direct-API test suite
(`python/tests/test_encode_decode.py`) intact.

Both class docstrings carry an explicit `LEGACY` marker pointing at
this entry. The reviewer (R1)'s ART-7 concern is addressed by explicit
exclusion (as opposed to removal or realignment); users following the
OCaml-only pipeline will never encounter them, and the Python direct
API is itself deprecated for user-facing use (see README warnings).

**Status:** CONDITIONAL / documented exclusion. No fix required beyond
this entry.

---

| Limitation | Root cause | Fix path |
|:---|:---:|:---|
| 1a. Sum ≤ 8 summands | pytket | pytket `UnitaryNqBox` |
| 1b. PlusMap Strategy B ≤ 3 width (fallback) | pytket | pytket `UnitaryNqBox` (auto-flatten preferred) |
| 2. ExpInvolution ≤ 3 qubits | pytket | pytket `UnitaryNqBox` |
| 3. Feedback not compiled | language design | Future work |
| 4. No Python linearity checking | language design | Use OCaml pipeline |
| 6. Unequal-width DistL composition — **RESOLVED** | compilation strategy | Fixed by the shipped layout-frame repair (see `docs/LAYOUT_FRAME_REPAIR.md`) |
| 8. Coherent ⊕-introduction (`Sum_αβ`) — ART-5 | source-language primitive absent from surface | Design deferred; see `docs/SUM_INTRODUCTION_DESIGN.md` |
| 9. Legacy `EncodeQubit` / `DecodeQubit` — ART-7 | pre-log-tag one-hot encoding | Excluded via `LEGACY` docstring markers; not reachable from OCaml surface |

## 10. Block/Sum executable coverage

The executable Block/Sum backend uses an environment-aware direct lowering
for open branches. Its dense synthesis fallback is presently restricted to
closed blocks whose completed source and target share a canonical frame.
Blocks requiring dense synthesis across noncoincident frames are rejected
before emission. **This is an executable-coverage restriction, not a
restriction of the source calculus, denotational rule, or reference
emitter.**

Strategy is chosen by capability dispatch, before any circuit mutation:

```
if has_open_branches(block):        require fast_path_supports(block); emit_fast(block, env)
elif fast_path_supports(block):     emit_fast(block, env)
elif source_frame == target_frame:  synthesize_block(block)
else:                               reject: asymmetric Block synthesis
```

`fast_path_supports` holds when every summand is a single leaf, so branch
*i* owns exactly tag value *i* and exact-tag dispatch applies. Dense
synthesis is **never** invoked with `env=None` on an open block: compiling
an open branch standalone yields a unitary carrying its own free-variable
context wires, whose top-left corner is unrelated to the branch's action.
Splatting that would keep every index in range and silently miscompile —
which is what this dispatch exists to prevent.

Deferred to the frame-aware repair round — collected with the other three
deferred items under *The frame-aware round* in
`docs/COMPILER_INVARIANTS.md`. The repair is two-sided synthesis

$$
U_{\mathrm{sel}} = \sum_i \gamma_i\, j_i^+ U_i (j_i^-)^\dagger,
\qquad\text{equivalently}\qquad
U j_i^- = j_i^+ \gamma_i U_i,
$$

followed by the fixed canonical bijection from unused source words to
unused target words.  The branch inclusions/projections DO now exist
explicitly: the implementation records `SourcePortRef` provenance,
per-polarity `BranchMainProjection`s, completed-branch Blocks, and
`CutFace` interfaces (`python/src/compile/frames.py`), and the open-use
Block path compiles through them — this is exactly how
`ctrl_ho_eta_e2e` now compiles as blockdiag on its 80-dimensional
selected boundary with zero leakage and phase (§1b).  The remaining
restriction is precisely the **asymmetric CLOSED dense synthesis**
case: closed blocks whose completed source and target frames do not
coincide, where the currently recorded authority is still insufficient
and the term is rejected before emission rather than approximated.

Tests: `python/tests/test_nplusmap_frame_dispatch.py` — canonical frame,
reassociation invariance, open-branch routing, rejection before emission,
asymmetric-frame rejection.

## 11. `Pair(function value, data)` at a Python-API root — resolved 2026-09-07 (v1.0.2)

Compiling `Pair(f_value, data)` — a tensor pair whose first component
is a function value — at a Python-API root historically failed closed
with `ProvenanceError: route par^-: wire 0 is placed twice` (present
on v1.0.0 and v1.0.1). This was the same `par^-` route class as the
"Source higher-order specialization" limitation in §0 above, reached
from the Python side; both fell to the same repair (lambda values
allocated on their semantic boundary plus the direct Emit-CS
execution). The shape now compiles at a Python-API root, verified by
direct compilation on v1.0.2.

## 12. Continuation family (`Capture`, `HandleFamily`) — typed cuts, reachable from Source, 2026-12-09

The internal IR nodes are lowered by the typed-cut reference lowering
(`python/src/compile/cutgraph.py`; `docs/COMPILER_API_GUIDE.md`,
"Continuation Family"): one cut graph for the whole Source derivation,
then wires, then the existing gate emitter and frames. They are reachable
from OCaml through the sealed operations `Source.capture` and
`Source.Family.run` and the `let%handle f = u and g = v in body` surface
(`docs/PROGRAMMING_GUIDE.md` §9), which hold the ground witnesses
(`Source.Ground.t`). The continuation tests cover a callable extra transported through its
consumer's derivation (additive use in a later coherent case, use of the
case's own answer, captured context), a capture nested in another capture
or in a handler, an arm-dependent order of calls, an interface handed to
an abstract function inside an arm, a continuation applied on different
arm inputs, a nested family returning a lambda that owes the enclosing
call. The lowering has one rule per constructor and no plan read off the
program's syntax:

- *Variable* -- the binding's value; an abstract function is a port tree
  built from its type (an arrow in a domain reverses polarity; the signed
  tree is followed recursively, never flattened, so a callable inside a
  capture's answer or a port's question keeps both polarities).
- *Abstraction* -- a closure: the term with its captured environment, the
  same record as a root, a pair component, an operand or an exported value.
- *Application* -- an abstract head: the operand is delivered into its
  domain port, cell by cell, and its result exposed; a closure: its body
  lowered with the operand bound; a family interface: the provider run
  where it is applied, its extra settled in that scope; a not-yet-settled
  extra: a deferred application on placeholder results.
- *Capture* -- `X : (P ⊸ Q) ⊸ R` applied to a hole whose question is a port
  over `P` and whose answer is the signed value over `Q`; the continuation
  is the open function from the answer's sink (a data leaf binds its
  placeholder; a callable leaf is a function-shaped sink whose question is
  what the body supplied through that arrow) to `X`'s result.
- *Handling family* -- each interface is a call record (provider, `B`, `K`,
  promise); the client receives the interfaces in the declared shape; the
  node returns `C` beside the extras tree.
- *Faces* -- every data leaf of a port is a typed face: an abstract
  function's domain on the public carrier is FIXED (the canonical chart of
  its type), a hole's question and a continuation's or promise's open input
  are FLEXIBLE (they adopt the producer's chart); a data value's face is its
  issued chart, REQUIRED (None only while the value is open; a value is
  issued its type's canonical chart once, at its typed introduction; a
  compound value presents the joint chart of its components; a joint chart
  is split at a tensor by the producer's actual wire selection and certified
  by its ordered rows -- `undist_right` at `Q, One, Q ⊕ One` hands the qubit
  on wire 1 and the sibling its chart on wires 0, 2, 3 -- and one that does
  not factor yields projections, which no fixed consumer takes
  componentwise). Every fixed consumer -- an abstract port, a leaf's
  certified ingress, the export face -- is served by one cut transport that
  forms the common register from both issued spans (a narrower side
  extended by reserved |0> lines, a wider producer's extra wires left at
  |0>) before aligning: `dist_left` over a narrower or a wider producer and
  `undist_right` with a five-wire issued egress for a four-wide result are
  wiring. The match is one record (`MatchedCut`) that binding, emission and
  the receipts consume: a deferred supply of another span than the open
  face's incidences is carried onto its fixed consumer's chart before any
  placeholder is bound (the canonical chart of the face's type when no
  consumer fixed one) -- the comparison is on ordered charts, equal spans
  included, and a planner that reads an open face (a case planning its
  guards on a continuation's answer) records the chart it planned on as a
  demand first. A projected demand keeps its typed incidence group
  when it is forwarded or supplied together with its sibling. A coherent
  case passes its scrutinee's issued face through whatever its span. The
  join records a demand at the certified result type for any open arm
  before completing the arms on one carrier under their respective words.
  Extras declared inside a sector settle there. A case exit reconciles
  the extras its arms imported from an enclosing scope. One typed match serves every connection
  (`match_face`): a fixed consumer receives the producer's lines in its own
  chart (one exact basis permutation when they differ), a flexible one
  adopts the producer's; a fixed consumer handed an open face is served
  when the face is supplied -- by a continuation's argument, a promise's
  settlement, or carried on through another open face; a primitive and a
  leaf block's certified ingress are fixed faces (`twist_plus ⊗ id` on a
  distributed value beside an independent qubit aligns the component).
- *Coherent case* -- one decision occurrence per case; the lowering
  consumes only the *certified case plan* issued at the bridge boundary
  (`compile/caseplan.py`, from the sealed expansion `head;
  (DistR | WireIdentity); (PlusMap | NPlusMap); (UndistL | WireIdentity)`,
  each encoder matched by its exact shape with the encoder's own scrutinee
  path -- the scrutinee-through is always the left output component, so
  an arm whose result is itself a sum beside a width-zero `D1` scrutinee is
  read correctly: the scrutinee's side, the shared context, the arm ownership of the
  summand tree -- an arm standing where the map tree stops owns every leaf
  of the summand it faces -- the result type, and per arm the proof, the
  Source encoding `let (ctx, payload) = Id in UNPACK in (payload, body)`
  with UNPACK the tensor eliminations of a shared context of several
  binders, that the payload passes through); the legal rows come from the
  scrutinee's issued chart (a distributor's shared layout, or the chart's
  label order; an illegal row has no arm); the selector is read on the
  scrutinee's through path, disjoint from the arm's targets -- the wires
  constant within every leaf when they separate the leaves, else the
  complete legal row -- one sector per selector word, so `case tag : Q ⊕
  (Q ⊕ Q) {left | right}` runs the right arm under 01 and under 10 without
  recoding the tag and the one-label datatype case runs its sole arm with
  an empty guard; the scrutinee is a through face returned with its issued
  chart; the arms are lowered over the same bindings; a line delivered into a port or
  an open input supplied from a second sector is a guarded swap into its
  place; the exit routes the payload back onto the wires it came from,
  joins the `C` results onto one slot (aligning an arm's issued chart onto
  the first arm's under its word), reconciles every port cell the arms
  delivered into to one content per position, and settles the arms' extras
  once. A function leaving the case is *completed on a common argument
  carrier* in every sector -- its own circuit, captured data and provider
  cuts under that sector's word -- and exported as one open function; arms
  may return different circuits for one callable component
  (`common_residual`, `join_captured_data`), and identical commands of
  complementary words of ONE decision are merged by the scheduler (two
  decisions on one physical line never share a command: the two-case
  witness is `diag(H, S H)`).
- *Scheduling* -- a topological order of the per-line command chains in
  which commands of disjoint sectors are unordered; identical commands under
  complementary words of one decision merge into one command at the earlier
  occurrence when the later commutes up to it (shared-call hoisting, the
  optimization the architecture permits).
- *Receipts* -- `compile_with_artifacts` returns, after the root artifact,
  one `Artifact` per capture result, family and application of an open
  function or promised extra, each with a real cut id, its OWN faces as
  `input_frame` / `output_frame`, and a derived boundary: the ingress
  factors read before the cut's connections (a provider's or abstract
  head's carrier, a closure's captured resources, the argument -- each with
  its issued chart, an open face's with the chart it adopted when supplied),
  the egress factors issued plus the spent ingress groups in their
  post-transport charts. The owned match records the physical placement
  and sector. Guarded intermediate presentations feed the completed
  join's chart at the enclosing exit. The publisher keeps a correlated
  result and residual related on their shared coordinates. A captured
  interface contributes its provider dependencies to the ingress.
  A face open at
  the time of the cut has no presence in it; a factor without a chart, two
  factors on one qubit, or a transport of part of a factor are refused,
  never synthesized; a factor read along two typed paths onto the same
  lines with the same chart (an exit function whose result IS its
  argument) is one presence, and an open face supplied by another open
  face presents the chart the last face of its binding chain adopted;
  receipt bookkeeping never refuses plain compilation. The receipt's invariant -- every issued
  ingress word is sent by the circuit's gates to a row of the published
  egress chart -- is checked on the direct-answer witness (bridge test
  section 15), and receipts never change compilation on any dumped program
  (section 16).

**Cost.** The reference lowering is unoptimized by design: a provider
called in two arms is drawn under each arm's tag and the two copies are
merged afterwards by a greedy peephole. Most pins got cheaper (the OCaml
cost pins in `ocaml/test/continuations/test_source_continuations.ml`:
two interfaces 6→2 and 6→5, two extras 8→7, second case 9→6, one cut
8→7, capture on different arm inputs 5→2, two abstract interfaces 10→0),
but `coherent_h_one_arm` (`case tag {f x | f (H x)}` with one shared
provider) went from 5 gates to 8: the peephole pairs arm 0's post-call `H`
with arm 1's preparation `H` (a sound merge) and the provider's `CX` can
then no longer be shared. An alignment that prefers the shared call is a
follow-up optimization, not a correctness item (the exact matrix is
pinned in `test_source_continuations_bridge.py`).

Named refusals of the reference lowering (`CutGraphRefusal`, never a
silent miscompile): a cyclic wire connection or a cyclic dependency
through the continuation ports ("causal schedule", with its witness --
the acyclicity of every public derivation is the open proof obligation of
`ARCHITECTURE.md` §5); a function leaving a case without a recorded type;
an extra settled in one alternative and not in the other; an open input
supplied twice without a sector to distinguish the supplies, or a port
receiving two deliveries likewise (both linearity failures the typing
rules exclude); a producer chart and a consumer face with no common
register; **a raw sum-map arm that acts on its payload where the payload
is not presented in the arm's own chart** (an arm over several legal words,
or over a scrutinee in a non-canonical issued chart) -- a Source arm
forwards its payload by identity and is never refused; a raw `PlusMap` arm
acting on a grouped payload would need a certified payload transport,
which is not implemented. The general placement and Source-wide
acyclicity claims remain open. The architect's acceptance driver
(`granthi-coherent-case/check_architecture.sh`) passes all 20 sealed
Source runs in both modes and its 43 in-repo controls; the supplemental
review driver (`check_review_1036045.sh`) its 14 continuation checks (two
decisions on one line, the grouped case, the leaf entered through its
certified ingress, the chart through the join, the issued cut receipts, the
ordered abstract two-interface carrier); the typed-face driver
(`check_review_3d87cc9.sh`) its 6 checks (the right-grouped case, the
scrutinee's issued chart through the case, the distributed argument's
receipt and the abstract port); the compound-face driver
(`check_review_6222814.sh`) its 4 checks (the compound operand's joint
face, the shared context of two binders); the architect's joint-projection
oracle (`check_joint_projection_bfe4cb9.py`) and the common-carrier and
one-label witnesses of the architecture audit pass in both modes (bridge
test section 13); the preservation driver (`check_review_e0d2b16.sh`: the
common carrier in either direction, a wider issued egress at the export
face, the scrutinee's path when the arm returns a sum, each against every
legal column with phase and against materialization) passes its 15 checks
(bridge test section 14); the connected driver
(`check_connected_preservation_997349d.sh`: the open answer bound through
the matched cut against its direct control, the wider scrutinee through
its case, the join of a four- and a five-wire arm, and the AppCut receipt's
word-by-word invariant) passes its 12 checks and the receipt check (bridge
test section 15); the matched-cut review driver (`check_review_49eff07.sh`:
the delayed selector on all 64 initialized columns, receipts on four
programs identical to plain compilation) passes (section 16).

**Ordinary emitter, fixed in its own commit (2026-12-10).** `One.cases`
with a sole arm and no capture (`cont_review_one_label_plain`) reaches the
ordinary emitter's n-ary sum map, which asserted at least two branches.
The one-summand map is now admitted by the type checker and emitted
unconditioned (a width-zero tag; the branch's phase is the global phase);
`python/tests/test_nplusmap.py` pins the bare map and the bridge test's
section 13 both one-label programs.

**Published charts.** The lowering publishes the chart a leaf actually
issued (a distributor's shared layout, not the canonical one) in the
coordinates of the circuit returned, with the pending route applied once;
`compile_with_artifacts` on a closed continuation program returns one
root artifact with those charts. A leaf whose result is a tensor, or whose
own register is wider than its result, publishes canonical charts for the
components (recorded, not a refusal). Open programs (`compile(..., env=)`)
and programs without a continuation operation keep the ordinary emitter and
its artifacts.

**Ordinary emitter, fixed in its own commit (2026-12-09).**
`first_order_leaf_frame.ml ordinary` (`λs. λx. dist_left (s, x)`, no
continuation) reported the canonical codes of the result while emitting the
shared layout: a bare `DistL` reported its chart correctly, the defect was
in the lambda export, whose selected egress was the canonical chart of the
arrow type. A lambda's `[dom | cod]` carrier now presents its body's own
selected egress at the cod positions (`select_frames`, the `Lam` rule) and,
once the body has run, its body's *effective* egress (cut transports
included: `λs. λx. twist_plus (dist_left (s, x))` leaves through the
alignment the twist was entered by; `_lam_effective_egress`);
`python/tests/test_lam_export_frame.py` pins the legal columns against the
published chart in both modes for both programs.

**Oracles.** `python/tests/test_source_continuations_bridge.py` (80 OCaml-
dumped programs, exact phase-included operators in both permutation modes
-- basis columns gate by gate for the 13- and 14-qubit witnesses, 289
tests incl. the all-fixture receipt equivalence), `python/tests/test_caseplan.py` (the four exact encoder shapes
of the case certificate and their lookalikes), `python/tests/test_cutgraph_faces.py` (the chart laws of the
faces), `python/tests/test_continuation_lowering.py` (every admitted
program class against its plain equivalent or an exact matrix) and
`python/tests/test_continuations_spike.py` pass; the generator
`python/tests/test_continuation_generated.py` compares 150 seeded programs
with independently built plain references in both modes: 280 of 300 runs
agree and 20 are *reference refusals* -- the ordinary emitter refuses the
plain reference of 10 seeds with `ProvenanceError: Splice: the producer's
ingress (64) and egress (16) charts have different dimensions` (an
ordinary-emitter limit, below); none is a disagreement. The comparison is
exact on every declared result position (data and returned functions'
carriers alike); the two conventions it tolerates are a relabeling of the
fresh raw wires on the INPUT side (which raw qubit a returned function reads
its argument from; these carry no program input) and a permutation of the
spent INPUT-side output positions (a head's or provider's slot after its
call). Both are found by search and verified exactly on the sampled
columns; the search is over anonymous scratch factors only, never over a
typed result position.

**Public carrier of a returned function.** A closed lambda root is
`[dom | cod]` and a curried spine exposes every binder in order. A
function returned inside the result (a pair component, an escaping extra)
occupies `[dom | cod]` on fresh lines: a dom line the body delivers into a
port of the context is identified with that port's own wire -- the
exported continuation `λa. k (S a)` of `λpk. d(λh. let (p,k) = pk in k (S (h p)))`
draws its `S` on `k`'s port wire and its input slot shows `S a`, which is
how the identity law `λpk. d(λh. let (p,k) = pk in k (h p)) = λpk. pk`
reads that slot (`[3, 4, 5, 0, 1, 2]`). The ordinary emitter draws an
eager lambda value's argument on a fresh wire instead; the two agree on
every closed composition (`test_continuations_spike.py`, the closed
export applied to `λy. H y`), and differ only in that open-program
convention. A dom line the body leaves open is a fresh qubit; a dom line
that reaches the result shows a spare line (the eager lambda's layout
rule).

The public inverse distributors (`Op.undist_left`, `Op.undist_right`) take
`Ground_sum.t` evidence -- ground types and their finite sums, with a tensor
of ground types counting as ground -- for each type parameter; a tensor
that contains a non-ground sum is not admitted there, while the forward
distributors still take any `P.t`. The Source case rule is unchanged (the
backend's internal `UndistL` presentation of a case result is not the
public operation).

Ordinary-emitter limit, separate from the continuation machinery and
present on `main` (refused by a provenance check, never miscompiled): a
`Seq` whose producer applies an abstract function to a lambda value
(`S (g (λy. H y))`) presents one ingress state against four egress states;
the neutral capture form of the same program compiles.

Two ordinary defects the generator's reference programs exposed are fixed
on this branch, each by one rule rather than a patch:

- **Cut identity of lifted faces** (refused on `main` too): a lifted
  frame-default face (`frames._lift_chart`) was identified by its display
  label, so two β-reduced applications of one type under one pair presented
  the same id and the pair correctly refused (`par egress: result faces
  repeat a presenter`). The lifted factor now carries the identity of the
  cut it re-presents (the port's origin cut); the duplicate check stays.
  `python/tests/test_lift_identity.py` pins the exact matrix.
- **Placement of an eager lambda operand** (exposed by the coherent-block
  exit layout of 75e7afc; a silently wrong circuit on the committed
  compiler): an eager lambda handed to an abstract head took the wires at
  the operand's current offset; after a coherent block that offset held the
  head's own result wire, and `λ(y,b,x,r). (case b {x | x}, r (λt. CX(y,t)))`
  either refused (`route r_1^-: wire placed twice`) or put the CX on r's
  operand OUTPUT wire. A lambda in a value position is now a retained value:
  an eager operand is realized on the head's recorded domain ports with its
  captured context carried separately (the same path as `r k`), and a lambda
  pair component on free wires. `python/tests/test_lambda_operand_placement.py`
  pins the gate on the operand input wire and the full operator with its
  routing; `test_lam_value_in_pair.py` the pair case.

---

**What the executable backend covers** (qualified — see §10 for the
Block/Sum coverage restriction):

- Binary sums (`A ⊕ B`): all operations **whose branches meet the
  Block/Sum coverage conditions in §10**
- Nested sums up to 8 summands: auto-flattened to NPlusMap (preferred), with Strategy A/B fallback for opaque branches
- Tensor types: unlimited nesting depth and width
- Higher-order terms: Lam, Apply, Cup, Cap, Var, LetPair
- All gates with arbitrary control nesting via `QControlBox` (O(1) pytket boxes per ctrl level; primitive gate count is higher)
- Multi-controlled composites: `Ctrl(PlusMap(...))`, `Ctrl(ExpInvolution(...))`, etc.
- Full OCaml → Python → circuit pipeline

Cases outside §10's coverage are **rejected before emission**, never
silently miscompiled.
