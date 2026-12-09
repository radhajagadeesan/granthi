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

## 12. Continuation family (`Capture`, `HandleFamily`) — typed cuts, reachable from Source, 2026-12-08

The internal IR nodes compile through typed port pairings, retained
values (handles) and issued result faces (`docs/COMPILER_API_GUIDE.md`,
"Continuation Family"). They are reachable from OCaml through the sealed
operations `Source.capture` and `Source.Family.run` and the
`let%handle f = u and g = v in body` surface (`docs/PROGRAMMING_GUIDE.md`
§9), which hold the ground witnesses (`Source.Ground.t`). **Every program
the public typing rules admit for the two operations compiles**, including
when a callable extra is transported through its consumer's typing
derivation -- additive use in a later coherent case, use of the case's own
answer, captured context -- and when a capture is nested in another
capture or in a handler; the lowering is defined per typing rule as follows (the finite battery in
`python/tests/test_continuation_lowering.py` checks representative cases of
each, in both permutation modes, against the ordinary emitter's plain
equivalent or an exact matrix).

- **Abstraction** issues a typed view: a tracked binder's ports, with a
  lineage record of every connection made to them.
- **Application** composes views: a direct call delivers the argument into
  the head's domain port; handing a function to another function swaps
  their port cells. A capture reads its question and answer from the hole
  binder's lineage, so `d(λh. h p)`, `d(λh. S (g h))` and `d(g)` use the
  same three ports; an answer that lands in a context function's port is
  delivered into that port when the continuation is applied and presented
  as that port's own line when it is exported.
- **Nested capture** merges the inner fragment with the outer continuation
  it applies into one scheduling unit (identified lines, per-line order
  kept).
- **Binding and tensor projection** preserve owner and polarity: a
  handled call's answer is issued as a result tree mirroring its tensor
  shape (data placed, lambdas retained), so `let (b,kk) = f x in kk b`
  projects and β-applies the lambda; a provider whose result is computed by
  an abstract function exports `B` and `K` as that function's result port
  slices.
- **Coherent case**: each alternative is prepared in its own dependency
  order as an alternative-local family over the same providers and the
  alternatives are joined by the existing coherent block planner under the
  original tag (per-sector phases, one linear consumption per sector, the
  extras on the common typed output boundary in provider order). One common
  call serving both alternatives is scheduled once as an optimization.
  `case b {0 → g (f x); 1 → f (g x)}` is `diag(ZH, HZ) ⊗ I`; the argument may
  come from different components, an interface may be handed to an abstract
  function inside an arm, providers may be opaque. The block's result is
  routed to its own slot on exit, so a live sibling keeps its position.
- **Higher-order extras across the case** (one scope-import rule): an
  extra that an alternative does not consume is frozen on the common typed
  boundary (its live context lines, typed; its commands and ports recorded)
  and re-hosted after the block as one retained value, drawn once where the
  body actually consumes it -- `kf y` on shared context, `r k` with `r`
  abstract, a later coherent case using `k` in its alternatives (it is
  imported into those alternatives in turn), `k answer` on the case's own
  answer, `k b_out` on the returned tag, a capture or a nested family
  closing over `k`, two extras feeding one computation `kg (kf w)`, or the
  extra returned as data. The body after the case is compiled as written;
  nothing is planned from its syntax. `g (f x) | f (g x)` with extras `X`
  and `S` on later inputs is `diag(ZH, HZ) ⊗ X ⊗ S`; a correlated provider's
  extra `λw. CX(a', w)` applied after the case gives `CSWAP(b; x, y);
  CX(x, a); H(x); CX(a, w)`. An extra applied inside the arms has its gates
  under each sector's tag; an escaping extra's gates are drawn once, after
  the block.
- **Nested capture in a handler**: a captured computation may call the
  enclosing family's interfaces (`let (p,k) = d(λh. g (f (h x))) in k p`);
  the providers run in dependency order on the lines the value delivers, on
  the binder's own port, and the program routes exactly like `g (f x)`. A
  capture of a still-open continuation imports it (its pending commands and
  undischarged phase act on the capture's lines; a flushed upstream gate is
  never replayed, a phase is discharged once) together with its deferred
  provider calls and the deliveries it owed into enclosing ports. A deferred provider call whose answer is a
  callable connects that callable to the question the computation delivered
  into it (`u z = (λl. H l, z)`: `H` on `y`, `x` returned as `K`).
- **Spent ports** keep their codes: a port the family consumed leaves its
  boundary as a typed factor with the port's original code space (a `D3`
  slot: three codes on two wires), so ingress and egress count the same
  states (144 for `λu g. let%handle f = u in H (g f)` at `D3`).

**Completion argument, by typing rule.** The claim is that every program
the public typing rules admit for `Source.capture` and `Source.Family.run`
compiles to a circuit that preserves ownership (every wire is consumed by
exactly one derivation step), valid codes (every cut's ingress and egress
count the same states, with typed factors) and phase (every command and
every global phase is emitted exactly once, under the tag of the scope that
owns its lines). The lowering follows the rules:

- *Variable* -- a data variable is wires; a retained value is a handle (no
  wires) with a record: pending commands, phase, typed context on live
  lines, ports, owed deliveries (`port_targets`), owed provider calls
  (`iface_calls`). A retained value used as a value (returned, paired) is
  realized on a fresh `[dom | cod]` carrier and publishes a typed cut: its
  context factors in, the carrier out, consumed context as spent factors.
- *Abstraction* -- a lambda whose body names retained values of the
  enclosing scope is compiled with those values **imported** (one record
  each, typed `Deferred` binder, the binder slot reserved first); their
  exports settle the enclosing scope when the lambda value runs. Its ports
  are issued from the binder's lineage.
- *Application* -- a direct call delivers the argument into the head's
  domain port; a handle applied to data binds the argument wires to the
  record's input lines and emits what is now connected (`appcut:retained`);
  a handle handed to an abstract head is realized on the head's domain
  slot; a callable answer of a deferred provider call is connected to the
  question the computation delivered (`b_plan`). Each closes exactly one
  open port pair, so ownership is preserved; the cut carries the argument's
  recorded ingress beside the context factors, so codes balance.
- *Tensor introduction and elimination* -- a pair of a placed and a retained
  component is a result tree; `LetPair` projects by typed identity and
  publishes its own cut (producer's presented ingress beside the context the
  body reads; the body's egress). A tensor projection of an imported value
  is a projection of its record, never a copy.
- *Capture* -- issues `P` placed and `Q ⊸ R` retained with the hole's
  question/answer ports from the binder's lineage; a capture of a still-open
  value imports it (pending work only). A capture inside a handler calls the
  enclosing interfaces through scoped proxies, run in dependency order on
  the lines the value delivers.
- *Handled family* -- issues `C` placed and each `K_i` from the provider's
  own result pair (placed data, or retained with the provider's context);
  spent ports keep their codes. A provider or client body is a scope and
  imports what it names.
- *Coherent case* -- each alternative is an alternative-local family over
  the same providers under its own tag; a retained value in the shared
  context is imported into every alternative with its **own** record (one
  alternative cannot spend another's ports); the alternatives are joined on
  the common typed boundary by the block planner, each unconsumed value
  frozen there and re-hosted once after the block, with the same logical
  port and provider identities. Phase stays per sector; one linear
  consumption per sector.

*Evidence.* `python/tests/test_continuation_generated.py` generates
well-typed continuation programs from these rules (providers with
first-order, correlated and higher-order extras; direct, coherent,
two-provider and captured producers; consumers that apply later, apply
inside a later case, capture over, feed a nested family, hand to an
abstract head, apply on the returned answer, chain two extras, or return
the extra) together with an independently constructed ordinary reference
(the extras substituted and the hole application replaced), and compares
the two full operators (gates and routing above the simulation limit). Over
the first 120 seeds in both permutation modes every continuation program
compiles and all 240 runs agree with their reference (a reference the
ordinary emitter refused would be reported as a skip, never as a pass; none
is, after the two ordinary fixes below).

No well-typed continuation program is known to be refused. The named
refusals of the constant-and-yank round (an extra used under a binder the
consumer cut did not enclose, overlapping cuts of two extras, a cloned value
owing deliveries applied on different ports, a merged continuation owing a
delivery from an internal line) are closed by the scope-import rule, and
the two coherent-case programs of the architect's review (a capture inside
a handler applied on different arm inputs; a nested family returning a
lambda that owes the enclosing call) compile to their exact matrices
(`test_source_continuations_bridge.py` §9): an enclosing interface is one
logical resource imported into every alternative under its identity, a
provider's resources enter an alternative only with a call discharged
there, and an owed call travels through the join by identity. The same
rule with a retained delivery into an abstract head's port and with a
padded datatype (`D3`, three codes on two wires) in the shared context is
checked against the direct programs (`test_continuation_lowering.py` §8);
the two spent lines of an abstract head's slot leave in a path-dependent
order there (recorded, not a refusal).

Two frozen-record guards remain, both named refusals and both outside the
public typing rules' reach as far as is known: an escaping value that owes
a call of an interface that is NOT a scoped import of its scope (a sibling
provider of the same alternative-local family), and alternatives that
freeze DIFFERENT records for one escaping extra (different pending
commands, ports or obligations per sector). The first cannot arise from
`Source.Family.run`'s providers, which see only enclosing interfaces; the
second would need a provider whose returned lambda differs per sector,
which the shared providers of a coherent case exclude. Both stay as
checks so a program that reached them would be refused, never
miscompiled.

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

With both, all 240 generator runs agree with their references.

Recorded, not a refusal: the factor a retained application lifts from a
frame-origin argument chart keeps that chart's name (`Q=frame`) and no
logical type; a context function whose port supplied the question is
carried on its remaining lines typed as the qubit tensor of their width;
lines no typed leaf covers are carried likewise (`spent` rest factor).

Closed export of a retained continuation (fixed at the frontend
integration, 2026-12-08): a continuation whose fragment hands the hole's
answer to a function of the captured context (`λh. k (h p)`) is exported
as a value with the eager lambda value's layout rule -- the context
port's spent line is the exported input slot, the line the argument
travelled on is a leftover -- so `λpk. d(λh. let (p,k) = pk in k (h p))`
routes exactly like `λpk. pk` at `(P ⊗ (Q ⊸ R)) ⊸ (P ⊗ (Q ⊸ R))`, as the
first law `λa. let (p,k) = d(a) in λh. k (h p)` already did at
`((P ⊸ Q) ⊸ R)`. Both laws are pinned against the sealed identity lambda
at unequal widths, a zero-width factor and padded datatypes
(`python/tests/test_source_continuations_bridge.py`), and against the
eager lambda value with a gate before the context call
(`test_continuations_spike.py`, section L).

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
