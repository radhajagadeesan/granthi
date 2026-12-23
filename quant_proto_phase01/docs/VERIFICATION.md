# Verification and Reproduction

How to reproduce Granthi's verification results (v1.0.x) from a clean
checkout, and what to expect.  Counts below are the recorded baseline at
the v1.0.0 release (2026-09-05); suites grow over time, so treat them as
"at least" rather than frozen.

## Setup (order matters)

The OCaml suite invokes the Python backend, so install Python first:

```bash
cd quant_proto_phase01
pip install -r requirements.txt        # numpy, pytest, pytket

# OCaml 4.14 switch, then:
opam install dune ppxlib               # ppxlib >= 0.37 (frontend PPX)
```

## The verification surface

All commands from `quant_proto_phase01/` unless noted.

**1. Python backend suite** — expected: all pass (baseline 1570 passed, 0 failed):

```bash
PYTHONPATH=python/src pytest python/tests -q
```

The output-optimizer gates (`test_output_optimization.py`,
`test_output_optimization_source_census.py`, marker `optimization`) are
**skipped by default** because they roughly double the suite's runtime:
every sealed Source fixture is compiled once, optimized once over the full
35-attempt `full_exact_cx_v2` portfolio, and required to be exactly
operator-equal (phase included) with untouched compiler evidence.  Run them
explicitly (`reproduce.sh` always does):

```bash
PYTHONPATH=python/src pytest -q --run-optimization python/tests   # whole suite
PYTHONPATH=python/src pytest -q --run-optimization \
  python/tests/test_output_optimization.py \
  python/tests/test_output_optimization_source_census.py             # focused
```

`QPL_RUN_OPTIMIZATION=1` in the environment has the same effect as the flag.

The optimizer is off by default in the bridge, so existing requests are
byte-for-byte unchanged.  The demos opt in explicitly
(`Bridge.optimize_output := true`).  A demo then prints each circuit in
two parts: the compiler's own emission first, and the optimizer's
selected CX/TK1 circuit after it inside a delimited
`--- optimized realization (...) --- ... --- end optimized realization ---`
block whose header states the strict exact-unitary oracle's verdict for
that circuit on the machine that ran the demo; a demo's own summary line
quotes the optimized gate count as an inline span
`[[N gates, optimized; exact-unitary verified on this machine]]`, which
is checked the same way.  The optimized gate realization is
**machine-dependent**: pytket's synthesis passes break
floating-point ties differently on different CPUs, so two machines can
print two different gate lists for the same exact unitary (observed
2026-12-07 between a developer machine and the GitHub runner on the same
pytket wheel).  The compiler emission is pass-free and reproducible
byte-for-byte everywhere.

The sequential composition tests in `python/tests/test_compact_frames.py`
compare reordered four-bit joins with explicit relation rows and source
pairs. They also forbid enumerating large layouts when a 32-bit word is
embedded in a 35-wire register. The check covers a noncontiguous cut,
moving and localizing the result, and projecting it onto the next face.
The compact path requires a complete binary word on the recorded support
and bijective bit permutations on both sides of an identity transport.
Sparse alphabets and correlated relations retain their own checks.

The typed operation rewrite tests live in `python/tests/test_rewrite_protocol.py`,
`python/tests/test_operation_rewrite_phase.py`, and
`ocaml/test/test_source_inverse.ml`. They cover the ordinary bridge and
the PPX case path, both routing modes, absolute phase across very different
rotation sizes, unused tag words, and command counts before and after
rewriting. The Python tests compare complete carrier matrices. The
continuation bridge suite also checks that the inverse and representation
scope compose with sealed continuation programs using their issued faces.
Regression checks also compare decomposed and CX/TK1 costs for alternating
independent selectors, verify the fallback circuit and its receipts, and
cover equivalent sealed operations with independently generated binder names.
The routed-scope tests compare full carrier matrices for explicit scopes
and separately spelled return routes, including padded tags and a live
target outside the selected payload. They also check shared exchange
order with a relocated selector and compare ordinary compilation with
compilation that returns cut artifacts.
The local cost scorer is checked against whole-circuit box decomposition
and CX/TK1 rebasing, including angle-dependent counts and output routing.

**2. Complete OCaml build and test suite** — expected: exit 0:

```bash
cd ocaml
dune build
dune test
```

`dune test` includes, among the unit/property suites:

- **Frontend conformance** (`test/source_frontend/`): every valid
  fixture compiles and every reject fixture fails with its exact located
  diagnostic — baseline 9 compile-pass + 41 compile-fail fixtures, including
  `casepar`, `let%handle`, witness kinds and nested split patterns.
- **Sealed-interface conformance** (`test/source_conformance/`): the
  public Source signatures typecheck and the forbidden shapes are type
  errors — baseline 8 compile-pass + 32 compile-fail fixtures (ground
  evidence cannot be fabricated from `P.t`/`S.t` or substituted across
  same-width datatypes).
- **Continuation frontend** (`test/continuations/test_source_continuations`):
  capture and `let%handle` programs through the real bridge — pinned
  wires/gates/routing, circuit equality to handwritten sealed oracles, and
  the two-interface coherent programs, and the common boundary contract
  (the `D3` family, two extras consumed after the case, an escaping extra,
  an extra handed to an abstract head, a capture inside the handler, the
  callable extra through a second case and on the case's own answer, a
  capture over two dependent providers, the extra applied to the returned
  tag, two extras into one computation, a capture inside a handler applied
  on different arm inputs, a nested family returning a lambda that owes the
  enclosing call); the
  fixture dumper (`dump_continuation_fixtures`, 92 fixtures) supplies the
  phase-sensitive Python oracles in
  `python/tests/test_source_continuations_bridge.py`. These include eight
  `casepar` programs that check signed result positions in both routing modes.
  Capture, the handling family, and `casepar` use the typed-cut lowering
  in `python/src/compile/cutgraph.py`. The in-tree bridge tests cover
  inverse laws, coherent branch phase, retained answers and extras, and
  signed export of higher-order case results. They compare legal basis
  columns when the full circuit matrix would be too large. They also
  check that requesting receipts preserves the compiled circuit and its
  ordered boundary charts. The cycle verifier, the certified case
  encoders, and the typed face rules have dedicated tests in
  [`test_cutgraph_cycles.py`](../python/tests/test_cutgraph_cycles.py),
  [`test_caseplan.py`](../python/tests/test_caseplan.py), and
  [`test_cutgraph_faces.py`](../python/tests/test_cutgraph_faces.py).
  `python/tests/test_continuation_generated.py` generates well-typed
  continuation programs from the typing rules (seeded; providers with
  first-order, correlated and higher-order extras; direct, coherent,
  two-provider and captured producers; enclosing interfaces called or owed
  by providers; callable answers; nested families) beside an
  independently built ordinary reference compiled by the ordinary emitter
  and compares the operators: exactly on every declared result position,
  up to a relabeling of the fresh raw input wires and a permutation of the
  spent input-side positions (anonymous scratch factors; found by search
  and verified exactly; above pytket's 11-qubit simulation limit the
  columns of 65 basis inputs are simulated with numpy); a reference the ordinary emitter refuses is
  reported as a skip with the refusal, never as a pass
  (`python python/tests/test_continuation_generated.py 150`: 280 of 300
  runs agree, 20 reference refusals of the ordinary emitter, 0
  disagreements, 2026-12-09). Two ordinary pins the generator's references led to:
  `python/tests/test_lift_identity.py` (two β-reduced applications of one
  type in one pair, exact matrix) and
  `python/tests/test_lambda_operand_placement.py` (an eager lambda operand
  of an abstract head: the gate on the operand input wire and the full
  operator with its routing), with `test_lam_value_in_pair.py` for a lambda
  pair component. `python/tests/test_continuation_lowering.py` holds the lowering
  inventory: every admitted capture and family program class as a positive
  test against its plain equivalent or an exact matrix (its §8 checks the
  coherent-case import rule with a retained delivery into an abstract port
  and with a padded datatype), including the
  chart canaries (typed spent ports balance both polarities; the
  relational product keeps rows and ancestry; a retained application to a
  relational argument keeps the relation).
- **Semantic frontend tests** (`test_source_ppx_slice`,
  `test_source_ppx_ext`): concise programs circuit-equal (fidelity 1.0)
  to handwritten sealed oracles, with pinned wire/gate/permutation
  facts.
- **Datatype invariants** (`test_source_datatype_ops`): forward
  permutation convention, structural left-association pins, direct
  padding fixes at arities 5 and 11, involution certification, nominal
  separation.
- **Counterpart coverage** (`counterparts/run_counterparts`): the
  33-row ledger — 119 checks, 0 failed, plus ledger
  cross-validation and the anti-vacuity scan.
- **Documentation examples** (`examples/doc_examples`): every program in
  the Programming Guide compiles end-to-end.

**3. The demo battery** — expected: 31 golden demos passing against
their committed `.output` files, plus 2 no-fixture dumps
(`dump_abstract_qswitch`, `dump_select_5_inst`) exiting 0.  A golden
passes when everything outside the verified regions (the
optimized-realization blocks and the inline `[[...]]` count spans) is
byte-identical to the committed file AND every region in the fresh
output carries the oracle's "exact-unitary verified on this machine"
verdict (same number of regions as committed, delimiters paired).  The
per-demo rule is `artifact/golden_check.sh`, pinned by
`python/tests/test_golden_check.py` (an alternate verified count passes;
a missing delimiter or an unverified header fails).  A region whose gate
count differs from the committed one is reported as
`OPT-REALIZATION-DIFFERS` information, not as a failure:

```bash
cd .. && ./artifact/reproduce.sh
```

`reproduce.sh` exits nonzero on any difference in the compiler
emission, any verified region that is missing, unpaired or not verified,
any runtime error, **or any missing golden fixture** outside the two
documented dumps.

## What the checks establish

- The PPX frontend is a *semantic* component: the sealed calculus
  re-proves typing/linearity of everything it emits, and the oracle
  equalities prove it preserved meaning (a well-typed-but-wrong
  expansion would fail circuit equality).
- All four distributivity constructors compile gate-free, and the tested
  naturality witnesses (including the unequal-width probe
  `dist_l_naturality_probe`) pass at fidelity 1.0.
- Sequential composition is checked by the relational SeqCut authority;
  beta-reduced applications inherit exact boundaries from their argument
  artifacts.  Compositions the authority cannot certify are **refused**,
  never silently miscompiled.

## Honest notes

- Never regenerate a `.output` file to make a diff pass; a golden
  difference is a finding to report.  The goldens were regenerated
  twice, deliberately: when the optimizer opt-in was introduced
  (2026-10-10) and when the two-part output replaced byte-diffing of
  the machine-dependent optimized block (2026-12-07).  Both are recorded
  behaviour changes, not masked diffs.
- `docs/LIMITATIONS.md` is the sole current limitations authority.
- Align normalization (circuit-size optimization at splices) is
  deliberately deferred post-v1.0.0 and is not a correctness item; see
  `docs/ALIGN_NORMALIZATION.md`.
