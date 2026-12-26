# src/backends/optimize.py
"""Correctness-first, opt-in, post-compilation portfolio optimizer.

Operates on the gate body and the explicit output map of a completed
`Compiled` result. It never operates on the
compiler's internals.  The compiler's artifacts (frames, ports, selected
boundary, provenance, coherent-sharing certificates, audit registries) are
the derivation's evidence and are left untouched; the optimizer rewrites a
fresh copy of the final pytket circuit only, and returns it beside the
original as separately evidenced output.

Semantic contract (section 5 of the handoff): a transformed circuit is
accepted only when its full ambient operator equals the source's EXACTLY --
including global phase and wire order.  Granthi distinguishes (iX)(iX) = -I
from +I, and a phase that is global on an isolated payload becomes relative
once the payload is controlled or placed in an additive block, so no
up-to-phase oracle is ever used here.

Version 1 scope: one portfolio (`full_exact_cx_v2`), one output target
(`cx_tk1_v1`), one cost model (`cx_tk1_lex_v1`), one verification policy
(`strict_exact_matrix`).  A circuit too wide for the exact matrix oracle
receives no transformed winner; the untouched source is returned instead.

Reproducibility is part of the contract: the selected circuit for a given
source must be byte-identical across processes.  `full_exact_cx_v1` (the
43-attempt table of the design handoff) was never released: in pinned pytket
2.11 `OptimisePhaseGadgets` returns a different (exactly equal) gate
realization on every process, which made demo goldens non-reproducible.
`full_exact_cx_v2` is that table without the four phase-gadget rows, and the
pass is held in `NONREPRODUCIBLE_PASSES` so no profile can register it.
"""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backends.wiring import logical_matrix, split_wiring
from core.perm import WirePerm, compose, identity, inverse
from pytket.circuit import Circuit, OpType
from pytket.predicates import CompilationUnit
from pytket import passes as _pytket_passes
import pytket as _pytket

if TYPE_CHECKING:  # pragma: no cover - typing only; never imported at runtime
    from compile.to_pytket import Compiled


# ===========================================================================
# Identifiers fixed by version 1
# ===========================================================================

OPTIMIZER_SCHEMA_VERSION = "qpl-pytket-output-optimization-v1"
FINGERPRINT_SCHEMA = "qpl-circuit-fingerprint-v1"
PORTFOLIO_ID = "full_exact_cx_v2"
TARGET_ID = "cx_tk1_v1"
COST_MODEL_ID = "cx_tk1_lex_v1"
VERIFICATION_STRICT_EXACT = "strict_exact_matrix"
FAILURE_FALLBACK_SOURCE = "fallback_source"
FAILURE_RAISE_IF_NO_VALIDATED_TARGET = "raise_if_no_validated_target"
VERIFICATION_CLASS_EXACT = "independently-exact-verified"

TARGET_GATE_SET = frozenset({OpType.CX, OpType.TK1})

# Passes whose contract is outside QPL exact semantics (section 10).  A
# profile naming one of these can never be registered; this is an invariant,
# not a candidate rejection.
HARD_EXCLUDED_PASSES = frozenset({
    "PauliSimp", "GreedyPauliSimp", "GuidedPauliSimp", "PauliSquash",
    "CliffordResynthesis", "ZXGraphlikeOptimisation", "RemovePhaseOps",
    "RoundAngles", "SimplifyInitial", "ContextSimp", "SimplifyMeasured",
    "DelayMeasures", "DefaultMappingPass", "FullMappingPass",
    "RoutingPass", "PlacementPass", "NaivePlacementPass",
    "RenameQubitsPass", "FlattenRegisters", "FlattenRelabelRegistersPass",
    "RepeatPass", "RepeatWithMetricPass", "RepeatUntilSatisfiedPass",
})

# Exact but NOT reproducible across processes in pinned pytket 2.11: the
# pass emits a different (equal) gate realization per process, so a golden
# or report built from it cannot be byte-identical run to run.  Enforced at
# registration like a hard exclusion; re-admitting a pass here requires a
# cross-process reproducibility proof and a new portfolio ID.
NONREPRODUCIBLE_PASSES = frozenset({"OptimisePhaseGadgets"})

# Non-unitary / classical surface the optimizer refuses on either side.
_NONUNITARY_OPTYPE_NAMES = (
    "Measure", "Reset", "Collapse", "Create", "Discard", "Barrier",
    "Conditional", "SetBits", "CopyBits", "ClassicalExpBox",
    "RangePredicate", "ExplicitPredicate", "ExplicitModifier", "MultiBit",
    "ClassicalTransform", "WASM", "ClExpr", "CustomGate", "Input", "Output",
    "ClInput", "ClOutput", "WASMInput", "WASMOutput", "RNGInput",
    "RNGOutput", "RNGSeed", "RNGBound", "RNGIndex", "RNGNum", "JobShotNum",
)
NONUNITARY_OPTYPES = frozenset(
    getattr(OpType, name) for name in _NONUNITARY_OPTYPE_NAMES
    if hasattr(OpType, name))


# ===========================================================================
# Errors
# ===========================================================================

class OptimizationError(Exception):
    """Base class for optimizer errors."""


class OptimizationConfigError(OptimizationError):
    """Malformed or unsupported configuration; raised before optimization."""


class OptimizationInputError(OptimizationError):
    """The source input is not a materialized, unitary compiler result."""


class OptimizerInvariantError(OptimizationError):
    """The optimizer breached its own contract (e.g. source mutation)."""


class FingerprintSchemaError(OptimizationError):
    """A box ID had an unexpected shape; fingerprinting fails closed."""


class NoValidatedTargetError(OptimizationError):
    """Strict policy: no validated target output could be produced."""

    def __init__(self, message: str, *, source, report: "OptimizationReport"):
        super().__init__(message)
        self.source = source
        self.report = report


class CandidateRejected(Exception):
    """Internal: one candidate failed a gate.  Carries a concrete reason."""

    def __init__(self, reason: str, detail: Optional[Dict[str, Any]] = None):
        super().__init__(reason)
        self.reason = reason
        self.detail = dict(detail or {})


# ===========================================================================
# Configuration
# ===========================================================================

def default_command_limit(source_command_count: int) -> int:
    return max(
        source_command_count,
        min(100000, max(4096, 32 * max(1, source_command_count))),
    )


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    optimizer_schema_version: str = OPTIMIZER_SCHEMA_VERSION
    portfolio_id: str = PORTFOLIO_ID
    target_id: str = TARGET_ID
    cost_model_id: str = COST_MODEL_ID
    verification: str = VERIFICATION_STRICT_EXACT
    include_repaired_swap_profiles: bool = True
    exact_matrix_budget_bytes: int = 536870912
    exact_matrix_allocation_multiplier: int = 8
    exact_matrix_hard_qubit_cap: int = 10
    # None means "derive from the source command count" (section 6 formula).
    candidate_command_limit: Optional[int] = None
    candidate_timeout_seconds: Optional[float] = None
    candidate_parallelism: int = 1
    failure_policy: str = FAILURE_FALLBACK_SOURCE
    # Retained for schema stability; no allowlisted 2.11 pass takes a seed.
    seed: Optional[int] = None
    exact_atol: float = 1e-9

    def validate(self) -> "OptimizationConfig":
        def bad(msg):
            raise OptimizationConfigError(msg)
        if self.optimizer_schema_version != OPTIMIZER_SCHEMA_VERSION:
            bad(f"unsupported optimizer schema {self.optimizer_schema_version!r}")
        if self.portfolio_id != PORTFOLIO_ID:
            bad(f"unsupported portfolio {self.portfolio_id!r}")
        if self.target_id != TARGET_ID:
            bad(f"unsupported output target {self.target_id!r}")
        if self.cost_model_id != COST_MODEL_ID:
            bad(f"unsupported cost model {self.cost_model_id!r}")
        if self.verification != VERIFICATION_STRICT_EXACT:
            bad(f"unsupported verification policy {self.verification!r} "
                f"(version 1 supports only {VERIFICATION_STRICT_EXACT!r})")
        if self.include_repaired_swap_profiles is not True:
            bad(f"{PORTFOLIO_ID} fixes include_repaired_swap_profiles=True; "
                "a reduced sweep needs a different versioned portfolio ID")
        if (not isinstance(self.exact_matrix_budget_bytes, int)
                or isinstance(self.exact_matrix_budget_bytes, bool)
                or self.exact_matrix_budget_bytes <= 0):
            bad("exact_matrix_budget_bytes must be a positive int")
        if (not isinstance(self.exact_matrix_allocation_multiplier, int)
                or isinstance(self.exact_matrix_allocation_multiplier, bool)
                or self.exact_matrix_allocation_multiplier <= 0):
            bad("exact_matrix_allocation_multiplier must be a positive int")
        if (not isinstance(self.exact_matrix_hard_qubit_cap, int)
                or isinstance(self.exact_matrix_hard_qubit_cap, bool)
                or self.exact_matrix_hard_qubit_cap <= 0):
            bad("exact_matrix_hard_qubit_cap must be a positive int")
        if self.candidate_command_limit is not None and (
                not isinstance(self.candidate_command_limit, int)
                or isinstance(self.candidate_command_limit, bool)
                or self.candidate_command_limit <= 0):
            bad("candidate_command_limit must be None or a positive int")
        if self.candidate_timeout_seconds is not None:
            bad("candidate_timeout_seconds must be null in version 1 "
                "(operational timeouts are deferred)")
        if self.candidate_parallelism != 1:
            bad("candidate_parallelism is fixed to 1 in version 1")
        if self.failure_policy not in (FAILURE_FALLBACK_SOURCE,
                                       FAILURE_RAISE_IF_NO_VALIDATED_TARGET):
            bad(f"unknown failure_policy {self.failure_policy!r}")
        if self.seed is not None and (
                not isinstance(self.seed, int) or isinstance(self.seed, bool)):
            bad("seed must be None or an int")
        if (not isinstance(self.exact_atol, float)
                or not (0.0 < self.exact_atol < 1e-3)):
            bad("exact_atol must be a float in (0, 1e-3)")
        return self

    def command_limit_for(self, source_command_count: int) -> int:
        if self.candidate_command_limit is not None:
            return self.candidate_command_limit
        return default_command_limit(source_command_count)

    def to_json(self) -> Dict[str, Any]:
        return {
            "optimizer_schema_version": self.optimizer_schema_version,
            "portfolio_id": self.portfolio_id,
            "target_id": self.target_id,
            "cost_model_id": self.cost_model_id,
            "verification": self.verification,
            "include_repaired_swap_profiles": self.include_repaired_swap_profiles,
            "exact_matrix_budget_bytes": self.exact_matrix_budget_bytes,
            "exact_matrix_allocation_multiplier":
                self.exact_matrix_allocation_multiplier,
            "exact_matrix_hard_qubit_cap": self.exact_matrix_hard_qubit_cap,
            "candidate_command_limit": self.candidate_command_limit,
            "candidate_timeout_seconds": self.candidate_timeout_seconds,
            "candidate_parallelism": self.candidate_parallelism,
            "failure_policy": self.failure_policy,
            "seed": self.seed,
            "exact_atol": self.exact_atol,
            "cost_objective": ["n_2qb_gates", "depth_2q", "n_gates", "depth"],
        }


def full_cx_config(**overrides) -> OptimizationConfig:
    """The one reproducible version 1 default, validated."""
    return OptimizationConfig(**overrides).validate()


# ===========================================================================
# Canonical JSON encodings
# ===========================================================================

def encode_unit(unit) -> List[Any]:
    return [str(unit.reg_name), [int(i) for i in unit.index]]


def encode_permutation(circuit: Circuit) -> List[List[Any]]:
    perm = circuit.implicit_qubit_permutation()
    return [[encode_unit(q), encode_unit(perm[q])] for q in circuit.qubits]


def is_identity_permutation(circuit: Circuit) -> bool:
    perm = circuit.implicit_qubit_permutation()
    return all(perm[q] == q for q in circuit.qubits)


def gate_histogram(circuit: Circuit) -> List[List[Any]]:
    counts: Dict[str, int] = {}
    for cmd in circuit.get_commands():
        name = cmd.op.type.name
        counts[name] = counts.get(name, 0) + 1
    return [[name, counts[name]] for name in sorted(counts)]


def strip_nondeterministic_uuid_ids(obj):
    """Drop `id` only where a sibling string `type` ends in `Box` and the id
    is a UUID; fail closed on any other box-ID shape.  Everything else,
    including list order, is retained verbatim."""
    if isinstance(obj, dict):
        out = {}
        box_typed = isinstance(obj.get("type"), str) and obj["type"].endswith("Box")
        for key, value in obj.items():
            if key == "id" and box_typed:
                if not isinstance(value, str):
                    raise FingerprintSchemaError(
                        f"box {obj['type']!r} has a non-string id {value!r}")
                try:
                    uuid.UUID(value)
                except ValueError as error:
                    raise FingerprintSchemaError(
                        f"box {obj['type']!r} id {value!r} is not a UUID"
                    ) from error
                continue
            out[key] = strip_nondeterministic_uuid_ids(value)
        return out
    if isinstance(obj, list):
        return [strip_nondeterministic_uuid_ids(v) for v in obj]
    return obj


def _canonical_json_bytes(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def circuit_fingerprint(circuit: Circuit) -> str:
    payload = {
        "schema": FINGERPRINT_SCHEMA,
        "circuit": strip_nondeterministic_uuid_ids(circuit.to_dict()),
        "qubits": [encode_unit(q) for q in circuit.qubits],
        "bits": [encode_unit(b) for b in circuit.bits],
        "implicit_permutation": encode_permutation(circuit),
        "phase": float(circuit.phase),
    }
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _json_value(value):
    """Render a pass constructor argument as a JSON primitive."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (set, frozenset)):
        return sorted(_json_value(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return repr(value)


# ===========================================================================
# Pass registry and portfolio
# ===========================================================================

@dataclass(frozen=True, slots=True)
class PassStep:
    """One allowlisted pytket pass with its exact constructor arguments."""
    name: str
    kwargs: Tuple[Tuple[str, Any], ...] = ()
    # The swap-repair step: identity must hold immediately afterwards.
    assert_identity_after: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name,
                "kwargs": {k: _json_value(v) for k, v in self.kwargs},
                "assert_identity_after": self.assert_identity_after}


def resolve_pass_constructor(name: str):
    """Lazily resolve one pytket pass constructor; None when unavailable.
    Never substitutes a similarly named pass; never admits an exclusion."""
    if name in HARD_EXCLUDED_PASSES:
        raise OptimizerInvariantError(
            f"pass {name!r} is on the hard-exclusion list and cannot be "
            "registered in the trusted portfolio")
    if name in NONREPRODUCIBLE_PASSES:
        raise OptimizerInvariantError(
            f"pass {name!r} is not reproducible across processes in the "
            "pinned pytket and cannot be registered in the portfolio")
    return getattr(_pytket_passes, name, None)


def _build_pass(step: PassStep):
    ctor = resolve_pass_constructor(step.name)
    if ctor is None:
        raise CandidateRejected(
            "pass-unavailable", {"pass": step.name,
                                 "pytket_version": _pytket.__version__})
    try:
        return ctor(**dict(step.kwargs))
    except Exception as error:  # third-party constructor failure
        raise CandidateRejected(
            "pass-construction-failed",
            {"pass": step.name, "error": f"{type(error).__name__}: {error}"})


RR = PassStep("RemoveRedundancies")
REPAIR = PassStep("RemoveImplicitQubitPermutation", assert_identity_after=True)
TK2LOWER = (PassStep("NormaliseTK2"),
            PassStep("DecomposeTK2", (("allow_swaps", False),)))
DEBOX = PassStep("DecomposeBoxes")


def _full(allow_swaps: bool, target: OpType) -> PassStep:
    return PassStep("FullPeepholeOptimise",
                    (("allow_swaps", allow_swaps), ("target_2qb_gate", target)))


def _clifford(allow_swaps: bool, target: OpType) -> PassStep:
    return PassStep("CliffordSimp",
                    (("allow_swaps", allow_swaps), ("target_2qb_gate", target)))


def _kak(allow_swaps: bool, target: OpType) -> PassStep:
    return PassStep("KAKDecomposition",
                    (("target_2qb_gate", target), ("cx_fidelity", 1.0),
                     ("allow_swaps", allow_swaps)))


def _base_profile_table() -> Tuple[Tuple[str, Tuple[PassStep, ...], bool], ...]:
    """The handoff's section-9 table in normative order, minus the four
    `OptimisePhaseGadgets` rows (see NONREPRODUCIBLE_PASSES):
    (stable profile id, core sequence, has early-debox variant)."""
    CX, TK2 = OpType.CX, OpType.TK2
    return (
        ("rr", (RR,), False),
        ("commute_rr", (PassStep("CommuteThroughMultis"), RR), True),
        ("synth_tket_rr", (PassStep("SynthesiseTket"), RR), True),
        ("synth_tk_rr", (PassStep("SynthesiseTK"), RR), True),
        ("peephole2q_noswap_rr",
         (PassStep("PeepholeOptimise2Q", (("allow_swaps", False),)), RR), True),
        ("full_cx_noswap_rr", (_full(False, CX), RR), True),
        ("full_tk2_noswap_lower_rr", (_full(False, TK2), *TK2LOWER, RR), True),
        ("clifford_cx_noswap_full_rr",
         (_clifford(False, CX), _full(False, CX), RR), True),
        ("clifford_tk2_noswap_full_lower_rr",
         (_clifford(False, TK2), _full(False, TK2), *TK2LOWER, RR), True),
        ("kak_cx_noswap_rr", (_kak(False, CX), RR), True),
        ("kak_tk2_noswap_lower_rr", (_kak(False, TK2), *TK2LOWER, RR), True),
        ("threeq_noswap_rr",
         (PassStep("ThreeQubitSquash", (("allow_swaps", False),)), RR), True),
        ("full_cx_swap_repair_rr", (_full(True, CX), REPAIR, RR), True),
        ("full_tk2_swap_repair_lower_rr",
         (_full(True, TK2), REPAIR, *TK2LOWER, RR), True),
        ("clifford_cx_swap_repair_full_rr",
         (_clifford(True, CX), REPAIR, _full(False, CX), RR), True),
        ("clifford_tk2_swap_repair_full_lower_rr",
         (_clifford(True, TK2), REPAIR, _full(False, TK2), *TK2LOWER, RR), True),
        ("kak_cx_swap_repair_rr", (_kak(True, CX), REPAIR, RR), True),
        ("kak_tk2_swap_repair_lower_rr",
         (_kak(True, TK2), REPAIR, *TK2LOWER, RR), True),
    )


EXPECTED_BASE_PROFILES = 18
EXPECTED_TRANSFORMED_ATTEMPTS = 35


@dataclass(frozen=True, slots=True)
class Profile:
    attempt_index: int
    profile_id: str
    early_debox: bool
    steps: Tuple[PassStep, ...]

    def to_json(self) -> Dict[str, Any]:
        return {"attempt_index": self.attempt_index,
                "profile_id": self.profile_id,
                "early_debox": self.early_debox,
                "steps": [s.to_json() for s in self.steps]}


def build_portfolio(config: OptimizationConfig) -> Tuple[Profile, ...]:
    """The 35 transformed attempts of `full_exact_cx_v2` in normative order."""
    config.validate()
    profiles: List[Profile] = []
    for profile_id, core, has_debox in _base_profile_table():
        for step in core:
            # Registration-time check: the table can never name an exclusion.
            resolve_pass_constructor(step.name)
        profiles.append(Profile(len(profiles), profile_id, False, tuple(core)))
        if has_debox:
            profiles.append(Profile(len(profiles), f"debox__{profile_id}", True,
                                    (DEBOX, *core)))
    if len(profiles) != EXPECTED_TRANSFORMED_ATTEMPTS:
        raise OptimizerInvariantError(
            f"portfolio {PORTFOLIO_ID} built {len(profiles)} attempts, "
            f"expected {EXPECTED_TRANSFORMED_ATTEMPTS}")
    if len(set(p.profile_id for p in profiles)) != len(profiles):
        raise OptimizerInvariantError("portfolio profile IDs are not distinct")
    return tuple(profiles)


# The common CX/TK1 finalizer (section 9).  Applied to the scoring-baseline
# copy and to every candidate; the final identity check is asserted, never
# inferred from pass arguments.
FINALIZER_STEPS: Tuple[PassStep, ...] = (
    PassStep("RemoveImplicitQubitPermutation"),
    DEBOX,
    PassStep("AutoRebase",
             (("gateset", frozenset(TARGET_GATE_SET)), ("allow_swaps", False))),
    PassStep("SquashTK1"),
    RR,
    PassStep("RemoveImplicitQubitPermutation"),
)


# ===========================================================================
# Exact-oracle admission (section 7)
# ===========================================================================

def exact_matrix_bytes(n_qubits: int) -> int:
    return 16 * (4 ** n_qubits)


def exact_oracle_admitted(n_qubits: int, config: OptimizationConfig) -> bool:
    """Checked BEFORE any get_unitary() call."""
    if n_qubits > config.exact_matrix_hard_qubit_cap:
        return False
    return (config.exact_matrix_allocation_multiplier
            * exact_matrix_bytes(n_qubits)) <= config.exact_matrix_budget_bytes


# ===========================================================================
# Source validation and immutability snapshot
# ===========================================================================

def _unitary_surface_violations(circuit: Circuit) -> List[str]:
    found = []
    if circuit.bits or circuit.n_bits:
        found.append(f"bits:{[encode_unit(b) for b in circuit.bits]}")
    for cmd in circuit.get_commands():
        if cmd.op.type in NONUNITARY_OPTYPES:
            found.append(f"nonunitary:{cmd.op.type.name}")
        if cmd.bits:
            found.append(f"classical-args:{cmd.op.type.name}")
    return found


def validate_materialized_unitary_baseline(compiled) -> Circuit:
    """Strict check for callers requiring named physical outputs."""
    return _validate_baseline(compiled, fixed=True)


def _validate_baseline(compiled, *, fixed: bool) -> Circuit:
    circuit = getattr(compiled, "circuit", None)
    perm = getattr(compiled, "perm", None)
    if not isinstance(circuit, Circuit):
        raise OptimizationInputError("source has no pytket Circuit")
    new_to_old = getattr(perm, "new_to_old", None)
    if new_to_old is None:
        raise OptimizationInputError("source has no WirePerm")
    work = tuple(getattr(compiled, "work_qubits", ()))
    if (sorted(new_to_old) != list(range(len(new_to_old))) or
            work != tuple(range(len(new_to_old), circuit.n_qubits)) or
            len(new_to_old) + len(work) != circuit.n_qubits):
        raise OptimizationInputError("output assignment does not cover circuit and workspace")
    if fixed and list(new_to_old) != list(range(len(new_to_old))):
        raise OptimizationInputError(
            f"source WirePerm {list(new_to_old)} is not the identity; "
            "compile with materialize=True")
    if not is_identity_permutation(circuit):
        raise OptimizationInputError(
            "source circuit carries a non-identity implicit qubit permutation")
    violations = _unitary_surface_violations(circuit)
    if violations:
        raise OptimizationInputError(
            f"source circuit is not a pure unitary surface: {violations}")
    return circuit


_RETAINED_FIELDS = ("log", "input_frame", "output_frame", "input_ports",
                    "output_ports", "selected_boundary", "factorization")
_AUDIT_REGISTRIES = ("_CS_PLANNED", "_CS_EXECUTED", "_CS_UNSUPPORTED",
                     "_USE_BLOCK_OBSERVED")


def _frame_signature(frame):
    if frame is None:
        return None
    return (repr(getattr(frame, "logical", None)),
            getattr(frame, "n_qubits", None),
            tuple(getattr(frame, "codes", ()) or ()))


def _registry_snapshot():
    """Identity snapshot of the compiler audit registries WITHOUT importing
    the compiler; absent when the compiler module is not loaded."""
    module = sys.modules.get("compile.to_pytket")
    if module is None:
        return None
    return {name: tuple(id(x) for x in getattr(module, name, ()))
            for name in _AUDIT_REGISTRIES}


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    raw_json: str
    commands: str
    phase: float
    qubits: Tuple[Any, ...]
    bits: Tuple[Any, ...]
    implicit: Tuple[Tuple[Any, Any], ...]
    fingerprint: str
    retained_ids: Tuple[Tuple[str, int], ...]
    retained_frames: Tuple[Any, Any]
    root_cut_id: Any
    registries: Any


def snapshot_source(compiled, circuit: Circuit) -> _SourceSnapshot:
    return _SourceSnapshot(
        raw_json=json.dumps(circuit.to_dict(), sort_keys=True),
        commands=repr(circuit.get_commands()),
        phase=float(circuit.phase),
        qubits=tuple(circuit.qubits),
        bits=tuple(circuit.bits),
        implicit=tuple((q, circuit.implicit_qubit_permutation()[q])
                       for q in circuit.qubits),
        fingerprint=circuit_fingerprint(circuit),
        retained_ids=tuple((name, id(getattr(compiled, name, None)))
                           for name in _RETAINED_FIELDS),
        retained_frames=(_frame_signature(getattr(compiled, "input_frame", None)),
                         _frame_signature(getattr(compiled, "output_frame", None))),
        root_cut_id=getattr(compiled, "root_cut_id", None),
        registries=_registry_snapshot(),
    )


def assert_source_unchanged(compiled, circuit: Circuit, before: _SourceSnapshot):
    after = snapshot_source(compiled, circuit)
    if getattr(compiled, "circuit", None) is not circuit:
        raise OptimizerInvariantError("source Compiled.circuit was replaced")
    checks = (
        ("raw circuit dict", before.raw_json, after.raw_json),
        ("commands", before.commands, after.commands),
        ("phase", before.phase, after.phase),
        ("qubits", before.qubits, after.qubits),
        ("bits", before.bits, after.bits),
        ("implicit permutation", before.implicit, after.implicit),
        ("fingerprint", before.fingerprint, after.fingerprint),
        ("retained authority identities", before.retained_ids, after.retained_ids),
        ("retained frames", before.retained_frames, after.retained_frames),
        ("root_cut_id", before.root_cut_id, after.root_cut_id),
    )
    for label, x, y in checks:
        if x != y:
            raise OptimizerInvariantError(f"source {label} changed during optimization")
    if before.registries is not None and after.registries != before.registries:
        raise OptimizerInvariantError(
            "optimizer execution changed a compiler audit registry")


# ===========================================================================
# Candidate execution
# ===========================================================================

@dataclass(frozen=True, slots=True)
class PassRecord:
    name: str
    params: Any
    applied: bool
    commands_after: int

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "params": self.params,
                "applied": self.applied, "commands_after": self.commands_after}


class _Runner:
    """Applies passes one at a time through a CompilationUnit in audit mode,
    recording each, and enforcing the deterministic command limit after
    every pass."""

    def __init__(self, command_limit: int, route=None, work=()):
        self.work = work
        self.route = route  # None requires a physical output in the given order.
        self.command_limit = command_limit
        self.records: List[PassRecord] = []

    def extract(self, circuit):
        body, moved = split_wiring(circuit)
        self.route = compose(self.route, moved)
        return body

    def run(self, circuit: Circuit, step: PassStep, *, phase: str) -> Circuit:
        # A pass can leave an implicit relabelling, or expose explicit
        # SWAPs by opening a box. Extract both before any rebase turns a
        # static change of coordinates into a three-CX implementation.
        if self.route is not None and step.name == "RemoveImplicitQubitPermutation":
            previous = circuit
            circuit = self.extract(circuit)
            self.records.append(PassRecord("ExtractWireLayout",
                                {"new_to_old": list(self.route.new_to_old)},
                                circuit is not previous, circuit.n_gates))
            return circuit
        pass_ = _build_pass(step)
        try:
            params = pass_.to_dict()
        except Exception:  # pragma: no cover - defensive
            params = {"unserializable": step.name}
        unit = CompilationUnit(circuit)
        try:
            applied = bool(pass_.apply(
                unit, safety_mode=_pytket_passes.SafetyMode.Audit))
        except Exception as error:  # third-party pass or predicate failure
            raise CandidateRejected(
                "pass-exception",
                {"phase": phase, "pass": step.name,
                 "error": f"{type(error).__name__}: {error}"})
        result = unit.circuit
        self.records.append(PassRecord(step.name, params, applied, result.n_gates))
        if self.route is not None and step == DEBOX:
            result = self.extract(result)
        if result.n_gates > self.command_limit:
            raise CandidateRejected(
                "command-limit-exceeded",
                {"phase": phase, "pass": step.name,
                 "commands": result.n_gates, "limit": self.command_limit})
        if step.assert_identity_after and not is_identity_permutation(result):
            raise CandidateRejected(
                "swap-repair-left-implicit-permutation",
                {"phase": phase, "pass": step.name,
                 "implicit_permutation": encode_permutation(result)})
        return result


@dataclass(frozen=True, slots=True)
class FinalizerTrace:
    implicit_before_repair: List[List[Any]]
    implicit_after_repair: List[List[Any]]
    repair_changed: bool
    commands_before_debox: int
    commands_after_debox: int
    commands_before_repair: int
    commands_after_repair: int
    implicit_after_finalizer: List[List[Any]]

    def to_json(self) -> Dict[str, Any]:
        return {
            "implicit_permutation_before_repair": self.implicit_before_repair,
            "implicit_permutation_after_repair": self.implicit_after_repair,
            "repair_changed": self.repair_changed,
            "commands_before_box_decomposition": self.commands_before_debox,
            "commands_after_box_decomposition": self.commands_after_debox,
            "commands_before_repair": self.commands_before_repair,
            "commands_after_repair": self.commands_after_repair,
            "implicit_permutation_after_finalizer": self.implicit_after_finalizer,
        }


def run_common_target_finalizer(circuit: Circuit, runner: _Runner
                                ) -> Tuple[Circuit, FinalizerTrace]:
    before_repair = encode_permutation(circuit)
    repair_was_identity = is_identity_permutation(circuit)
    n_before_repair = circuit.n_gates
    circuit = runner.run(circuit, FINALIZER_STEPS[0], phase="finalizer")
    after_repair = encode_permutation(circuit)
    n_after_repair = circuit.n_gates
    n_before_debox = circuit.n_gates
    circuit = runner.run(circuit, FINALIZER_STEPS[1], phase="finalizer")
    n_after_debox = circuit.n_gates
    for step in FINALIZER_STEPS[2:]:
        circuit = runner.run(circuit, step, phase="finalizer")
    trace = FinalizerTrace(
        implicit_before_repair=before_repair,
        implicit_after_repair=after_repair,
        repair_changed=not repair_was_identity,
        commands_before_debox=n_before_debox,
        commands_after_debox=n_after_debox,
        commands_before_repair=n_before_repair,
        commands_after_repair=n_after_repair,
        implicit_after_finalizer=encode_permutation(circuit),
    )
    return circuit, trace


def validate_structure(source: Circuit, candidate: Circuit) -> None:
    if not is_identity_permutation(candidate):
        raise CandidateRejected(
            "residual-implicit-permutation",
            {"implicit_permutation": encode_permutation(candidate)})
    if list(candidate.qubits) != list(source.qubits):
        raise CandidateRejected(
            "interface-changed",
            {"source_qubits": [encode_unit(q) for q in source.qubits],
             "candidate_qubits": [encode_unit(q) for q in candidate.qubits]})
    if list(candidate.bits) != list(source.bits) or candidate.n_bits != source.n_bits:
        raise CandidateRejected(
            "interface-changed",
            {"candidate_bits": [encode_unit(b) for b in candidate.bits]})
    if candidate.n_qubits != source.n_qubits:
        raise CandidateRejected("width-changed", {"width": candidate.n_qubits})
    violations = _unitary_surface_violations(candidate)
    if violations:
        raise CandidateRejected("nonunitary-surface", {"violations": violations})
    for cmd in candidate.get_commands():
        if cmd.op.type not in TARGET_GATE_SET:
            raise CandidateRejected(
                "target-invalid", {"op": cmd.op.type.name, "target": TARGET_ID})


@dataclass(frozen=True, slots=True)
class Verdict:
    method: str
    atol: float
    max_error: float
    verification_class: str

    def to_json(self) -> Dict[str, Any]:
        return {"method": self.method, "atol": self.atol,
                "max_exact_unitary_error": self.max_error,
                "verification_class": self.verification_class}


def validate_semantics(source_unitary: np.ndarray, candidate: Circuit,
                       config: OptimizationConfig, *, route=None) -> Verdict:
    """Exact ambient operator equality in logical order, including phase."""
    try:
        candidate_unitary = (candidate.get_unitary() if route is None
                             else logical_matrix(candidate, route))
    except Exception as error:
        raise CandidateRejected(
            "unitary-extraction-failed",
            {"error": f"{type(error).__name__}: {error}"})
    if candidate_unitary.shape != source_unitary.shape:
        raise CandidateRejected(
            "unitary-shape-mismatch", {"shape": list(candidate_unitary.shape)})
    max_error = float(np.max(np.abs(candidate_unitary - source_unitary)))
    if not np.allclose(source_unitary, candidate_unitary,
                       rtol=0.0, atol=config.exact_atol):
        raise CandidateRejected(
            "exact-unitary-mismatch",
            {"max_exact_unitary_error": max_error, "atol": config.exact_atol})
    return Verdict("exact_matrix", config.exact_atol, max_error,
                   VERIFICATION_CLASS_EXACT)


def score_target_circuit(circuit: Circuit) -> Tuple[int, int, int, int]:
    """`cx_tk1_lex_v1`: lexicographic (2q gates, 2q depth, gates, depth)."""
    return (int(circuit.n_2qb_gates()), int(circuit.depth_2q()),
            int(circuit.n_gates), int(circuit.depth()))


# ===========================================================================
# Records and report
# ===========================================================================

@dataclass(frozen=True, slots=True)
class Metrics:
    score: Tuple[int, int, int, int]
    n_qubits: int
    gate_histogram: List[List[Any]]
    fingerprint: str
    phase: float

    def to_json(self) -> Dict[str, Any]:
        return {"score": list(self.score),
                "n_2qb_gates": self.score[0], "depth_2q": self.score[1],
                "n_gates": self.score[2], "depth": self.score[3],
                "n_qubits": self.n_qubits,
                "gate_histogram": self.gate_histogram,
                "fingerprint": self.fingerprint,
                "phase": self.phase}


def _metrics_of(circuit: Circuit) -> Metrics:
    return Metrics(score_target_circuit(circuit), circuit.n_qubits,
                   gate_histogram(circuit), circuit_fingerprint(circuit),
                   float(circuit.phase))


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    attempt_index: int
    profile_id: str
    early_debox: bool
    status: str                       # accepted | rejected | unavailable | skipped
    reason: str
    detail: Dict[str, Any] = field(default_factory=dict)
    passes: Tuple[PassRecord, ...] = ()
    finalizer: Optional[FinalizerTrace] = None
    verdict: Optional[Verdict] = None
    metrics: Optional[Metrics] = None
    circuit: Optional[Circuit] = field(default=None, compare=False)
    route: Optional[WirePerm] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "attempt_index": self.attempt_index,
            "profile_id": self.profile_id,
            "early_debox": self.early_debox,
            "status": self.status,
            "reason": self.reason,
            "detail": _json_value_tree(self.detail),
            "passes": [p.to_json() for p in self.passes],
            "finalizer": self.finalizer.to_json() if self.finalizer else None,
            "verification": self.verdict.to_json() if self.verdict else None,
            "metrics": self.metrics.to_json() if self.metrics else None,
            "physical_perm": None if self.route is None else list(self.route.new_to_old),
        }


def _json_value_tree(value):
    if isinstance(value, dict):
        return {str(k): _json_value_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value_tree(v) for v in value]
    return _json_value(value)


@dataclass(frozen=True, slots=True)
class BaselineRecord:
    status: str                       # accepted | rejected
    reason: str
    detail: Dict[str, Any] = field(default_factory=dict)
    passes: Tuple[PassRecord, ...] = ()
    finalizer: Optional[FinalizerTrace] = None
    verdict: Optional[Verdict] = None
    metrics: Optional[Metrics] = None
    circuit: Optional[Circuit] = field(default=None, compare=False)
    route: Optional[WirePerm] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "status": self.status, "reason": self.reason,
            "detail": _json_value_tree(self.detail),
            "passes": [p.to_json() for p in self.passes],
            "finalizer": self.finalizer.to_json() if self.finalizer else None,
            "verification": self.verdict.to_json() if self.verdict else None,
            "metrics": self.metrics.to_json() if self.metrics else None,
            "physical_perm": None if self.route is None else list(self.route.new_to_old),
        }


@dataclass(frozen=True, slots=True)
class Winner:
    kind: str                         # transformed | scoring_baseline | source_fallback
    attempt_index: Optional[int]
    profile_id: Optional[str]
    fingerprint: Optional[str]
    score: Optional[Tuple[int, int, int, int]]
    tie_break: str

    def to_json(self) -> Dict[str, Any]:
        return {"kind": self.kind, "attempt_index": self.attempt_index,
                "profile_id": self.profile_id, "fingerprint": self.fingerprint,
                "score": list(self.score) if self.score is not None else None,
                "tie_break": self.tie_break}


@dataclass(frozen=True, slots=True)
class OptimizationReport:
    optimizer_schema_version: str
    pytket_version: str
    config: OptimizationConfig
    source_baseline: Dict[str, Any]
    exact_oracle_admitted: bool
    scoring_baseline: Optional[BaselineRecord]
    attempts: Tuple[AttemptRecord, ...]
    winner: Winner
    status: str
    reason: str
    target_satisfied: bool
    pareto_frontier: Tuple[Dict[str, Any], ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {
            "optimizer_schema_version": self.optimizer_schema_version,
            "pytket_version": self.pytket_version,
            "config": self.config.to_json(),
            "source_baseline": _json_value_tree(self.source_baseline),
            "exact_oracle_admitted": self.exact_oracle_admitted,
            "scoring_baseline": (self.scoring_baseline.to_json()
                                 if self.scoring_baseline else None),
            "attempts": [a.to_json() for a in self.attempts],
            "winner": self.winner.to_json(),
            "status": self.status,
            "reason": self.reason,
            "target_satisfied": self.target_satisfied,
            "pareto_frontier": list(self.pareto_frontier),
        }

    def accepted_attempts(self) -> Tuple[AttemptRecord, ...]:
        return tuple(a for a in self.attempts if a.status == "accepted")


@dataclass(frozen=True, slots=True)
class OptimizedOutput:
    source: Any
    circuit: Circuit
    global_phase: float
    report: OptimizationReport
    route: Optional[WirePerm] = None

    @property
    def physical_perm(self) -> WirePerm:
        if self.route is not None:
            return self.route
        return WirePerm([*self.source.perm.new_to_old,
                         *getattr(self.source, "work_qubits", ())])

    @property
    def perm(self) -> WirePerm:
        return WirePerm(self.physical_perm.new_to_old[:self.source.perm.n])

    def _egress_motion(self):
        return compose(inverse(self.perm), self.source.perm)

    @property
    def output_frame(self):
        from compile.frames import apply_wire_perm
        frame = self.source.output_frame
        if frame is None or self.perm == self.source.perm:
            return frame
        return apply_wire_perm(frame, self._egress_motion().new_to_old)

    @property
    def output_ports(self):
        frame = self.output_frame
        return frame.ports if frame is not None else self.source.output_ports

    @property
    def selected_boundary(self):
        boundary = self.source.selected_boundary
        if boundary is None or self.perm == self.source.perm:
            return boundary
        return boundary.transport_egress(self._egress_motion().new_to_old)

    @property
    def target_satisfied(self) -> bool:
        return self.report.target_satisfied


# ===========================================================================
# Selection
# ===========================================================================

def _dominates(a, b) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def pareto_frontier(entries: Sequence[Tuple[str, Tuple[int, int, int, int]]]
                    ) -> Tuple[Dict[str, Any], ...]:
    frontier = []
    for label, score in entries:
        if not any(_dominates(other, score) for _, other in entries if other != score):
            frontier.append({"label": label, "score": list(score)})
    return tuple(frontier)


def select_winner(baseline: BaselineRecord,
                  attempts: Sequence[AttemptRecord]) -> Tuple[Winner, Any]:
    """Strict improvement over the scoring baseline, else the baseline.
    Ties among transformed candidates break on (score, attempt_index,
    profile_id); the scoring baseline wins every tie against it."""
    accepted = [a for a in attempts if a.status == "accepted"]
    baseline_score = baseline.metrics.score
    ranked = sorted(accepted, key=lambda a: (a.metrics.score, a.attempt_index,
                                            a.profile_id))
    minimum = min([baseline_score] + [a.metrics.score for a in accepted])
    if ranked and ranked[0].metrics.score < baseline_score:
        best = ranked[0]
        if best.metrics.score != minimum:
            raise OptimizerInvariantError("selected score is not the minimum")
        equal = [a for a in ranked if a.metrics.score == best.metrics.score]
        tie = (f"attempt_index {best.attempt_index} among "
               f"{[a.attempt_index for a in equal]}" if len(equal) > 1
               else "unique minimum")
        return Winner("transformed", best.attempt_index, best.profile_id,
                      best.metrics.fingerprint, best.metrics.score, tie), best
    if baseline_score != minimum:
        raise OptimizerInvariantError("scoring baseline is not the minimum")
    tie = ("scoring baseline wins the tie" if any(
        a.metrics.score == baseline_score for a in accepted)
        else "no transformed improvement")
    return Winner("scoring_baseline", None, None, baseline.metrics.fingerprint,
                  baseline_score, tie), baseline


# ===========================================================================
# The core operation
# ===========================================================================

def _source_baseline_record(compiled, circuit: Circuit) -> Dict[str, Any]:
    return {
        "fingerprint": circuit_fingerprint(circuit),
        "phase": float(circuit.phase),
        "compiled_global_phase": float(getattr(compiled, "global_phase", 0.0)),
        "n_qubits": circuit.n_qubits,
        "n_commands": circuit.n_gates,
        "depth": circuit.depth(),
        "qubits": [encode_unit(q) for q in circuit.qubits],
        "bits": [encode_unit(b) for b in circuit.bits],
        "implicit_permutation": encode_permutation(circuit),
        "gate_histogram": gate_histogram(circuit),
        "wire_perm_identity": compiled.perm == identity(compiled.perm.n),
        "wire_perm": list(compiled.perm.new_to_old),
        "fixed_outputs": getattr(compiled, "fixed_outputs", True),
        "work_qubits": list(getattr(compiled, "work_qubits", ())),
    }


def _skipped_records(profiles: Sequence[Profile], reason: str,
                     detail: Dict[str, Any]) -> Tuple[AttemptRecord, ...]:
    return tuple(AttemptRecord(p.attempt_index, p.profile_id, p.early_debox,
                               "skipped", reason, dict(detail))
                 for p in profiles)


def _fallback_or_raise(compiled, circuit, *, report: OptimizationReport,
                       config: OptimizationConfig) -> OptimizedOutput:
    if config.failure_policy == FAILURE_RAISE_IF_NO_VALIDATED_TARGET:
        raise NoValidatedTargetError(
            f"no validated target output: {report.reason}",
            source=compiled, report=report)
    return OptimizedOutput(compiled, circuit, float(circuit.phase), report)


def _finalize_validate_score(source: Circuit, source_unitary, working: Circuit,
                             runner: _Runner, config: OptimizationConfig):
    working, trace = run_common_target_finalizer(working, runner)
    validate_structure(source, working)
    if runner.route is not None and any(
            runner.route.new_to_old[q] != q for q in runner.work):
        raise CandidateRejected("moved-clean-workspace")
    verdict = validate_semantics(source_unitary, working, config, route=runner.route)
    return working, trace, verdict, _metrics_of(working)


def optimize_compiled(compiled, *, config: OptimizationConfig) -> OptimizedOutput:
    """Optimize one compilation, preserving its external routing contract.

    Every candidate is checked in logical wire order. A fixed interface
    requires an identity route. The compiler evidence remains on source.
    """
    if not isinstance(config, OptimizationConfig):
        raise OptimizationConfigError("config must be an OptimizationConfig")
    config.validate()
    fixed = getattr(compiled, "fixed_outputs", True)
    circuit = _validate_baseline(compiled, fixed=fixed)
    work = tuple(getattr(compiled, "work_qubits", ()))
    source_route = None if fixed else WirePerm([*compiled.perm.new_to_old, *work])
    snapshot = snapshot_source(compiled, circuit)
    profiles = build_portfolio(config)
    pytket_version = str(_pytket.__version__)
    source_record = _source_baseline_record(compiled, circuit)
    command_limit = config.command_limit_for(circuit.n_gates)
    admitted = exact_oracle_admitted(circuit.n_qubits, config)

    def make_report(**kw) -> OptimizationReport:
        return OptimizationReport(
            optimizer_schema_version=OPTIMIZER_SCHEMA_VERSION,
            pytket_version=pytket_version, config=config,
            source_baseline=source_record, exact_oracle_admitted=admitted, **kw)

    try:
        if not admitted:
            detail = {"n_qubits": circuit.n_qubits,
                      "exact_matrix_bytes": exact_matrix_bytes(circuit.n_qubits),
                      "allocation_multiplier":
                          config.exact_matrix_allocation_multiplier,
                      "budget_bytes": config.exact_matrix_budget_bytes,
                      "hard_qubit_cap": config.exact_matrix_hard_qubit_cap}
            report = make_report(
                scoring_baseline=None,
                attempts=_skipped_records(profiles, "verification-unavailable",
                                          detail),
                winner=Winner("source_fallback", None, None,
                              source_record["fingerprint"], None,
                              "no validated target"),
                status="verification-unavailable", reason="exact-oracle-budget",
                target_satisfied=False)
            return _fallback_or_raise(compiled, circuit, report=report,
                                      config=config)

        try:
            source_unitary = (circuit.get_unitary() if fixed
                              else logical_matrix(circuit, source_route))
        except Exception as error:
            raise OptimizationInputError(
                f"source unitary extraction failed: "
                f"{type(error).__name__}: {error}") from error

        runner = _Runner(command_limit, source_route, work)
        try:
            base_circuit, trace, verdict, metrics = _finalize_validate_score(
                circuit, source_unitary, circuit.copy(), runner, config)
            baseline = BaselineRecord("accepted", "target-finalized", {},
                                      tuple(runner.records), trace, verdict,
                                      metrics, base_circuit, runner.route)
        except CandidateRejected as rejected:
            baseline = BaselineRecord("rejected", rejected.reason,
                                      rejected.detail, tuple(runner.records))
            report = make_report(
                scoring_baseline=baseline,
                attempts=_skipped_records(
                    profiles, "blocked-by-scoring-baseline",
                    {"baseline_reason": rejected.reason}),
                winner=Winner("source_fallback", None, None,
                              source_record["fingerprint"], None,
                              "no validated target"),
                status="no-valid-target-output",
                reason=f"scoring-baseline:{rejected.reason}",
                target_satisfied=False)
            return _fallback_or_raise(compiled, circuit, report=report,
                                      config=config)

        attempts: List[AttemptRecord] = []
        for profile in profiles:
            runner = _Runner(command_limit, source_route, work)
            candidate = circuit.copy()
            try:
                for step in profile.steps:
                    candidate = runner.run(candidate, step, phase="core")
                candidate, trace, verdict, metrics = _finalize_validate_score(
                    circuit, source_unitary, candidate, runner, config)
                attempts.append(AttemptRecord(
                    profile.attempt_index, profile.profile_id,
                    profile.early_debox, "accepted", "validated",
                    {}, tuple(runner.records), trace, verdict, metrics,
                    candidate, runner.route))
            except CandidateRejected as rejected:
                status = ("unavailable" if rejected.reason == "pass-unavailable"
                          else "rejected")
                attempts.append(AttemptRecord(
                    profile.attempt_index, profile.profile_id,
                    profile.early_debox, status, rejected.reason,
                    rejected.detail, tuple(runner.records)))

        if [a.attempt_index for a in attempts] != list(range(len(profiles))):
            raise OptimizerInvariantError("attempt records are out of order")

        winner, chosen = select_winner(baseline, attempts)
        entries = [("scoring_baseline", baseline.metrics.score)] + [
            (a.profile_id, a.metrics.score) for a in attempts
            if a.status == "accepted"]
        report = make_report(
            scoring_baseline=baseline, attempts=tuple(attempts), winner=winner,
            status=("improved" if winner.kind == "transformed"
                    else "scoring-baseline-selected"),
            reason=("strict improvement over the scoring baseline"
                    if winner.kind == "transformed" else winner.tie_break),
            target_satisfied=True,
            pareto_frontier=pareto_frontier(entries))
        return OptimizedOutput(compiled, chosen.circuit,
                               float(chosen.circuit.phase), report, chosen.route)
    finally:
        assert_source_unchanged(compiled, circuit, snapshot)


def compile_optimized(term, *, config: Optional[OptimizationConfig] = None,
                      **compile_kwargs) -> OptimizedOutput:
    """Convenience: exactly one public compilation in the requested layout,
    then `optimize_compiled`.  Never used inside the compiler."""
    from compile.to_pytket import compile as _compile
    if type(compile_kwargs.get("materialize", False)) is not bool:
        raise OptimizationInputError("materialize must be a boolean")
    compiled = _compile(term, **compile_kwargs)
    return optimize_compiled(compiled, config=config or full_cx_config())


__all__ = [
    "OPTIMIZER_SCHEMA_VERSION", "PORTFOLIO_ID", "TARGET_ID", "COST_MODEL_ID",
    "VERIFICATION_STRICT_EXACT", "FAILURE_FALLBACK_SOURCE",
    "FAILURE_RAISE_IF_NO_VALIDATED_TARGET", "HARD_EXCLUDED_PASSES",
    "NONREPRODUCIBLE_PASSES", "TARGET_GATE_SET", "OptimizationError",
    "OptimizationConfigError",
    "OptimizationInputError", "OptimizerInvariantError",
    "FingerprintSchemaError", "NoValidatedTargetError", "OptimizationConfig",
    "full_cx_config", "default_command_limit", "Profile", "PassStep",
    "build_portfolio", "resolve_pass_constructor", "exact_oracle_admitted",
    "exact_matrix_bytes", "circuit_fingerprint",
    "strip_nondeterministic_uuid_ids", "encode_unit", "encode_permutation",
    "gate_histogram", "score_target_circuit", "validate_structure",
    "validate_semantics", "validate_materialized_unitary_baseline",
    "select_winner", "pareto_frontier", "OptimizationReport",
    "OptimizedOutput", "AttemptRecord", "BaselineRecord", "Winner",
    "optimize_compiled", "compile_optimized",
]
