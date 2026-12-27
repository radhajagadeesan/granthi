# src/compile/to_pytket.py
"""Compiler: Source Term ==> pytket Circuit, using permutations as metadata."""

from __future__ import annotations

from collections import deque

import math as _math
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import List, Optional, Tuple

from pytket.circuit import Circuit, OpType

from compile.linear_wiring import _SwapRun
from compile.local_templates import local_template
from lang.terms import (
    Contextual,
    Term, Id, Seq, TenTerm,
    TwistTen, AssocTenL, AssocTenR,
    TwistPlus, AssocPlusL, AssocPlusR,
    DistL, DistR, UndistL, UndistR,
    WireIdentity, TagPerm, Capture, HandleFamily, CasePar, left_tensor,
    Inverse, RepresentationScope,
    Feedback,
    # Phase 0 gates
    H, S, CX,
    # Phase 4C fixed gates
    X, Y, Z, T, Tdg, Sdg, CZ, CCX, CSWAP,
    # Phase 4C parameterized gates
    Rz, Rx, Ry, Phase, CRz,
    # Controlled single-qubit gates
    CH, CS, CSdg,
    # Compact-closed structure
    Cup, Cap,
    # Higher-order constructs
    FunVar, Lam, PositionalLam, Apply,
    # Tensor intro/elim and variables (full source language)
    Pair, LetPair, Var,
    # Case/copairing and bifunctor
    Case,
    CaseExpr,
    PlusMap,
    NPlusMap,
    PhasedPlusMap,
    PhasedControl,
    # Exponentials of structural involutions
    ExpSwap, ExpInvolution,
    # Controlled combinator
    Ctrl,
    # Qubit encoding isomorphism
    EncodeQubit, DecodeQubit,
    GlobalPhase,
    DatatypeControl, ValidTagControl,
    Sum,
)
from compile.coordinates import locate, remaining
from lang.types import (width, tag_width, Arrow, Unit, Plus, Ten,
                        pretty as _pretty_ty)
from dataclasses import dataclass as _dc_alias, replace as _dc_replace
from lang.analysis import analysis_scope, facts, fold_nodes, node_fact
from lang.terms import Deferred, Freeze, Export
from compile.code_layout import (
    code_count, concat_codes, identity_projection, permute_codes, same_ordered_codes, valid_codes,
)
from compile.frames import (Frame, Sector, Port, FOpaque, canonical_frame,
                            relational_product,
                            ProvenanceScope, ProvenanceError, TypedBinding,
                            BranchInputs, SelectionContext, EMPTY_SELECTION,
                            BoundaryChart, ChartRoute, ChartFactor,
                            chart_of_frame, par_then_repart, scatter_repart,
                            localize_scatter,
                            SelectedBoundary, TenPackSchedule,
                            FRAME_DEFAULT, DERIVED, RoutingOnly,
                            BranchParameter,
                            BlockDescriptor, aggregate_block_chart,
                            check_binding_consistency,
                            classify_factorization, scatter_code,
                            completed_embedding,
                            FACTORIZED, BLOCK_ONLY, FactorizationCertificate,
                            BindingTransport, issue_binding_transport,
                            check_block_resource_identity, localize_bindings,
                            CutTransport, CutCompletion, seq_cut, JoinRoute,
                            gather_code,
                            replace_code, _lift_chart, semantic_action,
                            SourcePortRef, FactorSource, RowProjection,
                            BetaSubstitution,
                            BranchRoleContext, BranchMainProjection,
                            project_branch_root,
                            restrict_to_cut, InterfaceEmbedding,
                            interface_from_frame, CutFace, factored_cut_face,
                            antecedent_main_alphabet, branch_cut_symbols,
                            tenpack, tensor_splice,
                            _matched_port, faces_to_indices,
                            check_spine_residual,
                            complete_branch, plan_use_block,
                            UseBlockLayout, use_block_layout,
                            CompletedBranch, OpenUseBlockPlan,
                            frames_agree, semantic_dim, leakage,
                            apply_wire_perm, with_spectators,
                            distl_frames, encode_qubit_frames,
                            distributor_frames,
                            UnsupportedFrame, embeddings_agree)
from compile.align import (emit_align, align_as_wire_permutation,
                           align_is_identity, align_permutation,
                           build_align, transported_frame, AlignError,
                           make_cut_transport, emit_align_transport)

# Type alias for compilation environment
# Maps variable names to (start, width) wire ranges in the logical layout
Env = dict[str, tuple[int, int]]
from typing import NamedTuple
from typing_.check import type_of, assert_well_typed, TypeCheckError
from core.perm import (
    WirePerm, identity, compose, inverse,
    twist_tensor_perm, assoc_tensor_L_perm, assoc_tensor_R_perm,
    twist_plus_perm, assoc_plus_L_perm, assoc_plus_R_perm,
    dist_L_perm, dist_R_perm, undist_L_perm, undist_R_perm,
    TaggedPerm, tagged_from_perm, tagged_compose,
    is_involution, decompose_involution,
)
from backends.materialize import swaps_for_perm, apply_swaps
from backends.wiring import common_route, finish_wiring, logical_matrix, routed_commands


@dataclass
class Artifact:
    """The effective artifact of ONE occurrence of a subterm.

    Carries what a splice actually needs: the frames selected for this
    occurrence, its physical offset, and the pending permutation at entry and
    exit. Recording frames alone is not enough -- two occurrences of the same
    AST object sit at different offsets, and a consumer must align against
    the producer's effective output, not against a type.
    """
    term: object
    occurrence: int
    offset: int
    input_frame: object
    output_frame: object
    perm_at_entry: tuple = ()
    perm_at_exit: tuple = ()
    plan: object = None          # PlusMapAlignPlan, when this occurrence has one
    cut_id: object = None        # this OCCURRENCE's cut lineage, minted per visit
    # THE occurrence's placement: the live OpenUseBlockPlan its emission
    # consumed, by identity. Never a second, parallel record.
    placement: object = None
    # The derivation-selected boundary of THIS occurrence, resolved before the
    # artifact is built. Never a deferred description to be interpreted later.
    selected_boundary: object = None
    # The ambient wires this occurrence's INPUT boundary arrives on and its
    # OUTPUT boundary leaves on, in local order. Recorded independently: the
    # two are NOT the same tuple, and a structural relabeller (TwistTen,
    # DistR, Seq, Lam) reorders one relative to the other.
    ingress_wires: tuple = ()
    egress_wires: tuple = ()
    # What this occurrence ACTUALLY did to the parent circuit, captured
    # around its own emission. An identity relay must be certified from
    # these, never from the child's constructor or from equal widths.
    n_cmds: int = 0
    phase_delta: float = 0.0
    # A RoutingOnly certificate, when the emitter issued one. Never derived
    # by a consumer from this artifact's other fields.
    routing: object = None
    # The typed result record a Capture issues (ContinuationResult): the
    # question's PHYSICAL face, present in this occurrence's egress chart,
    # and the retained continuation as a HANDLE in the value environment
    # (typed identity and captured context, no placement). A tensor
    # elimination projects its two components from this record by identity.
    continuation_result: object = None
    # The faces this occurrence issued for the placed components of its
    # result tree, by factor id; transported with the egress chart.
    result_faces: object = None
    # The recorded BetaSubstitution, when this occurrence is a beta-reduced
    # Apply: the proof that the argument's recorded egress is what the
    # binder received. Issued at the derivation site, never reconstructed.
    substitution: object = None
    # WHERE this occurrence's effective interface lives, recorded
    # independently per polarity. Distinct from ingress_wires/egress_wires,
    # which say where the RESULT SLOT arrives and leaves: an open sum's
    # effective output Frame spans the register while its result occupies
    # three coordinates, and only this record can say which.
    ingress_interface: object = None
    egress_interface: object = None
    # WHICH factor presents this occurrence's cut, per polarity, and how its
    # states project onto the cut's semantic labels. Route-less premises
    # carry an exhaustive atomic face; routed ones name a factor by id.
    # These are the SEQ whole-premise faces.
    ingress_face: object = None
    egress_face: object = None
    # The LetPair-facing result-port authority, a DISTINCT record from the
    # Seq whole-premise face above: a tensor elimination consumes only the
    # producer's tensor RESULT (the terminal residual of a spine, the whole
    # exhaustive output of a routed premise), while Seq composes the whole
    # boundary. Issued by the constructor that creates the result
    # (beta-splice ingress, Apply/spine terminal residual); absent when the
    # producer's exhaustive interface already presents the entire result.
    letpair_ingress_face: object = None
    letpair_egress_face: object = None
    # (ingress, egress) FactorizationCertificates, when this occurrence's
    # complete cut is a Block. Each says POSITIVELY whether the Frame beside
    # it is able to present that cut as main (x) unconditional context, or
    # whether the SelectedBoundary is the sole complete-cut authority. The
    # two polarities are classified independently.
    factorization: tuple = ()
    # Immutable proof that this occurrence used the direct Emit-CS rule.
    cs_execution: object = None

    @property
    def n_qubits(self) -> int:
        return max(self.input_frame.n_qubits, self.output_frame.n_qubits)


@dataclass(frozen=True, slots=True)
class Compiled:
    """A compiled artifact.

    `perm` is an OPTIMISATION, not the semantic boundary representation --
    the frames below are authoritative. Frames and ports are recorded by the
    emitter that produced the artifact (the typed term is the derivation);
    downstream compilation only transports or aligns them, and must never
    reconstruct them from `type_of`.

    `global_phase` is tracked explicitly because the backend circuit
    representation may discard it, and the framed semantics is compared
    exactly -- (iX)(iX) = -I must be distinguishable from +I.

    Frames default to None while emitters are being made frame-aware; a None
    frame means "this emitter has not yet recorded its selection", never
    "use the canonical frame of the type".
    """
    circuit: Circuit
    perm: WirePerm
    log: Optional[List[str]] = None
    input_frame: Optional["Frame"] = None
    output_frame: Optional["Frame"] = None
    input_ports: tuple = ()
    output_ports: tuple = ()
    global_phase: float = 0.0
    selected_boundary: object = None
    # The ROOT occurrence's own cut identity, carried explicitly so a nested
    # compilation has a real identity rather than a label.
    root_cut_id: object = None
    # The root occurrence's (ingress, egress) FactorizationCertificates, when
    # it has a Block cut. Empty otherwise -- never a silent "no verdict".
    factorization: tuple = ()
    # Clean work is external to the typed frame. These physical qubits
    # enter and leave in |0> and never occur in a port or a cut receipt.
    work_qubits: tuple[int, ...] = ()
    # Even an identity permutation may have been requested symbolically.
    # Selection must know whether a *new* assignment is allowed.
    fixed_outputs: bool = False

    def logical_unitary(self):
        """Exact matrix in logical order. Includes any physical work suffix."""
        return logical_matrix(self.circuit, self.physical_perm)

    def logical_output_frame(self):
        """Compare placements only after restoring logical coordinates."""
        if self.output_frame is None or self.perm == identity(self.perm.n):
            return self.output_frame
        return apply_wire_perm(self.output_frame, self.perm.new_to_old)

    @property
    def physical_perm(self) -> WirePerm:
        """Pending routing on the executable, including fixed workspace."""
        return WirePerm([*self.perm.new_to_old, *self.work_qubits])


# --- Auto-flatten helpers for nested PlusMap → NPlusMap conversion ---

def _try_flatten_plusmap(t):
    """Try to flatten a nested PlusMap into an NPlusMap.

    Returns an NPlusMap if the PlusMap tree can be recursively decomposed
    into per-leaf branches, or None if any branch is opaque.
    """
    from lang.types import Plus, flatten_plus
    if not isinstance(t, PlusMap):
        return None
    left_leaves = flatten_plus(t.ty_left) if isinstance(t.ty_left, Plus) else [t.ty_left]
    right_leaves = flatten_plus(t.ty_right) if isinstance(t.ty_right, Plus) else [t.ty_right]
    # Base case: genuinely binary, no flattening needed
    if len(left_leaves) == 1 and len(right_leaves) == 1:
        return None
    # Recursive case: decompose branches
    left_branches = _extract_branches(t.left, t.ty_left)
    right_branches = _extract_branches(t.right, t.ty_right)
    if left_branches is None or right_branches is None:
        return None  # Can't decompose — caller raises error
    all_types = tuple(left_leaves + right_leaves)
    all_branches = tuple(left_branches + right_branches)
    return NPlusMap(all_types, all_branches)


def _extract_branches(term, ty):
    """Extract per-leaf branches from a term operating on a Plus type.

    Returns a list of per-leaf branch terms, or None if decomposition fails.
    """
    from lang.types import Plus, flatten_plus
    leaves = flatten_plus(ty) if isinstance(ty, Plus) else [ty]
    if len(leaves) == 1:
        return [term]  # Leaf: term is already the branch
    if isinstance(term, (PlusMap, Case)):
        # PlusMap and Case have identical structure: ty_left, ty_right, left, right
        left_br = _extract_branches(term.left, term.ty_left)
        right_br = _extract_branches(term.right, term.ty_right)
        if left_br is not None and right_br is not None:
            return left_br + right_br
    if isinstance(term, Seq):
        # Seq(Id, g) → extract from g (Id is identity, doesn't change branches)
        if isinstance(term.f, Id):
            return _extract_branches(term.g, ty)
        # Seq(f, Id) → extract from f
        if isinstance(term.g, Id):
            return _extract_branches(term.f, ty)
    if isinstance(term, Id):
        # Id on a Plus type: each leaf gets Id on its own type
        return [Id(leaf) for leaf in leaves]
    return None  # Cannot decompose opaque branch


# Distributivity is now supported with tagged layout model - no longer need to block it


def _contains_dist(t: Term) -> bool:
    """Check if term contains DistL, DistR, UndistL, or UndistR anywhere."""
    if isinstance(t, (DistL, DistR, UndistL, UndistR)):
        return True
    if isinstance(t, Seq):
        return _contains_dist(t.f) or _contains_dist(t.g)
    if isinstance(t, TenTerm):
        return _contains_dist(t.f) or _contains_dist(t.g)
    if isinstance(t, Feedback):
        return _contains_dist(t.body)
    return False


def _shared_width(t: Term) -> int:
    """Compute the physical wire width, accounting for distributivity sharing.

    For terms containing DistL or DistR, the syntactic domain and codomain types
    have different naive widths, but the physical layout is the same under the
    sharing model.

    This function computes the actual physical width by traversing the term
    and using the domain width (which is canonical for distributivity).
    """
    dom, _ = type_of(t)
    return width(dom)


@node_fact
def _contains_feedback(t: Term) -> bool:
    """Check if term contains Feedback anywhere."""
    if isinstance(t, Feedback):
        return True
    if isinstance(t, Seq):
        return _contains_feedback(t.f) or _contains_feedback(t.g)
    if isinstance(t, TenTerm):
        return _contains_feedback(t.f) or _contains_feedback(t.g)
    if isinstance(t, Ctrl):
        return _contains_feedback(t.body)
    if isinstance(t, Inverse):
        return _contains_feedback(t.body)
    if isinstance(t, RepresentationScope):
        return _contains_feedback(t.forward) or _contains_feedback(t.body)
    if isinstance(t, CasePar):
        return _contains_feedback(t.case)
    return False


@node_fact
def _contains_encode_decode(t: Term) -> bool:
    """Check if term contains EncodeQubit or DecodeQubit anywhere."""
    if isinstance(t, (EncodeQubit, DecodeQubit)):
        return True
    if isinstance(t, Seq):
        return _contains_encode_decode(t.f) or _contains_encode_decode(t.g)
    if isinstance(t, TenTerm):
        return _contains_encode_decode(t.f) or _contains_encode_decode(t.g)
    if isinstance(t, Feedback):
        return _contains_encode_decode(t.body)
    return False



def _reconstruct_value(phys_wires: list[int], ty, deferred_fns: dict) -> Term | None:
    """Reconstruct a term value from physical wire positions and deferred Lam info.

    For Arrow-typed wire ranges that match a deferred Lam, returns that Lam.
    For Ten types, recursively decomposes into Pair of sub-values.
    For unknown/data types, returns Id(ty) as a placeholder.
    Returns None only if the reconstruction fails completely.
    """
    from lang.types import Arrow, Ten, Unit as UnitTy, width as w
    total_w = w(ty)
    if total_w == 0:
        return Id(UnitTy())
    if isinstance(ty, Arrow):
        key = tuple(phys_wires[:total_w])
        if key in deferred_fns:
            return deferred_fns[key]
        return Id(ty)  # No deferred value — identity placeholder
    if isinstance(ty, Ten):
        wL = w(ty.left)
        wR = w(ty.right)
        left_val = _reconstruct_value(phys_wires[:wL], ty.left, deferred_fns)
        right_val = _reconstruct_value(phys_wires[wL:wL + wR], ty.right, deferred_fns)
        if left_val is not None and right_val is not None:
            return Pair(left_val, right_val)
        return None
    # Atomic data type (Q, Plus, Unit, etc.) — identity
    return Id(ty)


def _inject_input_value(branch: Term, input_value: Term) -> Term:
    """Replace the first LetPair(x, y, Id(...), body) with LetPair(x, y, input_value, body).

    This injects a known input value into a branch's LetPair chain so that
    _normalize can propagate values and β-reduce inner Apply(Var, ...) terms.
    """
    if isinstance(branch, LetPair) and isinstance(branch.pair, Id):
        return LetPair(branch.x, branch.y, branch.ty_x, branch.ty_y,
                       input_value, branch.body)
    return branch


def _has_spectator_coordinates(t: Term) -> bool:
    """True if t's physical frame legitimately exceeds width(cod).

    Spectator coordinates are physical wires the logical codomain does not
    name: Lam/Apply function-layout wires, Cup/Cap compact-closed wires,
    free-variable context wires, and the legacy encode/decode ancilla. For
    every other term the frame width IS the logical width, which is what
    Invariant W's corollary asserts.
    """
    from typing_.check import _free_var_width
    if _free_var_width(t) > 0:
        return True
    if _contains_encode_decode(t):
        return True

    stack = [t]
    while stack:
        u = stack.pop()
        if isinstance(u, (Lam, Apply, Cup, Cap, FunVar)):
            return True
        stack.extend(_subterms(u))
    return False


class BranchPlacement(NamedTuple):
    """Where ONE branch physically sits inside its parent, in LOCAL wire
    coordinates (wire 0 is the parent's own first wire).

    This is the single authority for the placement. Both the frame lifting
    and the wire map used for emitted commands read `payload_base` from here,
    so the `max(k,1)` formula exists in exactly one place; when the two were
    computed separately they could drift apart without any test noticing.
    """
    index: int
    tag_value: int
    tag_wires: tuple
    payload_base: int
    width: int                  # the ARTIFACT's frame width, not width(type)
    logical_in: object
    logical_out: object
    K_minus: tuple
    K_plus: tuple
    local_to_block: tuple = ()  # branch-local wire -> parent-local block wire
    ports_in: tuple = ()        # lifted Port objects, parent-local wires
    ports_out: tuple = ()

    def wire(self, local_branch_wire: int) -> int:
        """Branch-local wire -> parent-local wire, at the controlled-block
        stage. THE authority: the K lift, the lifted ports and the emitted
        commands all read this one tuple.

        It is not `payload_base + i` in general. On the Strategy A path a
        sum-typed branch's inner tag sits in the parent's TAG register, so its
        wire 0 lands at k-1, not at k -- for Q's right branch the mapping is
        (1, 2), where `payload_base + i` would say (2, 3)."""
        return self.local_to_block[local_branch_wire]


class PlusMapAlignPlan(NamedTuple):
    """The occurrence-selected plan for one closed binary PlusMap.

    Retains the TYPED sectors and the lifted branch ports. F_pre and F_mid are
    deliberately code-only Align operands -- they name coordinates, not
    ownership -- so the typed metadata lives here rather than being invented
    onto them. In particular a parent residual port is never copied onto them:
    V makes exactly such a coordinate live, and claiming it is still residual
    would be false.
    """
    n_qubits: int
    tag_wires: tuple
    payload_base: int
    placements: tuple
    F_pre: object
    F_mid: object
    parent_in: object
    parent_out: object

    @property
    def K_minus(self):
        return tuple(pl.K_minus for pl in self.placements)

    @property
    def K_plus(self):
        return tuple(pl.K_plus for pl in self.placements)


def _lift_port(pt, local_to_block):
    """A branch Port, carried into parent-local coordinates.

    Name, logical type, role, wires AND by_sector all survive. Every wire goes
    through the placement tuple -- NOT `+ payload_base`, which is wrong
    wherever the branch's inner tag sits in the parent's tag register. The
    by_sector TAG VALUES are left alone: they index the branch's own inner
    sectors, while the outer sector is supplied by the enclosing
    BranchPlacement.tag_value, and rewriting them would conflate two sum
    levels.
    """
    def mv(ws):
        return tuple(local_to_block[w] for w in ws)
    return Port(name=pt.name, logical=pt.logical, role=pt.role,
                wires=mv(pt.wires),
                by_sector=tuple((tv, mv(ws)) for tv, ws in pt.by_sector),
                owner_id=pt.owner_id, cut_id=pt.cut_id,
                origin_cut=pt.origin_cut)


def _lift_via_placement(codes, tag_value, n_qubits, local_to_block,
                        P_inv=None, pw_parent=None, selector_bits=1):
    """Branch code -> parent code, THROUGH the placement tuple.

    The branch's w-bit code is scattered onto the block wires named by
    `local_to_block` (big-endian: branch bit j is the j-th most significant),
    the left/right selector goes to wire 0, and on the Strategy A path the
    resulting block tag is carried back through P^-1 into the parent's own
    coordinates.

    `selector_bits` is how many leading wires the selector owns: 1 for the
    binary paths, where it is the single left/right bit, and k for the
    NPlusMap fast path, where branch i owns the whole k-bit tag word i.

    All three paths share this; only `local_to_block`, `selector_bits` and the
    presence of P differ.
    """
    w = len(local_to_block)
    out = []
    for c in codes:
        block = tag_value << (n_qubits - selector_bits)
        for j in range(w):
            if (c >> (w - 1 - j)) & 1:
                block |= 1 << (n_qubits - 1 - local_to_block[j])
        if P_inv is not None:
            tag = block >> pw_parent
            if tag >= len(P_inv):
                return None
            block = (P_inv[tag] << pw_parent) | (block & ((1 << pw_parent) - 1))
        out.append(block)
    return tuple(out)


def _strategy_a_local_to_block(sub_ty, artifact_n, k):
    """`_sub_wire_to_full` at offset 0 -- the Strategy A placement tuple."""
    from lang.types import tag_width as _tw
    sub_tw = _tw(sub_ty) if isinstance(sub_ty, Plus) else 0
    if sub_tw > k - 1:
        return None
    tup = tuple(_sub_wire_to_full(i, sub_tw, 0, k) for i in range(artifact_n))
    return tup if all(0 <= wr < 64 for wr in tup) else None


class StrategyBDensePlan(NamedTuple):
    """Strategy B's occurrence plan.

    Deliberately NOT a BranchPlacement: Strategy B does not factor through
    wires at all, it synthesizes one full-register unitary. What it owes is an
    ordered CODE MAP per sector, from the branch artifact's own frame codes
    onto the parent's sector codes:

        artifact fin  code[j]  ->  K_i^-[j]
        artifact fout code[j]  ->  K_i^+[j]

    Taking K_i^- = J_i^- and K_i^+ = J_i^+ makes (1) and (3) identity by
    construction, so no intermediate egress frame is ever formed. That matters:
    the old ingress-geometry arithmetic produced (2,4,6,8) for SB_R, a code
    outside the 3-qubit register, so an intermediate egress is not merely
    inconvenient -- it is not representable.
    """
    n_qubits: int
    K_minus: tuple          # per sector, ordered parent codes
    K_plus: tuple
    in_maps: tuple          # per sector: ((artifact_code, parent_code), ...)
    out_maps: tuple
    free_in: tuple          # deterministic complement, ascending
    free_out: tuple
    logicals_in: tuple
    logicals_out: tuple


# --- primitive gates on framed sum boundaries ------------------------------
#
# A raw qubit gate on a TAG wire of a SPARSE sum frame can carry valid codes
# out of the code space, producing an artifact whose recorded frames the
# circuit leaks out of. Diagonal gates move no code and are always safe;
# payload gates never touch the tag; a dense frame has no unused codes to
# leak into. Everything else must be proved code-space preserving.

_GATE_SHAPE = {}          # term class name -> (pytket OpType name, arity)


def _gate_shape(t):
    """(OpType, local wires) for a primitive gate term, or None."""
    from pytket.circuit import OpType
    name = type(t).__name__
    table = {
        "H": (OpType.H, ("i",)), "X": (OpType.X, ("i",)),
        "Y": (OpType.Y, ("i",)), "Z": (OpType.Z, ("i",)),
        "S": (OpType.S, ("i",)), "Sdg": (OpType.Sdg, ("i",)),
        "T": (OpType.T, ("i",)), "Tdg": (OpType.Tdg, ("i",)),
        "CX": (OpType.CX, ("i", "j")), "CZ": (OpType.CZ, ("i", "j")),
        "CCX": (OpType.CCX, ("i", "j", "k")),
        "CSWAP": (OpType.CSWAP, ("c", "i", "j")),
    }
    if name not in table:
        return None
    op, fields = table[name]
    try:
        wires = tuple(int(getattr(t, f)) for f in fields)
    except AttributeError:
        return None
    return op, wires


def _gate_preserves_code_space(op, wires, n_qubits, codes):
    """True iff the gate maps every valid code into the span of valid codes.

    Exact, not conservative: the gate's own unitary is built on |wires| qubits
    and only the transitions it ACTUALLY makes are checked, so a permutation
    gate is not rejected merely because some unrelated bit pattern is unused.
    """
    from pytket.circuit import Circuit
    m = len(wires)
    sub = Circuit(m)
    sub.add_gate(op, list(range(m)))
    U = sub.get_unitary()
    valid = set(codes)
    for c in codes:
        idx = 0
        for slot, w in enumerate(wires):
            if (c >> (n_qubits - 1 - w)) & 1:
                idx |= 1 << (m - 1 - slot)
        col = U[:, idx]
        for row in range(1 << m):
            if abs(col[row]) <= 1e-12:
                continue
            c2 = c
            for slot, w in enumerate(wires):
                mask = 1 << (n_qubits - 1 - w)
                c2 = (c2 | mask) if (row >> (m - 1 - slot)) & 1 else (c2 & ~mask)
            if c2 not in valid:
                return False
    return True


def _check_primitive_frame(t, frame):
    """Raise before emission if a primitive would leave the code space."""
    if frame is None or not frame.codes:
        return
    n = frame.n_qubits
    if code_count(frame.codes) == (1 << n):
        return                                  # dense: nothing to leak into
    shape = _gate_shape(t)
    if shape is None:
        return
    op, wires = shape
    if any(not (0 <= w < n) for w in wires):
        return
    if _gate_preserves_code_space(op, wires, n, tuple(frame.codes)):
        return
    from compile.frames import pretty as _pretty
    raise UnsupportedFrame(
        f"{type(t).__name__} on wire(s) {list(wires)} does not preserve the "
        f"code space of {_pretty(frame.logical)}: the frame has "
        f"{code_count(frame.codes)} valid codes {tuple(frame.codes)} in a "
        f"{n}-qubit register, and this gate carries some of them onto unused "
        f"states. Emitting the raw gate would record boundary frames the "
        f"circuit leaks out of. Failing closed before emission.")


def _as_uniformly_controlled_u2(U):
    """Recognize a uniformly controlled U2 in the COMPLETED matrix itself.

    Not inferred from pw == 1 or from any type-level property: the test is on
    the matrix. Every cross-block 2x2 must be exactly zero and every diagonal
    2x2 must be unitary. Returns the 2^(n-1) diagonal blocks in control-state
    order, or None.
    """
    import numpy as np
    dim = U.shape[0]
    if dim < 4 or dim % 2:
        return None
    nb = dim // 2
    blocks = []
    for a in range(nb):
        for b in range(nb):
            blk = U[2 * a:2 * a + 2, 2 * b:2 * b + 2]
            if a == b:
                if not np.allclose(blk.conj().T @ blk, np.eye(2),
                                   atol=1e-10, rtol=0.0):
                    return None
            elif not np.allclose(blk, 0, atol=1e-10, rtol=0.0):
                return None
        blocks.append(U[2 * a:2 * a + 2, 2 * a:2 * a + 2])
    return blocks


# G2 only: lets a test capture the placement of an occurrence whose emission
# still raises. Successful occurrences carry it on their Artifact instead.

_USE_BLOCK_OBSERVED = []



def _plusmap_placement(n_qubits, k):
    """(tag_wires, payload_base) in LOCAL coordinates. The only definition."""
    base = max(k, 1)
    return tuple(range(k)), base


def _sum_sectors(frame, summands):
    """The ONE sector policy for sum frames -- shared by NPlusMap and PlusMap.

    Sectors say which codes belong to which branch: ordered, typed, disjoint
    and exhaustive.

    A summand that is itself a sum spans SEVERAL tag words -- in (Z3, Z5) the
    second spans 3..7 -- so `tag_values` is DERIVED from the codes and the
    payload width, never assumed to be the summand index.

    Callers must pass the UNWIDENED frame: the derivation is
    `code >> payload_width`, and widening shifts every code left, so deriving
    tags after widening records corrupted outer tags. `with_spectators` then
    shifts the sector codes and carries tag_values through unchanged.
    """
    from lang.types import payload_width as _pwf
    from compile.frames import Sector as _Sec
    pw = _pwf(frame.logical) if isinstance(frame.logical, Plus) else 0
    secs, at = [], 0
    for i, sm in enumerate(summands):
        d = semantic_dim(sm)
        codes = frame.codes[at:at + d]
        tags = tuple(sorted({c >> pw for c in codes}))
        secs.append(_Sec(i, sm, codes, tags))
        at += d
    return tuple(secs)


def _with_sum_sectors(frame, summands, label):
    """Re-label `frame` with sectors, preserving its ports.

    ports= is not optional: rebuilding a Frame without it silently drops
    truthful residual/context metadata.

    If the summands do not tile the frame -- which happens when a summand is
    Arrow-typed, so its encoding is a wire bundle rather than a sum region --
    no sectors are recorded. Recording a wrong tiling would be worse than
    recording none.
    """
    if sum(semantic_dim(sm) for sm in summands) != frame.dim:
        return frame
    return Frame(logical=frame.logical, n_qubits=frame.n_qubits,
                 codes=frame.codes, expr=frame.expr, label=label,
                 sectors=_sum_sectors(frame, summands), ports=frame.ports)


def _nplusmap_frames(t):
    """NPlusMap's selection: independent ingress and egress, sectors, then a
    common register.

    Ingress and egress are canonical frames of their own types and may have
    different natural widths -- (IA (+) BIA (+) I) needs 4 qubits while its
    image (IA (+) (IA (+) IA) (+) I) needs 3. Selecting them at those two
    widths and stopping there left the emitter with a 4-qubit register and a
    3-qubit output frame, which Invariant W rejects outright: the artifact
    could not even be built, let alone be truthful.

    Sectors are recorded BEFORE widening -- tag_values derive as
    `code >> payload_width`, and widening shifts every code -- and
    `with_spectators` then carries sectors, tag_values and ports through,
    recording the pad as a typed residual port. The allocator consumes this
    selected width; W is not repaired downstream.
    """
    from lang.types import build_plus_tree
    dom = build_plus_tree(list(t.summand_types))
    cods = [type_of(br)[1] for br in t.branches]
    cod = build_plus_tree(cods)
    fin, fout = canonical_frame(dom), canonical_frame(cod)
    fin = _with_sum_sectors(fin, list(t.summand_types), "NPlusMap in")
    fout = _with_sum_sectors(fout, cods, "NPlusMap out")
    want = max(fin.n_qubits, fout.n_qubits)
    if fin.n_qubits < want:
        fin = with_spectators(fin, want)
    if fout.n_qubits < want:
        fout = with_spectators(fout, want)
    return fin, fout


def _plusmap_frames(t):
    """Binary PlusMap's selection, with exactly TWO sectors on each boundary.

    The two boundaries are selected INDEPENDENTLY: neither is inferred from
    the other, and they are not assumed equal. Their sectors are the parent's
    occurrence-level inclusions J_L^-, J_R^- (ingress) and J_L^+, J_R^+
    (egress).

    Code selection is unchanged from the generic canonical path: this adds
    sectors and nothing else.
    """
    d_, c_ = type_of(t)                  # Plus(ty_left, ty_right) -> Plus(cods)
    fin, fout = canonical_frame(d_), canonical_frame(c_)
    out_summands = [type_of(t.left)[1], type_of(t.right)[1]]
    # Sectors BEFORE widening; with_spectators then shifts codes and adds the
    # residual port itself.
    fin = _with_sum_sectors(fin, [t.ty_left, t.ty_right], "PlusMap in")
    fout = _with_sum_sectors(fout, out_summands, "PlusMap out")
    want = max(fin.n_qubits, fout.n_qubits)
    if fin.n_qubits < want:
        fin = with_spectators(fin, want)
    if fout.n_qubits < want:
        fout = with_spectators(fout, want)
    return fin, fout


def allocation_width(t: Term, env: Env = None) -> int:
    """The register width for `t` -- the SINGLE authority.

    Both the allocator and `select_frames` call this, so the emitter's frames
    and the circuit agree by construction and Invariant W's content becomes
    "nobody allocated something other than this", which is the drift it
    exists to catch.
    """
    # Deliberately NOT max(width(dom), width(cod)): the judgment types fix the
    # semantic space, not the embedding, and folding them in here is what
    # overrode dist_l's 4-qubit selection with a 5-qubit register.
    # Composites allocate structurally from their operands, so that an
    # operand needing a wider register than its judgment type (Encode's
    # ancilla, a distributor's shared layout) is actually given the room --
    # otherwise the emitter's selection and the register disagree.
    if isinstance(t, TenTerm):
        return allocation_width(t.f, env) + allocation_width(t.g, env)
    if isinstance(t, Seq):
        return max(allocation_width(t.f, env), allocation_width(t.g, env))

    n = _internal_width(t)
    if _contains_encode_decode(t):
        n = max(n, 2)          # the legacy one-hot pair works in two wires
    if env:
        _main = n
        for phys_list in env.values():
            for phys in phys_list:
                n = max(n, phys + 1)
        # An OPEN sum places its main interface AROUND the coordinates its
        # environment owns: a resource its branches bind cannot also carry
        # this occurrence's tag or payload. So the register needs the main
        # span PLUS one coordinate per owned wire -- exactly one each, which
        # is why a single-wire context takes a 2-wire sum to 3 and no
        # further. `phys + 1` alone only notices a resource sitting ABOVE the
        # span, which is why the same binding at wire 2 compiled and at wire
        # 0 collided.
        if isinstance(t, (PlusMap, NPlusMap)):
            owned = {w for nm, _ty in _ordered_free_vars(t) if nm in env
                     for w in env[nm]}
            if owned:
                n = max(n, _main + len(owned))
    return n


def _distributor_canonical_frames(t):
    """The canonical frames of a distributor, when its own wire permutation
    actually realises the canonical iso -- otherwise None.

    Equal WIDTH is not the right criterion: UndistR(I, I, Bool) has a 2-qubit
    domain and codomain whose canonical embeddings are codes (0,2,3) and
    (0,1,2), which no wire permutation relates. Nor is "the permutation makes
    the two frames identical": the permutation's job is to IMPLEMENT the
    relabelling, so for dist_r both frames are canonical and the wire swap is
    what realises the iso. The truthful check is that the permutation carries
    each domain code to the codomain code of its image under the canonical
    iso; then the framed semantics is exactly that iso, with no leakage, at
    zero gates, and the artifact's public boundary stays canonical.
    """
    from compile.frames import distributor_iso, permute_index
    d_, c_ = type_of(t)
    cd, cc = canonical_frame(d_), canonical_frame(c_)
    if cd.n_qubits != cc.n_qubits or cd.dim != cc.dim:
        return None
    fn = {DistL: dist_L_perm, DistR: dist_R_perm,
          UndistL: undist_L_perm, UndistR: undist_R_perm}[type(t)]
    tagged = fn(t.a, t.b, t.c)
    if tagged.tag_perm is not None or tagged.tag_flips:
        return None                    # tag moves are not plain wire moves
    # The FORWARD map: permute_index already sends a physical index to where
    # this wire permutation puts it. Using the inverse here passes anyway for
    # a symmetric perm -- DistR(Q,I,I) is [1,0] -- and fails for an
    # asymmetric one such as DistR(Q(x)Q,I,I) at [2,0,1], the same trap that
    # hid the pending-permutation direction error behind TwistTen(Q,Q).
    fwd = list(tagged.perm.new_to_old)
    try:
        iso = distributor_iso(t.a, t.b, t.c, type(t).__name__)
    except Exception:
        return None
    for k, code in enumerate(cd.codes):
        if permute_index(code, fwd, cd.n_qubits) != cc.codes[iso[k]]:
            return None
    return cd, cc


def _check_open_placement(*, branch_name, payload_phys, context_phys,
                          tag_phys, cmds, wire_map):
    """Reject an overlapping open-branch placement BEFORE emission.

    A pre-emission safety guard only: it repairs nothing, infers no frame and
    adds no metadata. It uses evidence already computed on this path -- the
    payload/context/tag physical placements and the mapped argument list of
    each command -- and converts what would otherwise surface from inside the
    backend ("Multiple operation arguments reference q[N]") into a
    deterministic UnsupportedFrame naming the wire and the two roles.
    """
    roles = (("tag", list(tag_phys)),
             ("payload", list(payload_phys)),
             ("context", list(context_phys)))
    for role, wires in roles:
        if len(set(wires)) != len(wires):
            dup = next(w for w in wires if wires.count(w) > 1)
            raise UnsupportedFrame(
                f"{branch_name}: the {role} placement {wires} is not "
                f"injective -- physical wire {dup} is claimed twice. "
                f"Failing closed before emission.")
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            (ra, wa), (rb, wb) = roles[i], roles[j]
            shared = sorted(set(wa) & set(wb))
            if shared:
                raise UnsupportedFrame(
                    f"{branch_name}: physical wire {shared[0]} is claimed by "
                    f"both the {ra} placement {wa} and the {rb} placement "
                    f"{wb}. The derivation does not identify that coordinate "
                    f"with itself, so the branch cannot be emitted. Failing "
                    f"closed before emission.")
    for cmd in cmds:
        mapped = [wire_map(qb.index[0]) for qb in cmd.qubits]
        if len(set(mapped)) != len(mapped):
            dup = next(w for w in mapped if mapped.count(w) > 1)
            raise UnsupportedFrame(
                f"{branch_name}: operation {cmd.op.type.name} would receive "
                f"physical wire {dup} twice (mapped arguments {mapped}). "
                f"Failing closed before emission.")


def select_frames(t: Term, ctx=None):
    """Select this term's boundary frames.

    `ctx` is the derivation's SelectionContext. Passing EMPTY_SELECTION
    asserts the occurrence is provably closed and FAILS for an open term --
    otherwise the context-free fallback this model removes would simply return
    under a new name. `ctx=None` is the not-yet-migrated legacy path.
    """
    if ctx is not None:
        ctx.require_closed(
            t, [nm for nm, _ in _ordered_free_vars(t)],
            where=f"select_frames({type(t).__name__})")
    table = facts(_select_frames_impl)
    if table is None:
        return _select_frames_impl(t)
    key = id(t)
    if key not in table:
        table[key] = t, _select_frames_impl(t)
    return table[key][1]


def _select_frames_impl(t: Term):
    """The boundary frames the emitter for `t` selects.

    Emitter-specific selections come first; everything else selects the
    canonical frame of its own interface. This is consulted BEFORE the
    register is allocated, so that a derivation which chooses a narrower
    layout actually gets it -- sizing from judgment types instead silently
    overrides the selection.
    """
    if isinstance(t, Inverse):
        fin, fout = select_frames(t.body)
        return fout, fin
    if isinstance(t, RepresentationScope):
        return select_frames(Seq(t.forward, t.body, Inverse(t.forward)))
    if isinstance(t, (DistL, DistR, UndistL, UndistR)):
        # The shared narrower layout exists to solve a WIDTH mismatch: sizing
        # from the judgment types gives (for unequal-width dist_l) a 5-qubit
        # domain against a 4-qubit codomain and wrongly suggests no gate-free
        # distributor exists.
        #
        # Where the two canonical widths already agree there is no such
        # mismatch, so the canonical frames are selectable and are preferred:
        # they keep the artifact's public boundary canonical. Choosing the
        # shared layout there instead would hand every external caller a
        # rotated interface -- dist_r's domain reading is A-outer while the
        # shared layout is tag-outer, which made QSwitch[id,id] compare
        # against a canonically framed `id` at fidelity 0.5.
        #
        # In the equal-width case the two canonical layouts differ by a WIRE
        # permutation, which the emitter contributes and which costs no gates.
        _canon = _distributor_canonical_frames(t)
        if _canon is not None:
            return _canon
        return distributor_frames(t.a, t.b, t.c, type(t).__name__)
    if isinstance(t, TenTerm):
        # Compose the operands' SELECTED frames, including any residual
        # wires they hold. Falling back to the canonical frame of the tensor
        # type would ignore an operand's own layout choice and let its
        # residual coordinates collide with the other operand's.
        from compile.frames import tensor_frame as _tf
        lf_in, lf_out = select_frames(t.f)
        rf_in, rf_out = select_frames(t.g)
        return (_tf(lf_in, rf_in, label="ten in"),
                _tf(lf_out, rf_out, label="ten out"))

    if isinstance(t, Seq):
        shape = _recognize_cs_shape(t)
        if shape is not None:
            dom, cod = type_of(t)
            fin, fout = canonical_frame(dom), canonical_frame(cod)
            ambient = max(fin.n_qubits, fout.n_qubits)
            if fin.n_qubits < ambient:
                fin = with_spectators(
                    fin, ambient, residual_name="cs_frame")
            if fout.n_qubits < ambient:
                fout = with_spectators(
                    fout, ambient, residual_name="cs_frame")
            return fin, fout
        # A Seq's effective boundary is its producer's input and its
        # consumer's output, taken from their own selections.
        f_in, _ = select_frames(t.f)
        _, g_out = select_frames(t.g)
        n_amb = max(f_in.n_qubits, g_out.n_qubits)
        if f_in.n_qubits < n_amb:
            f_in = with_spectators(f_in, n_amb, residual_name="splice_pad")
        if g_out.n_qubits < n_amb:
            g_out = with_spectators(g_out, n_amb, residual_name="splice_pad")
        return f_in, g_out

    if isinstance(t, NPlusMap):
        return _nplusmap_frames(t)
    if isinstance(t, PlusMap):
        return _plusmap_frames(t)

    if isinstance(t, Lam):
        # A lambda's [dom | cod] carrier presents its body's OWN selected
        # egress at the cod positions (a distributor body keeps the shared
        # layout; the canonical chart of the arrow type would misreport the
        # result the body actually places), beside the canonical chart of
        # the binder. The body's selection is used when it is a chart of the
        # cod on exactly the cod wires; otherwise the arrow's canonical chart.
        # The ingress keeps the default selection (the context, widened to
        # the carrier).
        from compile.frames import tensor_frame as _tf
        d_, c_ = type_of(t)
        fin = canonical_frame(d_)
        _, body_out = select_frames(t.body)
        wB = width(t.cod)
        if body_out.n_qubits == wB and code_count(body_out.codes) == semantic_dim(t.cod):
            _car = _tf(canonical_frame(t.dom), body_out, label="lam carrier")
            fout = Frame(logical=c_, n_qubits=_car.n_qubits, codes=_car.codes,
                         expr=_car.expr, label="lam carrier", ports=_car.ports)
        else:
            fout = canonical_frame(c_)
        want = max(fin.n_qubits, fout.n_qubits)
        if fin.n_qubits < want:
            fin = with_spectators(fin, want)
        if fout.n_qubits < want:
            fout = with_spectators(fout, want)
        return fin, fout

    if isinstance(t, EncodeQubit):
        return encode_qubit_frames()
    if isinstance(t, DecodeQubit):
        fin, fout = encode_qubit_frames()
        return fout, fin                       # Decode is Encode reversed

    d_, c_ = type_of(t)
    fin, fout = canonical_frame(d_), canonical_frame(c_)

    # A term whose interfaces have different widths, or which needs scratch
    # wires (Lam/Apply function layout), SELECTS both frames in the register
    # it actually uses, recording the extra coordinates as residual ports.
    # This is a declared selection, not boundary widening: it happens here,
    # in the one place selection lives, so the allocator and the emitter agree
    # by construction and Invariant W stays strict.
    # Selection is INDEPENDENT of allocation: it must not consult
    # _internal_width, or the two move together and Invariant W -- which
    # compares the allocation against the independently selected frames --
    # becomes vacuous.
    want = max(fin.n_qubits, fout.n_qubits)
    if fin.n_qubits < want:
        fin = with_spectators(fin, want)
    if fout.n_qubits < want:
        fout = with_spectators(fout, want)
    return fin, fout


def _continuation_touches(body: Term, name: str) -> bool:
    """Does a continuation node inside `body` take, as an ABSTRACT operand,
    the binder `name` or a variable bound from it through tensor
    eliminations? Such a binder's slot is laid out from its typed ports."""
    def walk(t, fed):
        if not fed:
            return False
        if isinstance(t, LetPair):
            fed2 = (fed | {t.x, t.y}
                    if isinstance(t.pair, Var) and t.pair.name in fed
                    else fed - {t.x, t.y})
            return walk(t.pair, fed) or walk(t.body, fed2)
        if isinstance(t, Lam):
            return walk(t.body, fed - {t.name})
        if isinstance(t, Capture) and not isinstance(t.term, Lam):
            if _free_names(t.term) & fed:
                return True
        if isinstance(t, HandleFamily):
            for op in tuple(t.providers) + (t.client,):
                if not isinstance(op, Lam) and (_free_names(op) & fed):
                    return True
        return any(walk(sub, fed) for sub in _subterms(t))
    return walk(body, frozenset({name}))


def _var_value_uses(term: Term, name: str) -> bool:
    """Does `name` occur in `term` other than as an application head?"""
    if isinstance(term, Var):
        return term.name == name
    if isinstance(term, Apply):
        head_ok = isinstance(term.f, Var) and term.f.name == name
        return ((not head_ok and _var_value_uses(term.f, name))
                or _var_value_uses(term.arg, name))
    if isinstance(term, Lam) and term.name == name:
        return False
    if isinstance(term, LetPair) and isinstance(term.pair, Var) \
            and term.pair.name == name:
        # a projection of the handle tree: its components' uses decide
        return (_var_value_uses(term.body, term.x)
                or _var_value_uses(term.body, term.y))
    if isinstance(term, LetPair) and name in (term.x, term.y):
        return _var_value_uses(term.pair, name)
    return any(_var_value_uses(sub, name) for sub in _subterms(term))


# A retained head consumes no function-layout lines when applied. The
# enclosing binders are an input to width analysis, local to this path.
def _family_width(t, heads) -> int:
    """Register width for a HandleFamily whose extras are eliminated: its
    context, the ground result with the placed extras, and whatever an
    operand body needs beyond its own (virtual) interface."""
    from lang.types import width as type_width
    dom, _cod = type_of(t)
    data_extras = sum(type_width(k) for k in t.k_tys if not _contains_lolli(k))
    operand_internal = 0
    for i, u in enumerate(t.providers):
        if isinstance(u, Lam):
            own = (type_width(t.a_tys[i]) + type_width(t.b_tys[i])
                   + type_width(t.k_tys[i]))
            operand_internal = max(operand_internal,
                                   _internal_width(u.body, heads - {u.name}) - own)
    if isinstance(t.client, Lam):
        ftree = left_tensor(Arrow(a, b) for a, b in zip(t.a_tys, t.b_tys))
        operand_internal = max(operand_internal,
                               _internal_width(t.client.body, heads - {t.client.name})
                               - type_width(ftree))
    return max(type_width(dom), type_width(t.c_ty) + data_extras,
               operand_internal)


@node_fact
def _internal_width(t: Term, heads=frozenset()) -> int:
    """Compute internal wire width needed for a term.

    For most terms, this is max(width(dom), width(cod)).
    For higher-order terms (Lam, Apply), we need extra wires for the function layout.
    """
    from lang.types import width as type_width

    if isinstance(t, (Deferred, Freeze, Export)):
        return 0                 # a retained value occupies no wire
    if isinstance(t, Inverse):
        return _internal_width(t.body, heads)
    if isinstance(t, RepresentationScope):
        return max(_internal_width(t.forward, heads), _internal_width(t.body, heads))
    if isinstance(t, Lam):
        # Lam needs width(A) + width(B) for the function layout [A_slot | B_slot].
        # The body needs ONLY its own internal width: a free variable is typed
        # as the identity on its own wires (typing_/check.type_of: Var maps to
        # (ty, ty)), so the captured context is already inside the body's
        # typing judgment and therefore inside _internal_width(t.body, heads). The
        # emitter's placement contract agrees: an open Lam is emitted at its
        # own offset with the context at [offset, offset+ctx_w) and the binder
        # at [offset+ctx_w, offset+ctx_w+wA) -- both spans the body's typing
        # already covers. Adding ctx_w on top of body_internal counted the
        # context twice, compounding per nesting level (the abstract QSwitch
        # allocated 12 wires against its selected 8-wire carrier, the
        # eta-expanded switch 34 against 14), and the excess used to survive
        # only as a root 'fn_layout' residual fixed at |0>.
        wA = type_width(t.dom)
        wB = type_width(t.cod)
        return max(wA + wB, _internal_width(t.body, heads - {t.name}))

    if isinstance(t, Apply):
        # Nested Apply chain fully β-reducible: compute width on the reduced form
        # so we don't over-allocate for the abstract layout.
        reduced = _peel_apply_chain(t, {})
        if reduced is not None:
            return _internal_width(reduced, heads)
        if isinstance(t.f, Var) and t.f.name in heads:
            # applying a retained value: argument lines in, result lines out
            _fd, _fc = type_of(t.f)
            if isinstance(_fc, Arrow):
                return max(_internal_width(t.arg, heads), type_width(_fc.cod),
                           type_width(_fc.dom))

        # Apply needs f's internal width (which includes [A_slot | B_slot])
        # plus arg's internal width, but they overlap on A_slot
        f_dom, f_cod = type_of(t.f)
        if isinstance(f_cod, Arrow):
            wA = type_width(f_cod.dom)
            wB = type_width(f_cod.cod)
            # Check for closed lambda: f_dom = Unit means no context wires
            # In this case, we can compile as β-reduced (arg;body) with no extra wires
            if isinstance(t.f, Lam) and isinstance(f_dom, Unit):
                # Closed lambda application: internal width is just wA (= wB for endomorphisms)
                arg_internal = _internal_width(t.arg, heads)
                body_internal = _internal_width(t.f.body, heads - {t.f.name})
                return max(wA, wB, arg_internal, body_internal)
            else:
                f_internal = _internal_width(t.f, heads)
                arg_internal = _internal_width(t.arg, heads)
                # f and arg overlap on A_slot, so we need max, not sum
                return max(wA + wB, f_internal, arg_internal)
        else:
            # Fallback
            dom, cod = type_of(t)
            return max(type_width(dom), type_width(cod))

    if isinstance(t, Capture):
        # The question lines come from the captured computation's context;
        # the continuation's [Q | R] carrier is reserved beside them. The
        # retained fragment itself lives in a scratch register.
        dom, cod = type_of(t)
        if isinstance(t.term, Var):
            # neutral: a retyping of the variable's own bundle
            return max(type_width(dom), type_width(cod))
        return max(type_width(dom) + type_width(cod), _internal_width(t.term, heads))

    if isinstance(t, HandleFamily):
        # Interfaces and retained extras are handles (no lines); placed
        # extras are data lines of the providers' context. Returned
        # un-eliminated, a retained extra is realized on a carrier at the
        # public export, so room for it is kept then.
        return _family_width(t, heads) + sum(type_width(k) for k in t.k_tys
                                      if _contains_lolli(k))

    if isinstance(t, Seq):
        # A recognized coherent-sharing residual is emitted directly: its
        # distributor/map syntax is derivation authority, not executable
        # workspace. Size the residual from its own judgment carrier.
        if _recognize_cs_shape(t) is not None:
            dom, cod = type_of(t)
            return max(type_width(dom), type_width(cod))
        return max(_internal_width(t.f, heads), _internal_width(t.g, heads))

    if isinstance(t, TenTerm):
        return _internal_width(t.f, heads) + _internal_width(t.g, heads)

    if isinstance(t, LetPair):
        inner = heads - {t.x, t.y}
        if isinstance(t.pair, HandleFamily):
            need = max(_family_width(t.pair, heads),
                       _internal_width(t.body, inner | {t.y}))
            if _var_value_uses(t.body, t.y):
                need += sum(type_width(k) for k in t.pair.k_tys
                            if _contains_lolli(k))
            return need
        if isinstance(t.pair, Capture) and not isinstance(t.pair.term, Var):
            # The continuation is a HANDLE: it takes lines only if the body
            # uses it as a value (exports it); an application needs none.
            dom, _cod = type_of(t.pair)
            k_ty = Arrow(t.pair.q, t.pair.r)
            need = max(type_width(dom), _internal_width(t.body, inner | {t.y}))
            if _var_value_uses(t.body, t.y):
                need += type_width(k_ty)
            return need
        if isinstance(t.pair, Var) and t.pair.name in heads:
            return _internal_width(t.body, inner | {t.x, t.y})
        return max(_internal_width(t.pair, heads), _internal_width(t.body, inner))

    if isinstance(t, Pair):
        return _internal_width(t.fst, heads) + _internal_width(t.snd, heads)

    if isinstance(t, Sum):
        # Frame width, not logical width: the target carries the tag plus the
        # shared payload of the completed branches.
        dom_s, cod_s = type_of(t)
        return max(type_width(dom_s), type_width(cod_s),
                   max((_internal_width(b, heads) for b in (t.left, t.right)), default=0))

    if isinstance(t, (DistL, DistR, UndistL, UndistR)):
        # All four distributors are gate-free in the derivation-selected
        # SHARED layout; sizing from the judgment types instead gives (for
        # dist_l) a 5-qubit domain against a 4-qubit codomain and wrongly
        # suggests no gate-free distributor exists. Allocation must READ the
        # selection here rather than recompute a width of its own -- a second
        # width policy would silently override the selected frame.
        _fi, _fo = select_frames(t)
        return max(_fi.n_qubits, _fo.n_qubits)

    if isinstance(t, ValidTagControl):
        return tag_width(t.dt_rep) + max(width(t.a_ty), _internal_width(t.body, heads))

    if isinstance(t, DatatypeControl):
        # Tensor frame: [ D_tag | A payload ].  Deliberately NOT the flat sum
        # frame -- see the DatatypeControl docstring.
        from lang.types import tag_width as _tw_dc, Ten as _Ten_dc
        k_dc = _tw_dc(t.dt_rep)
        br_int = max((_internal_width(b, heads) for b in t.branches), default=0)
        return max(type_width(_Ten_dc(t.dt_rep, t.a_ty)), k_dc + br_int)

    if isinstance(t, NPlusMap):
        # Invariant L: size from the CANONICAL layout of the whole domain, not
        # from an independent (branch-count + max-summand) allocation. The old
        # formula diverged from the flat encoding exactly when a summand is
        # itself a sum — e.g. (Z3, Z5): canonical 3 vs old 1 + 3 = 4 — leaving
        # the emitter and the register allocator disagreeing about the frame.
        from lang.types import (build_plus_tree, flatten_plus,
                                tag_width as _tw)
        dom_sum = build_plus_tree(list(t.summand_types))
        canonical = type_width(dom_sum)
        leaf_counts = [len(flatten_plus(st)) for st in t.summand_types]
        if all(m == 1 for m in leaf_counts):
            # Controlled-emission path: branch circuits are emitted into the
            # shared payload region, so the parent must also cover k + branch.
            branch_internal = max(_internal_width(br, heads) for br in t.branches)
            return max(canonical, _tw(dom_sum) + branch_internal)
        # Block-synthesis path: branches are compiled separately and only their
        # unitaries are splatted, so the parent needs exactly the canonical frame.
        return canonical

    # Default: use type widths
    dom, cod = type_of(t)
    return max(type_width(dom), type_width(cod))


# ── Term-level normalization (mirrors OCaml elaboration) ─────────────
#
# The OCaml elaborator β-reduces Apply(Lam(x,A,e), v) and substitutes
# LetTen bindings before sending to Python.  For terms built directly
# via the Python API we do the same transformations here so that Case
# branches never contain free variables.
#
#   LetPair(x, y, Pair(v1, v2), body) → body[v1/x, v2/y]
#   Var(name) with name in subst_env    → subst_env[name]

def _contains_var(term: Term, name: str) -> bool:
    """Check if term contains a free reference to Var(name)."""
    if isinstance(term, Var):
        return term.name == name
    if isinstance(term, Seq):
        return _contains_var(term.f, name) or _contains_var(term.g, name)
    if isinstance(term, TenTerm):
        return _contains_var(term.f, name) or _contains_var(term.g, name)
    if isinstance(term, Pair):
        return _contains_var(term.fst, name) or _contains_var(term.snd, name)
    if isinstance(term, LetPair):
        if _contains_var(term.pair, name):
            return True
        if term.x == name or term.y == name:
            return False  # shadowed
        return _contains_var(term.body, name)
    if isinstance(term, Lam):
        if term.name == name:
            return False  # shadowed
        return _contains_var(term.body, name)
    if isinstance(term, Apply):
        return _contains_var(term.f, name) or _contains_var(term.arg, name)
    if isinstance(term, Case):
        return _contains_var(term.left, name) or _contains_var(term.right, name)
    if isinstance(term, CaseExpr):
        if _contains_var(term.scrut, name):
            return True
        if term.x == name or term.y == name:
            return False
        return _contains_var(term.left, name) or _contains_var(term.right, name)
    if isinstance(term, PlusMap):
        return _contains_var(term.left, name) or _contains_var(term.right, name)
    if isinstance(term, NPlusMap):
        return any(_contains_var(b, name) for b in term.branches)
    if isinstance(term, Capture):
        return _contains_var(term.term, name)
    if isinstance(term, CasePar):
        return _contains_var(term.case, name)
    if isinstance(term, HandleFamily):
        return (any(_contains_var(u, name) for u in term.providers)
                or _contains_var(term.client, name))
    return False


# ---------------------------------------------------------------------------
# The normalization seam: the paper's context-closed, deterministic,
# leftmost-outermost normalizer, run before typing, allocation and
# emission. Rule priority (paper): A, B, E, G, C, C', D, CxL, CxR, H*,
# SL, SR, FL, FR, F. Only rules whose redexes are constructible from
# the terms this seam receives are implemented — (A) beta_lolli and
# (B) beta_tensor; rule G contracts only a map applied to an explicit
# coherent-sum former, which the sealed Source surface cannot build
# (LIMITATIONS §8), so an applied map with a neutral scrutinee is a
# NORMAL FORM here, as are `let (x⊗y) = R in N` for a non-pair result R
# and Atom-headed neutral spines. No rewrite outside the paper's list is
# performed.
# ---------------------------------------------------------------------------

# Every term constructor this seam has been audited against. The
# traversal FAILS EXPLICITLY on anything else instead of silently
# treating it as a leaf — a future binder-introducing constructor must
# be added to _BINDER_SPEC and this list, not discovered by a miscompile.
_AUDITED_TERM_CLASSES = frozenset({
    'Seq', 'PositionalLam', 'Contextual',
    'Apply', 'AssocPlusL', 'AssocPlusR', 'AssocTenL', 'AssocTenR', 'CCX',
    'CH', 'CRz', 'CS', 'CSWAP', 'CSdg', 'CX', 'CZ', 'Cap', 'Case',
    'CaseExpr', 'CasePar', 'Ctrl', 'Cup', 'DatatypeControl', 'DecodeQubit', 'DistL',
    'DistR', 'EncodeQubit', 'ExpInvolution', 'ExpSwap', 'Feedback',
    'FunVar', 'GlobalPhase', 'H', 'Id', 'Lam', 'LetPair', 'NPlusMap',
    'Pair', 'Phase', 'PhasedControl', 'PhasedPlusMap', 'PlusMap', 'Rx',
    'Ry', 'Rz', 'S', 'Sdg', 'Sum', 'SumAssocL', 'SumAssocR', 'SumTwist',
    'T', 'TagPerm', 'Tdg', 'TenTerm', 'TensorAssocL', 'TensorAssocR',
    'TensorTwist', 'TwistPlus', 'TwistTen', 'UndistL', 'UndistR', 'Var',
    'WireIdentity', 'X', 'Y', 'Z', 'Capture', 'HandleFamily', 'Deferred',
    'Freeze', 'Export', 'Inverse', 'RepresentationScope', 'ValidTagControl',
})

# Binder-introducing constructors: binder field(s), and which term field
# each binder scopes over.
_BINDER_SPEC = {
    'Lam': {'body': ('name',)},
    'LetPair': {'body': ('x', 'y')},
    'CaseExpr': {'left': ('x',), 'right': ('y',)},
}


def _is_term_node(v) -> bool:
    if isinstance(v, _SwapRun):
        return True
    if isinstance(v, Seq):          # Seq is a hand-rolled variadic class
        return True
    return (hasattr(v, '__dataclass_fields__')
            and type(v).__module__ == 'lang.terms')


def _term_fields(t):
    """(field_name, value) for every field of t, after the audit.
    Values may be term nodes, tuples of term nodes, or plain data
    (types, floats, names) which callers skip."""
    import dataclasses as _dc
    name = type(t).__name__
    if isinstance(t, _SwapRun):
        return []
    if name not in _AUDITED_TERM_CLASSES:
        raise TypeError(
            f"normalization seam: unaudited term constructor {name!r}; "
            f"extend _AUDITED_TERM_CLASSES / _BINDER_SPEC before "
            f"compiling this term")
    if isinstance(t, Seq):          # hand-rolled slots class, no fields()
        return [('f', t.f), ('g', t.g)]
    return [(f.name, getattr(t, f.name)) for f in _dc.fields(t)]


def _bound_here(t, field: str) -> frozenset:
    spec = _BINDER_SPEC.get(type(t).__name__)
    if not spec:
        return frozenset()
    return frozenset(getattr(t, b) for b in spec.get(field, ()))


def _all_names(term: Term, out: set | None = None) -> set:
    """Every variable name occurring in term — free, bound, or as a
    binder. Used to pick genuinely fresh names."""
    if out is None:
        out = set()
    if isinstance(term, (Var, FunVar)):
        out.add(term.name)
        return out
    spec = _BINDER_SPEC.get(type(term).__name__)
    if spec is not None:
        for binders in spec.values():
            for b in binders:
                out.add(getattr(term, b))
    for _fn, v in _term_fields(term):
        if _is_term_node(v):
            _all_names(v, out)
        elif isinstance(v, tuple):
            for item in v:
                if _is_term_node(item):
                    _all_names(item, out)
    return out


def _free_names(term: Term, bound: frozenset = frozenset()) -> set:
    """Free variable names of term (Var and FunVar occurrences — FunVar
    is the raw layer's encoding of an arrow-typed variable occurrence),
    shadow-aware, over every audited constructor."""
    return set(_intrinsic_free(term)).difference(bound)


def _intrinsic_free(t: Term) -> frozenset:
    """Free at this node, independent of the context in which it occurs."""
    if isinstance(t, Deferred):
        return frozenset(name for name, _ in t.ctx)
    if isinstance(t, (Freeze, Export)):
        return frozenset()
    if isinstance(t, (Var, FunVar)):
        return frozenset((t.name,))
    table = facts(_intrinsic_free)
    if table is not None and id(t) in table:
        return table[id(t)][1]
    out = set()
    for field, value in _term_fields(t):
        here = _bound_here(t, field)
        for child in (value if isinstance(value, tuple) else (value,)):
            if _is_term_node(child):
                out.update(_intrinsic_free(child) - here)
    names = frozenset(out)
    if table is not None:
        table[id(t)] = t, names
    return names


def _fresh_name(base: str, avoid: set) -> str:
    """A name not colliding with ANY name in `avoid` — robust against
    adversarial inputs that already carry the fresh suffix."""
    k = 0
    while True:
        k += 1
        cand = f"{base}%a{k}"
        if cand not in avoid:
            avoid.add(cand)
            return cand


def _rebuild(term: Term, updates: dict) -> Term:
    if isinstance(term, Seq):
        return Seq(updates.get('f', term.f), updates.get('g', term.g))
    import dataclasses as _dc
    return _dc.replace(term, **updates)


def _rename_bound(term: Term, old: str, new: str) -> Term:
    """Alpha-rename free occurrences of `old` in term to `new`,
    PRESERVING the occurrence representation: Var stays Var, FunVar
    stays FunVar (an arrow-typed occurrence must not silently change
    encoding)."""
    if isinstance(term, Var):
        return Var(new, term.ty) if term.name == old else term
    if isinstance(term, FunVar):
        return (FunVar(new, term.dom, term.cod)
                if term.name == old else term)
    updates = {}
    for fn, v in _term_fields(term):
        if old in _bound_here(term, fn):
            continue                     # shadowed below this field
        if _is_term_node(v):
            nv = _rename_bound(v, old, new)
            if nv is not v:
                updates[fn] = nv
        elif isinstance(v, tuple) and any(_is_term_node(i) for i in v):
            nv = tuple(_rename_bound(i, old, new) if _is_term_node(i)
                       else i for i in v)
            if any(a is not b for a, b in zip(nv, v)):
                updates[fn] = nv
    return _rebuild(term, updates) if updates else term


def _substitute(term: Term, name: str, replacement: Term) -> Term:
    """Capture-avoiding substitution term[replacement/name] over every
    audited constructor.

    Free Var(name) and FunVar(name) occurrences are replaced. A binder
    in `term` colliding with a free variable of `replacement` is
    alpha-renamed first, with a name fresh against ALL names of both the
    term and the replacement (adversarial already-suffixed names
    included), so the paper's unrestricted linear beta (rule A) can
    substitute an OPEN argument without capture."""
    fv = _free_names(replacement)
    avoid: set | None = None            # computed only if renaming is needed

    def go(t, bound):
        nonlocal avoid
        if isinstance(t, (Var, FunVar)):
            if t.name == name and name not in bound:
                return replacement
            if isinstance(t, Deferred) and name not in bound \
                    and any(n_ == name for n_, _t in t.ctx):
                # the deferred value's named context follows the renaming
                if not isinstance(replacement, Var):
                    raise TypeCheckError(
                        f"substitution: the context component {name!r} of a "
                        f"deferred value can only be renamed, not replaced by "
                        f"{type(replacement).__name__}")
                return Deferred(t.name, t.ty, tuple(
                    (replacement.name if n_ == name else n_, ty_)
                    for n_, ty_ in t.ctx))
            return t
        # alpha-rename any binder of t that would capture replacement's
        # free variables (only where `name` is still substitutable below)
        spec = _BINDER_SPEC.get(type(t).__name__)
        if spec is not None and name not in bound:
            renames = []
            for field, binders in spec.items():
                for b in binders:
                    bname = getattr(t, b)
                    if bname != name and bname in fv:
                        renames.append((field, b, bname))
            if renames:
                if avoid is None:
                    avoid = _all_names(term) | _all_names(replacement)
                for field, battr, bname in renames:
                    nn = _fresh_name(bname, avoid)
                    t = _rebuild(t, {
                        battr: nn,
                        field: _rename_bound(getattr(t, field), bname, nn),
                    })
        updates = {}
        for fn, v in _term_fields(t):
            b = bound | _bound_here(t, fn)
            if _is_term_node(v):
                nv = go(v, b)
                if nv is not v:
                    updates[fn] = nv
            elif isinstance(v, tuple) and any(_is_term_node(i) for i in v):
                nv = tuple(go(i, b) if _is_term_node(i) else i for i in v)
                if any(x is not y for x, y in zip(nv, v)):
                    updates[fn] = nv
        return _rebuild(t, updates) if updates else t

    return go(term, frozenset())


def _composition_children(t):
    return (t.f, t.g) if isinstance(t, (Seq, TenTerm)) else ()


def _normalized_composition(t, parts):
    if not parts:
        return _normalize(t)
    if parts[0] is t.f and parts[1] is t.g:
        return t
    return type(t)(*parts)


def _normalize_split(term: LetPair, normalize):
    """Linear commuting conversion and tensor beta, shared by both strategies."""
    pair = normalize(term.pair)
    if isinstance(pair, LetPair):
        # Commuting conversion (linear let-floating):
        #   let (x,y) = (let (a,b) = M in N) in B
        #   -> let (a,b) = M in (let (x,y) = N in B)
        # so a result pair produced under let-shells reaches rule (B) and a
        # continuation node's elimination sees its producer directly. The
        # inner binders are renamed if B mentions them. The shell is
        # recognized on the NORMALIZED pair: an application that reduces to
        # a let-body (a provider call u p whose body destructures) is a
        # shell too, and must float the same way whatever the root -- one
        # pass reaches the normal form, a second pass changes nothing.
        a, b, body_out = pair.x, pair.y, term.body
        fv_body = _free_names(body_out)
        n_inner = pair.body
        if a in fv_body or b in fv_body:
            avoid = _all_names(term)
            if a in fv_body:
                na = _fresh_name(a, avoid)
                n_inner = _rename_bound(n_inner, a, na)
                a = na
            if b in fv_body:
                nb = _fresh_name(b, avoid)
                n_inner = _rename_bound(n_inner, b, nb)
                b = nb
        return normalize(LetPair(a, b, pair.ty_x, pair.ty_y, pair.pair,
                                  LetPair(term.x, term.y, term.ty_x, term.ty_y,
                                          n_inner, body_out)))
    if isinstance(pair, Pair):
        # Tensor beta is simultaneous. A free y in the first value
        # belongs to the enclosing scope, even when the second binder
        # happens to be called y. Keep it out of the second substitution.
        y, body = term.y, term.body
        if y in _free_names(pair.fst):
            y = _fresh_name(y, _all_names(term) | _all_names(pair))
            body = _rename_bound(body, term.y, y)
        body = _substitute(body, term.x, pair.fst)
        return normalize(_substitute(body, y, pair.snd))
    # non-pair result: a legitimate normal form's let — keep it.
    return LetPair(term.x, term.y, term.ty_x, term.ty_y,
                   pair, normalize(term.body))


@node_fact
def _normalize(term: Term) -> Term:
    """The paper's deterministic leftmost-outermost normalizer at the
    compilation seam (root-first: a rule fires at the outermost
    position as soon as its principal subterm is in head form).

      (A) beta_lolli :  Apply(Lam(x, t), e)          → t[e/x]
      (B) beta_tensor:  LetPair(x, y, Pair(v1, v2), n) → n[v1/x][v2/y]

    Rule (A) is UNRESTRICTED: no value premise on e, no closedness
    condition, no occurrence-count guard, and no exemption for
    eta-expanded operations — (λy. y ; s) M contracts to M ; s for
    every well-typed M; linearity is established by typing, not
    rediscovered here. The only lambdas whose applications do not
    contract are the Raw layer's POSITIONAL abstractions, which are a
    different binding discipline (_is_positional_abstraction), not
    nominal lambdas.

    Normal forms deliberately left alone (they are in the paper's
    normal-form grammar): `let (x⊗y) = R in N` with a non-pair result
    R; an applied map with a neutral scrutinee (the distributor–map–
    inverse-distributor spine of a specialized case); neutral variable
    spines.
    """
    if isinstance(term, Apply):
        f = _normalize(term.f)
        if isinstance(f, Lam) and not isinstance(f, PositionalLam):
            # (A): contract at the root with the argument as it stands
            # (leftmost-outermost), then continue normalizing. Dispatch
            # is by CONSTRUCTOR: a PositionalLam is a distinct internal
            # abstraction with the Raw wire-position discipline and is
            # not a rule-(A) redex. The bridge classifies every
            # elaborator-emitted TLam, and the PAX/Source nominality
            # gate certifies sealed emissions contain only nominal,
            # linearly typed lambdas — so every Source-reachable Lam
            # here has its binder. A hand-built Python-API Lam with an
            # unused binder is not a term of the calculus; it falls
            # through to the legacy wire-level path unchanged
            # (DEFERRED internal hardening: reject or reclassify — see
            # PositionalLam. PAX cannot generate this shape.)
            if f.name in _free_names(f.body):
                return _normalize(_substitute(f.body, f.name, term.arg))
        return Apply(f, _normalize(term.arg))
    if isinstance(term, LetPair):
        return _normalize_split(term, _normalize)
    if isinstance(term, (Seq, TenTerm)):
        return fold_nodes(term, _composition_children, _normalized_composition)
    if isinstance(term, Pair):
        return Pair(_normalize(term.fst), _normalize(term.snd))
    if isinstance(term, Lam):
        # type(term) preserves the PositionalLam constructor
        return type(term)(term.name, term.dom, term.cod,
                          _normalize(term.body))
    if isinstance(term, Inverse):
        return Inverse(_normalize(term.body))
    if isinstance(term, RepresentationScope):
        return RepresentationScope(_normalize(term.forward), _normalize(term.body))
    if isinstance(term, CasePar):
        # Preserve the certified case head as one operand.
        return CasePar(term.scrutinee_ty, term.result_ty,
                       Seq(_normalize(term.case.f), _normalize(term.case.g)))
    if isinstance(term, Capture):
        operand = _normalize(term.term)
        if isinstance(operand, Lam) and not isinstance(operand, PositionalLam):
            body = operand.body
            if (isinstance(body, Apply) and isinstance(body.arg, Var)
                    and body.arg.name == operand.name
                    and operand.name not in _free_names(body.f)):
                # A nominal eta wrapper forwards the operand's existing
                # ports unchanged. Resolve it before capture looks for a
                # call to the binder inside a concrete body.
                operand = body.f
        return Capture(term.p, term.q, term.r, operand)
    if isinstance(term, HandleFamily):
        # Operands normalize on their own; no rewrite crosses the node --
        # its composition is the emitter's retained-fragment mechanism.
        return HandleFamily(term.a_tys, term.b_tys, term.k_tys, term.c_ty,
                            tuple(_normalize(u) for u in term.providers),
                            _normalize(term.client))
    if isinstance(term, Case):
        return Case(term.ty_left, term.ty_right,
                    _normalize(term.left), _normalize(term.right))
    if isinstance(term, CaseExpr):
        return CaseExpr(_normalize(term.scrut), term.x, term.y,
                        term.ty_x, term.ty_y,
                        _normalize(term.left), _normalize(term.right))
    if isinstance(term, PlusMap):
        return PlusMap(term.ty_left, term.ty_right,
                       _normalize(term.left), _normalize(term.right))
    if isinstance(term, PhasedPlusMap):
        return PhasedPlusMap(
            term.theta, term.ty_left, term.ty_right,
            _normalize(term.left), _normalize(term.right))
    if isinstance(term, NPlusMap):
        return NPlusMap(term.summand_types,
                        tuple(_normalize(b) for b in term.branches))
    # Structural atoms, gates, variables — heads of normal forms.
    return term


_CS_PLANNED = []          # audit registry: validated CSPlans this compile
_CS_EXECUTED = []         # audit registry: direct Emit-CS certificates
_CS_UNSUPPORTED = []      # tri-state: recognized CS shapes that could not
                          # be planned (must stay EMPTY across the corpus)

_CS_COMPILE_DEPTH = ContextVar("_CS_COMPILE_DEPTH", default=0)
_SMALL_EXP_CHOICES = ContextVar("_SMALL_EXP_CHOICES", default=None)


def _root_scoped_emission(compiler):
    """Reset CS audits and initialize synthesis choices at the outermost call.
    Context-local depth makes exception restoration deterministic.
    """
    @wraps(compiler)
    def scoped(*args, **kwargs):
        depth = _CS_COMPILE_DEPTH.get()
        token = _CS_COMPILE_DEPTH.set(depth + 1)
        exp_token = _SMALL_EXP_CHOICES.set({}) if depth == 0 else None
        try:
            if depth == 0:
                _CS_PLANNED.clear()
                _CS_EXECUTED.clear()
                _CS_UNSUPPORTED.clear()
                _USE_BLOCK_OBSERVED.clear()
            return compiler(*args, **kwargs)
        finally:
            _CS_COMPILE_DEPTH.reset(token)
            if exp_token is not None:
                _SMALL_EXP_CHOICES.reset(exp_token)

    return scoped


class CSUnsupported(TypeCheckError):
    """A CS shape matched but its occurrence authority is inconsistent."""


@dataclass(frozen=True, slots=True)
class CSEndpointTransport:
    """One retained structural leaf in the post-splice endpoint path."""
    leaf: object
    input_frame: Frame
    output_frame: Frame
    logical_iso: tuple
    wire_component: tuple
    code_action: tuple

    def validate(self):
        dom, cod = type_of(self.leaf)
        if (self.input_frame.logical != dom
                or self.output_frame.logical != cod):
            raise ProvenanceError(
                "CS endpoint transport frames do not type its retained leaf")
        dim = semantic_dim(dom)
        if semantic_dim(cod) != dim:
            raise ProvenanceError(
                "CS endpoint transport is not a semantic isomorphism")
        if (len(self.logical_iso) != dim
                or sorted(self.logical_iso) != list(range(dim))):
            raise ProvenanceError(
                "CS endpoint transport logical map is not a permutation")
        width_ = self.input_frame.n_qubits
        if self.output_frame.n_qubits != width_:
            raise ProvenanceError(
                "CS endpoint transport selected frames have different widths")
        if (len(self.wire_component) != width_
                or sorted(self.wire_component) != list(range(width_))):
            raise ProvenanceError(
                "CS endpoint transport wire component is not a permutation")
        expected_iso, expected_wire = _cs_endpoint_atom_signature(
            self.leaf, self.input_frame, self.output_frame)
        expected_action = _cs_endpoint_atom_code_action(
            self.leaf, self.input_frame, self.output_frame, expected_wire)
        if (tuple(self.logical_iso) != tuple(expected_iso)
                or tuple(self.wire_component) != tuple(expected_wire)
                or tuple(self.code_action) != tuple(expected_action)):
            raise ProvenanceError(
                "CS endpoint transport disagrees with its retained leaf")
        from compile.frames import permute_index
        wire_action = tuple(
            permute_index(code, self.wire_component, width_)
            for code in range(1 << width_))
        if tuple(self.code_action) != wire_action:
            raise ProvenanceError(
                "CS endpoint transport requires a non-wire structural action")
        return True


def _cs_endpoint_atom_signature(leaf, fin=None, fout=None):
    """Derive one structural leaf's exact logical and wire permutations."""
    if fin is None or fout is None:
        fin, fout = select_frames(leaf)
    dom, cod = type_of(leaf)
    if semantic_dim(dom) != semantic_dim(cod):
        raise CSUnsupported(
            "Emit-CS structural endpoint is not a semantic isomorphism")
    dim = semantic_dim(dom)
    wire = tuple(range(fin.n_qubits))

    if isinstance(leaf, (Id, WireIdentity)):
        logical = tuple(range(dim))
    elif isinstance(leaf, TwistTen):
        da, db = semantic_dim(leaf.a), semantic_dim(leaf.b)
        logical = tuple(
            j * da + i for i in range(da) for j in range(db))
        wire = tuple(twist_tensor_perm(
            leaf.a, leaf.b).new_to_old)
    elif isinstance(leaf, (AssocTenL, AssocTenR,
                           AssocPlusL, AssocPlusR)):
        logical = tuple(range(dim))
        if isinstance(leaf, AssocTenL):
            wire = tuple(assoc_tensor_L_perm(
                leaf.a, leaf.b, leaf.c).new_to_old)
        elif isinstance(leaf, AssocTenR):
            wire = tuple(assoc_tensor_R_perm(
                leaf.a, leaf.b, leaf.c).new_to_old)
    elif isinstance(leaf, TwistPlus):
        da, db = semantic_dim(leaf.a), semantic_dim(leaf.b)
        logical = (tuple(range(db, db + da))
                   + tuple(range(db)))
        wire = tuple(twist_plus_perm(
            leaf.a, leaf.b).perm.new_to_old)
    elif isinstance(leaf, (DistL, DistR, UndistL, UndistR)):
        from compile.frames import distributor_iso
        logical = tuple(distributor_iso(
            leaf.a, leaf.b, leaf.c, type(leaf).__name__))
        canonical = _distributor_canonical_frames(leaf)
        if canonical is not None:
            perm_fn = {
                DistL: dist_L_perm, DistR: dist_R_perm,
                UndistL: undist_L_perm, UndistR: undist_R_perm,
            }[type(leaf)]
            wire = tuple(perm_fn(
                leaf.a, leaf.b, leaf.c).perm.new_to_old)
    elif isinstance(leaf, TagPerm):
        positions = {code: j for j, code in enumerate(fout.codes)}
        moved = tuple(
            leaf.perm[code] if code < len(leaf.perm) else code
            for code in fin.codes)
        try:
            logical = tuple(positions[code] for code in moved)
        except KeyError as error:
            raise CSUnsupported(
                "Emit-CS TagPerm endpoint leaves the selected code space"
            ) from error
    else:
        raise CSUnsupported(
            f"Emit-CS has no retained transport rule for "
            f"{type(leaf).__name__}")

    if (fin.n_qubits != fout.n_qubits
            or len(wire) != fin.n_qubits):
        raise CSUnsupported(
            "Emit-CS structural endpoint has no single wire component")
    if len(logical) != dim or sorted(logical) != list(range(dim)):
        raise CSUnsupported(
            "Emit-CS structural endpoint logical map is not a permutation")
    return tuple(logical), tuple(wire)


def _cs_endpoint_atom_code_action(leaf, fin, fout, wire):
    """Capture the complete physical basis action selected for one leaf."""
    from compile.frames import permute_index

    n = fin.n_qubits
    size = 1 << n
    if isinstance(leaf, TagPerm):
        action = tuple(
            leaf.perm[code] if code < len(leaf.perm) else code
            for code in range(size))
    else:
        tagged = None
        if isinstance(leaf, TwistPlus):
            tagged = twist_plus_perm(leaf.a, leaf.b)
        elif isinstance(leaf, AssocPlusL):
            tagged = assoc_plus_L_perm(leaf.a, leaf.b, leaf.c)
        elif isinstance(leaf, AssocPlusR):
            tagged = assoc_plus_R_perm(leaf.a, leaf.b, leaf.c)
        elif (isinstance(leaf, (DistL, DistR, UndistL, UndistR))
              and _distributor_canonical_frames(leaf) is not None):
            tagged = {
                DistL: dist_L_perm, DistR: dist_R_perm,
                UndistL: undist_L_perm, UndistR: undist_R_perm,
            }[type(leaf)](leaf.a, leaf.b, leaf.c)

        action = []
        for code in range(size):
            moved = permute_index(code, wire, n)
            if tagged is not None:
                for pos in tagged.tag_flips:
                    moved ^= 1 << (n - 1 - pos)
                if tagged.tag_perm is not None and not tagged.tag_flips:
                    count = len(tagged.tag_perm)
                    tag_bits = (count - 1).bit_length()
                    payload_bits = n - tag_bits
                    tag = moved >> payload_bits
                    if tag < count:
                        payload = moved & ((1 << payload_bits) - 1)
                        moved = (tagged.tag_perm[tag] << payload_bits) | payload
            action.append(moved)
        action = tuple(action)

    if len(action) != size or sorted(action) != list(range(size)):
        raise CSUnsupported(
            "Emit-CS endpoint basis action is not a total permutation")
    logical, _ = _cs_endpoint_atom_signature(leaf, fin, fout)
    if any(action[code] != fout.codes[logical[k]]
           for k, code in enumerate(fin.codes)):
        raise CSUnsupported(
            "Emit-CS endpoint basis action disagrees with selected frames")
    return action


def _capture_cs_endpoint_transports(term):
    """Capture the original structural leaves in deterministic tree order."""
    if term is None:
        return ()
    if isinstance(term, (Seq, TenTerm)):
        return (_capture_cs_endpoint_transports(term.f)
                + _capture_cs_endpoint_transports(term.g))
    fin, fout = select_frames(term)
    logical, wire = _cs_endpoint_atom_signature(term, fin, fout)
    action = _cs_endpoint_atom_code_action(term, fin, fout, wire)
    record = CSEndpointTransport(
        leaf=term, input_frame=fin, output_frame=fout,
        logical_iso=logical, wire_component=wire,
        code_action=action)
    record.validate()
    return (record,)


def _cs_endpoint_path_iso(term, records):
    """Compose retained leaf relabellings through Seq and TenTerm once."""
    records = tuple(records)
    cursor = [0]

    def consume(node):
        if isinstance(node, Seq):
            left = consume(node.f)
            right = consume(node.g)
            if type_of(node.f)[1] != type_of(node.g)[0]:
                raise ProvenanceError(
                    "CS endpoint Seq records do not meet at one type")
            return tuple(right[label] for label in left)
        if isinstance(node, TenTerm):
            left = consume(node.f)
            right = consume(node.g)
            left_in = semantic_dim(type_of(node.f)[0])
            right_in = semantic_dim(type_of(node.g)[0])
            right_out = semantic_dim(type_of(node.g)[1])
            if len(left) != left_in or len(right) != right_in:
                raise ProvenanceError(
                    "CS endpoint tensor records have the wrong dimensions")
            return tuple(
                left[i] * right_out + right[j]
                for i in range(left_in) for j in range(right_in))
        if cursor[0] >= len(records):
            raise ProvenanceError(
                "CS endpoint path has fewer records than structural leaves")
        record = records[cursor[0]]
        cursor[0] += 1
        if not isinstance(record, CSEndpointTransport):
            raise ProvenanceError(
                "CS endpoint path contains a non-transport record")
        if record.leaf is not node:
            raise ProvenanceError(
                "CS endpoint path lost an original structural leaf")
        record.validate()
        return tuple(record.logical_iso)

    if term is None:
        if records:
            raise ProvenanceError(
                "CS endpoint path records transports for an absent tail")
        return ()
    logical = consume(term)
    if cursor[0] != len(records):
        raise ProvenanceError(
            "CS endpoint path has more records than structural leaves")
    dim = semantic_dim(type_of(term)[0])
    if len(logical) != dim or sorted(logical) != list(range(dim)):
        raise ProvenanceError(
            "CS endpoint path does not compose to a logical permutation")
    return tuple(logical)

def _cs_endpoint_path_wire(term, records):
    """Compose the retained leaf wire components in structural tree order."""
    records = tuple(records)
    cursor = [0]

    def consume(node):
        if isinstance(node, Seq):
            left = consume(node.f)
            right = consume(node.g)
            if len(left) != len(right):
                raise ProvenanceError(
                    "CS endpoint Seq wire components have different widths")
            return tuple(left[right[i]] for i in range(len(left)))
        if isinstance(node, TenTerm):
            left = consume(node.f)
            right = consume(node.g)
            return tuple(left) + tuple(len(left) + wire for wire in right)
        if cursor[0] >= len(records):
            raise ProvenanceError(
                "CS endpoint wire path has fewer records than leaves")
        record = records[cursor[0]]
        cursor[0] += 1
        if (not isinstance(record, CSEndpointTransport)
                or record.leaf is not node):
            raise ProvenanceError(
                "CS endpoint wire path lost its retained leaf identity")
        record.validate()
        return tuple(record.wire_component)

    if term is None:
        if records:
            raise ProvenanceError(
                "CS endpoint wire path records an absent tail")
        return ()
    wire = consume(term)
    if cursor[0] != len(records):
        raise ProvenanceError(
            "CS endpoint wire path has more records than leaves")
    if sorted(wire) != list(range(len(wire))):
        raise ProvenanceError(
            "CS endpoint wire path does not compose to a permutation")
    return tuple(wire)


def _cs_block_egress_wires(block):
    """Recover the Block result placement from its retained projections."""
    if not isinstance(block, OpenUseBlockPlan):
        raise ProvenanceError("CS endpoint has no retained open Block plan")
    wires = list(block.tag_wires)
    for branch in block.branches:
        projection = branch.egress_projection
        if projection is None:
            raise ProvenanceError(
                "CS endpoint Block branch has no egress projection")
        for wire in (tuple(projection.label_wires)
                     + tuple(w for w, _bit in projection.padding)):
            if wire not in wires:
                wires.append(wire)
    if len(set(wires)) != len(wires):
        raise ProvenanceError(
            "CS endpoint Block result placement repeats a wire")
    return tuple(wires)


def _cs_reindex_endpoint_rows(rows, logical_iso):
    """Apply the retained endpoint relabelling to rows without moving them."""
    rows = tuple(rows)
    logical_iso = tuple(logical_iso)
    if (len(rows) != len(logical_iso)
            or sorted(logical_iso) != list(range(len(rows)))):
        raise ProvenanceError(
            "CS endpoint row reindex has the wrong logical alphabet")
    out = [None] * len(rows)
    for source_label, target_label in enumerate(logical_iso):
        out[target_label] = rows[source_label]
    out = tuple(out)
    if len(set(rows)) != len(rows) or set(out) != set(rows):
        raise ProvenanceError(
            "CS endpoint row reindex changed the selected physical rows")
    return out


@dataclass(frozen=True, slots=True)
class _CSShape:
    """Pure constructor record for one post-C-str coherent-sharing shape."""
    occurrence: object
    producer: object
    continuation: object
    orientation: str
    shared_side: str
    original_delta: object
    original_map: object
    original_tail: object
    shared_term: object
    scrutinee: object
    branch_terms: tuple
    summands: tuple
    expected_inputs: tuple
    alpha: float = 0.0
    beta: float = 0.0


def _cs_distributor_signature(delta, orientation):
    """Ordered summands and branch inputs derived only from retained delta."""
    if orientation == "R" and isinstance(delta, DistR):
        return (
            (delta.b, delta.c),
            (Ten(delta.a, delta.b), Ten(delta.a, delta.c)))
    if orientation == "L" and isinstance(delta, DistL):
        return (
            (delta.a, delta.b),
            (Ten(delta.a, delta.c), Ten(delta.b, delta.c)))
    raise ProvenanceError(
        "CS distributor constructor and orientation disagree")


@dataclass(frozen=True, slots=True)
class CSContextAuthority:
    """Original occurrence authority consumed by direct Emit-CS."""
    occurrence: object
    occurrence_id: int
    occurrence_cut: object
    delta: object
    orientation: str
    delta_domain: object
    delta_codomain: object
    gamma_bindings: tuple
    delta_bindings: tuple
    omega_bindings: tuple
    occurrence_bindings: tuple
    partition_labels: tuple
    branch_terms: tuple
    shared_term: object
    scrutinee: object
    alpha: float = 0.0
    beta: float = 0.0
    endpoint_transports: tuple = ()
    branch_projections: tuple = ()
    interface_ordering: tuple = ()
    splice_transport: object = None
    # retained values handed into the alternatives: deferred computations
    # on no wire of their own, so not bindings of the premise judgments
    deferred_names: tuple = ()

    @property
    def ordered_summands(self):
        return _cs_distributor_signature(self.delta, self.orientation)[0]

    @property
    def expected_branch_inputs(self):
        return _cs_distributor_signature(self.delta, self.orientation)[1]

    def validate(self, complete=True):
        if self.occurrence is None or self.occurrence_id < 0:
            raise TypeCheckError("CS authority has no occurrence identity")
        if self.occurrence_cut is None:
            raise TypeCheckError("CS authority has no occurrence cut")
        if self.orientation not in ("L", "R"):
            raise TypeCheckError("CS authority has unknown orientation")
        if type_of(self.delta) != (self.delta_domain, self.delta_codomain):
            raise TypeCheckError(
                "CS authority distributor types do not match its occurrence")
        if len(self.gamma_bindings) != 2 or len(self.branch_terms) != 2:
            raise TypeCheckError(
                "CS authority does not record exactly two alternatives")

        groups = (
            ("Gamma1", tuple(self.gamma_bindings[0])),
            ("Gamma2", tuple(self.gamma_bindings[1])),
            ("delta", tuple(self.delta_bindings)),
            ("Omega", tuple(self.omega_bindings)),
        )
        owners = {}
        for label, bindings in groups:
            for binding in bindings:
                owner = binding.owner_id
                if owner in owners:
                    raise ProvenanceError(
                        f"CS authority owner {owner!r} occurs in both "
                        f"{owners[owner]} and {label}")
                owners[owner] = label
        occurrence_owners = tuple(
            binding.owner_id for binding in self.occurrence_bindings)
        if len(set(occurrence_owners)) != len(occurrence_owners):
            raise ProvenanceError(
                "CS authority occurrence context repeats one owner")
        if set(occurrence_owners) != set(owners):
            raise ProvenanceError(
                "CS authority partitions do not exhaust the original "
                "occurrence context")
        by_occurrence = {
            binding.owner_id: binding
            for binding in self.occurrence_bindings
        }
        positions = {
            owner: i for i, owner in enumerate(occurrence_owners)
        }
        for label, bindings in groups:
            order = []
            for binding in bindings:
                original = by_occurrence[binding.owner_id]
                if original is not binding:
                    raise ProvenanceError(
                        f"CS authority {label} does not retain the original "
                        f"TypedBinding object for {binding.name!r}")
                order.append(positions[binding.owner_id])
            if order != sorted(order):
                raise ProvenanceError(
                    f"CS authority reordered {label}: positions {order}")
        labels = tuple(owners[owner] for owner in occurrence_owners)
        if tuple(self.partition_labels) != labels:
            raise ProvenanceError(
                f"CS authority partition order is "
                f"{tuple(self.partition_labels)}, expected {labels}")

        def _signature(bindings):
            return tuple((b.name, b.logical) for b in bindings)

        expected_judgments = (
            ("Gamma1", self.gamma_bindings[0], self.branch_terms[0]),
            ("Gamma2", self.gamma_bindings[1], self.branch_terms[1]),
            ("delta", self.delta_bindings, self.shared_term),
            ("Omega", self.omega_bindings, self.scrutinee),
        )
        def _judgment(premise):
            return tuple(e for e in _ordered_free_vars(premise)
                         if e[0] not in self.deferred_names)
        for label, bindings, premise in expected_judgments:
            expected = _judgment(premise)
            if _signature(bindings) != expected:
                raise ProvenanceError(
                    f"CS authority {label} is {_signature(bindings)}, "
                    f"not the original premise judgment {expected}")
        if _signature(self.occurrence_bindings) != _judgment(self.occurrence):
            raise ProvenanceError(
                "CS authority occurrence bindings are not the original "
                "occurrence judgment")
        shape = _recognize_cs_shape(self.occurrence)
        if (shape is None or shape.original_delta is not self.delta
                or shape.orientation != self.orientation
                or shape.shared_term is not self.shared_term
                or shape.scrutinee is not self.scrutinee
                or any(x is not y for x, y in
                       zip(shape.branch_terms, self.branch_terms))):
            raise ProvenanceError(
                "CS authority does not retain this constructor occurrence's "
                "exact delta/R1/R2/S/T objects")
        if not complete:
            return True
        def _structural_path(term):
            if term is None:
                return ()
            if isinstance(term, (Seq, TenTerm)):
                return (_structural_path(term.f)
                        + _structural_path(term.g))
            return (term,)

        expected_path = _structural_path(shape.original_tail)
        if len(self.endpoint_transports) != len(expected_path):
            raise ProvenanceError(
                "CS authority did not retain the original structural tail "
                "path in order")
        for record, leaf in zip(self.endpoint_transports, expected_path):
            if not isinstance(record, CSEndpointTransport):
                raise ProvenanceError(
                    "CS authority retained a non-transport endpoint record")
            if record.leaf is not leaf:
                raise ProvenanceError(
                    "CS authority did not retain an original endpoint leaf")
            record.validate()
        _cs_endpoint_path_iso(shape.original_tail, self.endpoint_transports)
        if not isinstance(self.splice_transport, CutTransport):
            raise ProvenanceError(
                "CS authority has no distinct classified splice transport")
        if len(self.branch_projections) != 2:
            raise ProvenanceError(
                "CS authority has no two branch projection records")
        for index, projections in enumerate(self.branch_projections):
            if set(projections) != {"ingress", "egress"}:
                raise ProvenanceError(
                    f"CS authority branch {index} has no two-sided j_i")
            for polarity in ("ingress", "egress"):
                projection = projections[polarity]
                if (not isinstance(projection, BranchMainProjection)
                        or projection.branch_index != index
                        or projection.polarity != polarity):
                    raise ProvenanceError(
                        f"CS authority branch {index} {polarity} projection "
                        "is not the exact recorded j_i")
        if self.alpha != shape.alpha or self.beta != shape.beta:
            raise ProvenanceError(
                "CS authority phases disagree with the original map")
        if (len(self.interface_ordering) != 2
                or any(not isinstance(wires, tuple)
                       for wires in self.interface_ordering)):
            raise ProvenanceError(
                "CS authority has no recorded ingress/egress ordering")
        return True




@dataclass(frozen=True)
class _CSPlan:
    """Private validated record of one coherent-sharing derivation
    (the paper's CS-shapes / CS-part / CS-source). Immutable; validated
    before any circuit mutation; kept for audit in _CS_PLANNED."""
    orientation: str                  # "L" | "R"
    original_delta: object            # the ORIGINAL recorded distributor
    original_tail: object             # inverse distributor / tail
    scrutinee: object                 # T — emitted exactly once
    formal_ports: tuple               # ((name, summand_ty), ...)
    normalized_branches: tuple        # M_i = NF_LO(q_i)
    shared_bindings: tuple            # Δ: ordered (name, type)
    authority: object = None             # exact CSContextAuthority, by identity
    occurrence: object = None         # original K object, by identity
    occurrence_id: int = -1           # this compile traversal's visit
    occurrence_cut: object = None     # this occurrence's minted cut
    shared_term: object = None        # S, retained from the original Pair
    branch_terms: tuple = ()          # original (R1, R2), by identity
    gamma_bindings: tuple = ()        # ordered (Gamma1, Gamma2)
    delta_bindings: tuple = ()        # ordered shared TypedBindings
    omega_bindings: tuple = ()        # ordered scrutinee TypedBindings
    branch_transports: tuple = ()     # per-branch binding handoffs
    endpoint_transports: tuple = ()   # retained outer StrPre authority
    alpha: float = 0.0
    beta: float = 0.0
    shared_side: str = ""

    def validate(self):
        if self.orientation not in ("L", "R"):
            raise TypeCheckError("CSPlan: unknown orientation")
        authority = self.authority
        if not isinstance(authority, CSContextAuthority):
            raise TypeCheckError("CSPlan: no retained context authority")
        authority.validate()
        summands = authority.ordered_summands
        if (len(self.formal_ports) != len(summands)
                or len(self.normalized_branches) != len(summands)):
            raise TypeCheckError("CSPlan: ports/branches arity mismatch")
        for (pn, s_ty), want in zip(self.formal_ports, summands):
            if s_ty != want:
                raise TypeCheckError(
                    "CSPlan: formal port type disagrees with the "
                    "original distributor's summand")
        names = [pn for pn, _ in self.formal_ports]
        if len(set(names)) != len(names):
            raise TypeCheckError("CSPlan: formal ports are not distinct")
        for pn, _ in self.formal_ports:
            for n, _ty in self.shared_bindings:
                if n == pn:
                    raise TypeCheckError(
                        "CSPlan: a formal port aliases a shared binding")
        if self.occurrence is None or self.occurrence_id < 0:
            raise TypeCheckError("CSPlan: no original occurrence identity")
        if self.occurrence_cut is None:
            raise TypeCheckError("CSPlan: no original occurrence cut")
        if self.shared_side not in ("left", "right"):
            raise TypeCheckError("CSPlan: unknown shared side")
        if len(self.branch_terms) != 2:
            raise TypeCheckError("CSPlan: expected exactly two branch terms")
        if len(self.gamma_bindings) != 2:
            raise TypeCheckError("CSPlan: expected Gamma1 and Gamma2")

        def _same_objects(left, right):
            return (len(left) == len(right)
                    and all(x is y for x, y in zip(left, right)))

        if (self.occurrence is not authority.occurrence
                or self.occurrence_id != authority.occurrence_id
                or self.occurrence_cut != authority.occurrence_cut):
            raise ProvenanceError(
                "CSPlan: occurrence identity disagrees with its authority")
        if (self.original_delta is not authority.delta
                or self.orientation != authority.orientation):
            raise ProvenanceError(
                "CSPlan: distributor identity disagrees with its authority")
        if (self.shared_term is not authority.shared_term
                or self.scrutinee is not authority.scrutinee
                or not _same_objects(self.branch_terms,
                                     authority.branch_terms)):
            raise ProvenanceError(
                "CSPlan: S, T, or branch identities disagree with authority")
        if (not _same_objects(self.gamma_bindings[0],
                              authority.gamma_bindings[0])
                or not _same_objects(self.gamma_bindings[1],
                                     authority.gamma_bindings[1])
                or not _same_objects(self.delta_bindings,
                                     authority.delta_bindings)
                or not _same_objects(self.omega_bindings,
                                     authority.omega_bindings)):
            raise ProvenanceError(
                "CSPlan: context bindings are not its authority's objects")
        if tuple(self.shared_bindings) != tuple(
                (b.name, b.logical) for b in authority.delta_bindings):
            raise ProvenanceError(
                "CSPlan: shared bindings disagree with retained delta")
        if not _same_objects(
                self.endpoint_transports, authority.endpoint_transports):
            raise ProvenanceError(
                "CSPlan: endpoint transports are not its authority's objects")
        if (self.alpha != authority.alpha or self.beta != authority.beta):
            raise ProvenanceError(
                "CSPlan: static phases disagree with its authority")
        groups = (
            ("Gamma1", tuple(self.gamma_bindings[0])),
            ("Gamma2", tuple(self.gamma_bindings[1])),
            ("delta", tuple(self.delta_bindings)),
            ("Omega", tuple(self.omega_bindings)),
        )
        owners = {}
        for label, bindings in groups:
            for binding in bindings:
                owner = getattr(binding, "owner_id", None)
                intro = getattr(binding, "intro_cut", None)
                if owner is None or intro is None:
                    raise TypeCheckError(
                        f"CSPlan: {label} contains an untyped binding record")
                if owner in owners:
                    raise TypeCheckError(
                        f"CSPlan: owner {owner!r} occurs in both "
                        f"{owners[owner]} and {label}")
                owners[owner] = label
        return True


@dataclass(frozen=True, slots=True)
class CSFrameAuthority:
    """Gate-free Frame_{delta,K} from the classified CS splice."""
    source_boundary: object
    framed_boundary: object
    delta: object
    tail: object
    structural_path: tuple
    interface_ordering: tuple
    input_frame: object
    output_frame: object
    gate_count: int

    def validate(self):
        if self.source_boundary is None or self.framed_boundary is None:
            raise ProvenanceError("CS Frame has no source/framed boundary")
        if self.gate_count != 0:
            raise ProvenanceError("CS Frame emitted a gate")
        if len(self.interface_ordering) != 2:
            raise ProvenanceError(
                "CS Frame has no ingress/egress interface ordering")
        ingress_order, egress_order = map(tuple, self.interface_ordering)
        if tuple(self.framed_boundary.ingress.support(
                "CS Frame ingress: ")) != ingress_order:
            raise ProvenanceError(
                "CS Frame ingress disagrees with its retained ordering")
        if tuple(self.framed_boundary.egress.support(
                "CS Frame egress: ")) != egress_order:
            raise ProvenanceError(
                "CS Frame egress disagrees with its retained ordering")
        if not set(self.source_boundary.ingress.codes) <= set(
                self.framed_boundary.ingress.codes):
            raise ProvenanceError("CS Frame lost a post-splice ingress row")
        if not set(self.framed_boundary.egress.codes) <= set(
                self.source_boundary.egress.codes):
            raise ProvenanceError("CS Frame selected a non-splice egress row")
        if (tuple(self.framed_boundary.ingress.codes)
                != tuple(self.input_frame.codes)
                or tuple(self.framed_boundary.egress.codes)
                != tuple(self.output_frame.codes)):
            raise ProvenanceError(
                "CS Frame boundary disagrees with its retained frames")
        if (self.framed_boundary.ingress.n_qubits
                != self.input_frame.n_qubits
                or self.framed_boundary.egress.n_qubits
                != self.output_frame.n_qubits):
            raise ProvenanceError(
                "CS Frame boundary and retained frames have different widths")
        return True


@dataclass(frozen=True, slots=True)
class CSExecutionEvent:
    """One operation actually completed during a direct Emit-CS call."""
    operation: str
    subject: object
    branch_index: object
    detail: object
    gate_count: int


def _cs_execution_trace_counts(events):
    counts = {
        "m1_emissions": 0, "m2_emissions": 0,
        "scrutinee_emissions": 0, "complete_count": 0,
        "block_cs_count": 0, "classified_splice_count": 0,
        "frame_count": 0, "frame_gate_count": 0,
        "synthetic_delta_count": 0, "synthetic_map_count": 0,
        "generic_tail_count": 0,
    }
    simple = {
        "T": "scrutinee_emissions",
        "Block": "block_cs_count",
        "Splice": "classified_splice_count",
        "Frame": "frame_count",
        "synthetic_delta": "synthetic_delta_count",
        "synthetic_map": "synthetic_map_count",
        "generic_tail": "generic_tail_count",
    }
    for event in events:
        if not isinstance(event, CSExecutionEvent):
            raise ProvenanceError("Emit-CS trace contains a non-event")
        if event.subject is None or event.gate_count < 0:
            raise ProvenanceError("Emit-CS trace contains invalid evidence")
        if event.operation in ("M", "Complete"):
            if event.branch_index not in (0, 1):
                raise ProvenanceError(
                    "Emit-CS branch event has invalid index")
            key = (("m1_emissions", "m2_emissions")[event.branch_index]
                   if event.operation == "M" else "complete_count")
        else:
            if event.branch_index is not None or event.operation not in simple:
                raise ProvenanceError(
                    "Emit-CS trace has unknown operation")
            key = simple[event.operation]
        if event.operation != "Frame" and event.gate_count:
            raise ProvenanceError(
                "non-Frame CS trace event records gates")
        counts[key] += 1
        if event.operation == "Frame":
            counts["frame_gate_count"] += event.gate_count
    return counts
@dataclass(frozen=True, slots=True)
class CSExecutionCertificate:
    """Immutable proof that one recognized K used direct Emit-CS."""
    occurrence: object
    occurrence_id: int
    occurrence_cut: object
    plan: _CSPlan
    authority: object
    branch_artifacts: tuple
    scrutinee_artifact: object
    branch_parameters: tuple
    completed_branches: tuple
    block_plan: object
    splice_boundary: object
    splice_ingress_face: object
    splice_egress_face: object
    framed_boundary: object
    frame_authority: CSFrameAuthority
    execution_trace: tuple
    m1_emissions: int
    m2_emissions: int
    scrutinee_emissions: int
    complete_count: int
    block_cs_count: int
    classified_splice_count: int
    frame_count: int
    frame_gate_count: int
    synthetic_delta_count: int
    synthetic_map_count: int
    generic_tail_count: int
    static_phases: tuple             # ((tag, half-turns), ...) exactly once

    @property
    def context_owners(self):
        return (
            tuple(b.owner_id for b in self.plan.gamma_bindings[0]),
            tuple(b.owner_id for b in self.plan.gamma_bindings[1]),
            tuple(b.owner_id for b in self.plan.delta_bindings),
            tuple(b.owner_id for b in self.plan.omega_bindings),
        )

    def validate(self):
        if self.authority is not self.plan.authority:
            raise ProvenanceError(
                "Emit-CS certificate did not retain its plan's authority")
        self.authority.validate()
        self.plan.validate()
        observed_counts = _cs_execution_trace_counts(self.execution_trace)
        claimed_counts = {
            name: getattr(self, name) for name in observed_counts}
        if claimed_counts != observed_counts:
            raise ProvenanceError("Emit-CS counts disagree with its trace")
        authority = self.authority
        if (self.occurrence is not authority.occurrence
                or self.occurrence_id != authority.occurrence_id
                or self.occurrence_cut != authority.occurrence_cut):
            raise ProvenanceError(
                "Emit-CS certificate occurrence disagrees with authority")
        if (self.plan.original_delta is not authority.delta
                or self.plan.orientation != authority.orientation
                or self.plan.shared_term is not authority.shared_term
                or self.plan.scrutinee is not authority.scrutinee
                or any(x is not y for x, y in
                       zip(self.plan.branch_terms, authority.branch_terms))):
            raise ProvenanceError(
                "Emit-CS certificate lost original delta/R/S/T identity")
        if self.occurrence is not self.plan.occurrence:
            raise ProvenanceError(
                "Emit-CS certificate does not consume its plan's occurrence")
        if (self.occurrence_id != self.plan.occurrence_id
                or self.occurrence_cut != self.plan.occurrence_cut):
            raise ProvenanceError(
                "Emit-CS certificate does not consume its plan's visit/cut")
        frame_authority = self.frame_authority
        frame_authority.validate()
        if (frame_authority.source_boundary is not self.splice_boundary
                or frame_authority.framed_boundary is not
                   self.framed_boundary):
            raise ProvenanceError(
                "Emit-CS Frame does not retain this certificate's splice")
        if (frame_authority.delta is not authority.delta
                or frame_authority.tail is not self.plan.original_tail):
            raise ProvenanceError(
                "Emit-CS Frame lost the original delta/tail authority")
        if (len(frame_authority.structural_path)
                != len(authority.endpoint_transports)
                or len(self.plan.endpoint_transports)
                != len(authority.endpoint_transports)
                or any(x is not y for x, y in zip(
                    frame_authority.structural_path,
                    authority.endpoint_transports))
                or any(x is not y for x, y in zip(
                    self.plan.endpoint_transports,
                    authority.endpoint_transports))):
            raise ProvenanceError(
                "Emit-CS Frame reordered its structural endpoint path")
        if (tuple(map(tuple, frame_authority.interface_ordering))
                != tuple(map(tuple, authority.interface_ordering))):
            raise ProvenanceError(
                "Emit-CS Frame does not use the retained interface order")
        occurrence_dom, occurrence_cod = type_of(self.occurrence)
        if (frame_authority.input_frame.logical != occurrence_dom
                or frame_authority.output_frame.logical != occurrence_cod):
            raise ProvenanceError(
                "Emit-CS Frame does not present K's original judgment")
        if (not isinstance(self.block_plan, OpenUseBlockPlan)
                or not self.block_plan.independent_polarities):
            raise ProvenanceError("Emit-CS did not retain one Block^cs")
        self.block_plan.validate()
        if len(self.branch_artifacts) != 2:
            raise ProvenanceError("Emit-CS did not retain two M artifacts")
        if len(self.completed_branches) != 2:
            raise ProvenanceError("Emit-CS did not retain two completions")
        if len(self.branch_parameters) != 2:
            raise ProvenanceError("Emit-CS did not retain two formal inputs")
        if self.branch_artifacts[0] is self.branch_artifacts[1]:
            raise ProvenanceError("Emit-CS reused one artifact as both M_i")
        if any(artifact.term is not normalized for artifact, normalized in
               zip(self.branch_artifacts, self.plan.normalized_branches)):
            raise ProvenanceError(
                "Emit-CS M artifacts do not retain the exact normalized q_i")
        for index, (parameter, formal, expected, normalized, artifact) in \
                enumerate(zip(
                    self.branch_parameters, self.plan.formal_ports,
                    authority.ordered_summands,
                    self.plan.normalized_branches, self.branch_artifacts)):
            context = (tuple(authority.gamma_bindings[index])
                       + tuple(authority.delta_bindings))
            free = tuple(_ordered_free_vars(normalized))
            if (not isinstance(parameter, BranchParameter)
                    or artifact.parameter is not parameter
                    or formal[1] != expected
                    or parameter.logical != expected
                    or tuple(parameter.codes)
                       != tuple(canonical_frame(expected).codes)
                    or tuple(parameter.ingress_placement)
                       != tuple(range(width(expected)))
                    or parameter.register_width
                       != artifact.circuit.n_qubits):
                raise ProvenanceError(
                    f"Emit-CS branch {index} formal input is not its "
                    "distributor-derived summand on the main port")
            formal_occurrences = tuple(
                entry for entry in free if entry[0] == formal[0])
            context_judgment = tuple(
                entry for entry in free if entry[0] != formal[0])
            expected_context = {
                binding.name: binding.logical for binding in context}
            if (formal_occurrences != (formal,)
                    or len(context_judgment) != len(context)
                    or dict(context_judgment) != expected_context
                    or any(binding.name == formal[0] for binding in context)
                    or parameter.owner_id in
                       {binding.owner_id for binding in context}):
                raise ProvenanceError(
                    f"Emit-CS branch {index} formal input became context")

        branch_cuts = tuple(a.cut_id for a in self.branch_artifacts)
        if len(set(branch_cuts)) != 2 or self.occurrence_cut in branch_cuts:
            raise ProvenanceError(
                "Emit-CS M artifacts do not have distinct branch cuts")
        if tuple((b.index, b.tag_value)
                 for b in self.completed_branches) != ((0, 0), (1, 1)):
            raise ProvenanceError(
                "Emit-CS completions do not retain branch/tag order")
        for completed, artifact in zip(
                self.completed_branches, self.branch_artifacts):
            if completed.artifact is not artifact:
                raise ProvenanceError(
                    "Emit-CS completion does not retain its M artifact")
        if (len(self.block_plan.branches) != 2
                or any(x is not y for x, y in zip(
                    self.block_plan.branches, self.completed_branches))):
            raise ProvenanceError(
                "Emit-CS Block does not retain the two completions")
        if (getattr(self.scrutinee_artifact, "term", None)
                is not self.plan.scrutinee):
            raise ProvenanceError(
                "Emit-CS did not retain the one emitted T occurrence")
        g1 = tuple(b.owner_id for b in self.plan.gamma_bindings[0])
        g2 = tuple(b.owner_id for b in self.plan.gamma_bindings[1])
        delta = tuple(b.owner_id for b in self.plan.delta_bindings)
        omega = tuple(b.owner_id for b in self.plan.omega_bindings)
        b1, b2 = self.completed_branches
        if (set(b1.uses) != set(g1 + delta)
                or len(b1.uses) != len(g1 + delta)
                or tuple(b.owner_id for b in b1.inactive) != g2
                or b1.inactive_before):
            raise ProvenanceError(
                "Emit-CS branch 1 is not Complete(M1 | Gamma2)")
        if (set(b2.uses) != set(g2 + delta)
                or len(b2.uses) != len(g2 + delta)
                or tuple(b.owner_id for b in b2.inactive) != g1
                or not b2.inactive_before):
            raise ProvenanceError(
                "Emit-CS branch 2 is not Complete(Gamma1 | M2)")
        inactive = tuple(b.owner_id for branch in (b1, b2)
                         for b in branch.inactive)
        if set(delta + omega) & set(inactive):
            raise ProvenanceError(
                "Emit-CS made delta or Omega inactive in a completion")
        if set(omega) & (set(b1.uses) | set(b2.uses)):
            raise ProvenanceError(
                "Emit-CS handed an Omega resource to an M branch")
        expected_used_records = (
            tuple(authority.gamma_bindings[0])
            + tuple(authority.delta_bindings),
            tuple(authority.gamma_bindings[1])
            + tuple(authority.delta_bindings))
        expected_inactive_records = (
            tuple(authority.gamma_bindings[1]),
            tuple(authority.gamma_bindings[0]))
        if len(self.plan.branch_transports) != 2:
            raise ProvenanceError(
                "Emit-CS plan does not retain two branch handoffs")
        for index, (branch, artifact, used_records, inactive_records) in \
                enumerate(zip(self.completed_branches,
                              self.branch_artifacts,
                              expected_used_records,
                              expected_inactive_records)):
            if (len(branch.used_bindings) != len(used_records)
                    or any(x is not y for x, y in
                           zip(branch.used_bindings, used_records))):
                raise ProvenanceError(
                    f"Emit-CS branch {index} reordered or reminted its "
                    "Gamma_i/delta bindings")
            if (len(branch.inactive) != len(inactive_records)
                    or any(x is not y for x, y in
                           zip(branch.inactive, inactive_records))):
                raise ProvenanceError(
                    f"Emit-CS branch {index} reordered or reminted the "
                    "opposite Gamma completion")
            if branch.binding_transport is not \
                    self.plan.branch_transports[index]:
                raise ProvenanceError(
                    f"Emit-CS branch {index} does not retain its exact "
                    "binding-transport tuple")
            if len(branch.binding_transport) != len(used_records):
                raise ProvenanceError(
                    f"Emit-CS branch {index} has the wrong handoff count")
            typed_items = tuple(artifact.typed_inputs)
            typed_inputs = dict(typed_items)
            expected_names = {binding.name for binding in used_records}
            if (len(typed_items) != len(used_records)
                    or set(typed_inputs) != expected_names):
                raise ProvenanceError(
                    f"Emit-CS branch {index} did not retain its actual "
                    "Gamma_i/delta typed inputs")
            for binding, handoff in zip(
                    used_records, branch.binding_transport):
                if handoff.owner_id != binding.owner_id:
                    raise ProvenanceError(
                        f"Emit-CS branch {index} reordered a binding handoff")
                view = typed_inputs[binding.name]
                if (not isinstance(view, TypedBinding)
                        or view.name != binding.name
                        or view.logical != binding.logical
                        or tuple(view.wires) != tuple(handoff.local_wires)
                        or view.owner_id != binding.owner_id
                        or view.intro_cut != binding.intro_cut
                        or not same_ordered_codes(view.codes, binding.codes)):
                    raise ProvenanceError(
                        f"Emit-CS branch {index} reminted a typed input "
                        f"for {binding.name!r}")
                handoff.check_transport(
                    branch.local_to_ambient,
                    f"Emit-CS certificate branch {index}: ")
            root_items = tuple(artifact.port_roots)
            roots = dict(root_items)
            expected_root_keys = {
                ("payload", "ingress"), ("payload", "egress")}
            expected_root_keys.update(
                ("fibre", binding.owner_id) for binding in used_records)
            if (len(root_items) != len(expected_root_keys)
                    or set(roots) != expected_root_keys
                    or any(
                        roots[("fibre", binding.owner_id)]
                        != binding.owner_id for binding in used_records)):
                raise ProvenanceError(
                    f"Emit-CS branch {index} did not retain its actual "
                    "payload/fibre roots")
            projections = authority.branch_projections[index]
            for polarity in ("ingress", "egress"):
                record = projections[polarity]
                chart = getattr(artifact.selected_boundary, polarity)
                raw = record.projection
                if (record.source_boundary is not artifact.selected_boundary
                        or record.roles.cut_id != artifact.cut_id
                        or raw.port.origin_cut != artifact.cut_id
                        or roots[("payload", polarity)]
                           != record.roles.payload[0]):
                    raise ProvenanceError(
                        f"Emit-CS branch {index} {polarity} projection "
                        "lost its artifact/cut provenance")
                if (tuple(record.roles.fibre)
                        != tuple(b.owner_id for b in used_records)
                        or len(record.roles.payload) != 1):
                    raise ProvenanceError(
                        f"Emit-CS branch {index} {polarity} projection "
                        "reordered its context roles")
                if polarity == "ingress":
                    parameter = self.branch_parameters[index]
                    if (tuple(raw.alphabet) != tuple(parameter.codes)
                            or tuple(raw.label_wires)
                               != tuple(parameter.ingress_placement)
                            or raw.port.root != record.roles.payload[0]):
                        raise ProvenanceError(
                            f"Emit-CS branch {index} formal input is not "
                            "the recorded branch-main/payload port")

                raw.check_rows(
                    chart, f"Emit-CS certificate branch {index} "
                           f"{polarity}: ")
                completed_projection = getattr(
                    branch, f"{polarity}_projection")
                completed_chart = getattr(branch, polarity)
                if (completed_projection is None
                        or completed_projection.port is not raw.port
                        or tuple(completed_projection.alphabet)
                           != tuple(raw.alphabet)
                        or tuple(completed_projection.presenters)
                           != tuple(raw.presenters)):
                    raise ProvenanceError(
                        f"Emit-CS branch {index} {polarity} completion "
                        "does not transport its exact j_i")
                completed_projection.check_rows(
                    completed_chart,
                    f"Emit-CS certificate completed branch {index} "
                    f"{polarity}: ")
        inactive = tuple(b.owner_id for branch in (b1, b2)
                         for b in branch.inactive)
        if set(delta + omega) & set(inactive):
            raise ProvenanceError(
                "Emit-CS made delta or Omega inactive in a completion")
        if set(omega) & (set(b1.uses) | set(b2.uses)):
            raise ProvenanceError(
                "Emit-CS handed an Omega resource to an M branch")
        n_frame = self.framed_boundary.ingress.n_qubits
        occurrence_bindings = tuple(authority.occurrence_bindings)
        if occurrence_bindings:
            expected_input_codes = completed_embedding(
                Frame(logical=Unit(), n_qubits=n_frame, codes=(0,),
                      label="Emit-CS certificate retained unit"),
                occurrence_bindings)
            input_wires = tuple(
                wire for binding in occurrence_bindings
                for wire in binding.wires)
        else:
            if (self.framed_boundary.ingress is not
                    self.splice_boundary.ingress):
                raise ProvenanceError(
                    "Emit-CS closed Frame did not retain splice ingress")
            expected_input_codes = tuple(self.splice_boundary.ingress.codes)
            input_wires = tuple(self.splice_boundary.ingress.support(
                "Emit-CS certificate closed ingress: "))
        if tuple(self.framed_boundary.ingress.codes) != expected_input_codes:
            raise ProvenanceError(
                "Emit-CS Frame ingress is not its exact retained source")
        output_wires = tuple(authority.interface_ordering[1])
        if tuple(authority.interface_ordering[0]) != input_wires:
            raise ProvenanceError(
                "Emit-CS Frame ingress reordered the occurrence bindings")
        ingress_route = self.framed_boundary.ingress.route
        if occurrence_bindings:
            if (ingress_route is None
                    or len(ingress_route.parts)
                       != len(occurrence_bindings)):
                raise ProvenanceError(
                    "Emit-CS Frame ingress lost its typed binding factors")
            binding_rows = zip(
                ingress_route.parts, ingress_route.placements,
                occurrence_bindings)
        else:
            binding_rows = ()
        for factor, placement, binding in binding_rows:
            if (factor.owner != binding.owner_id
                    or factor.logical != binding.logical
                    or not same_ordered_codes(factor.codes, binding.codes)
                    or tuple(placement) != tuple(binding.wires)
                    or factor.source is None
                    or len(factor.source.refs) != 1
                    or factor.source.sole.reaches(
                        "Emit-CS Frame certificate: ")
                       != binding.owner_id):
                raise ProvenanceError(
                    f"Emit-CS Frame ingress reminted or reordered "
                    f"{binding.name!r}")
        block_output_wires = _cs_block_egress_wires(self.block_plan)
        block_output_alphabet = antecedent_main_alphabet(
            self.block_plan, block_output_wires, "egress",
            "Emit-CS certificate egress: ")
        endpoint_iso = (
            tuple(range(len(block_output_alphabet)))
            if self.plan.original_tail is None
            else _cs_endpoint_path_iso(
                self.plan.original_tail, self.plan.endpoint_transports))
        endpoint_wire = (
            tuple(range(len(block_output_wires)))
            if self.plan.original_tail is None
            else _cs_endpoint_path_wire(
                self.plan.original_tail, self.plan.endpoint_transports))
        permuted_output_wires = (
            tuple(block_output_wires[wire] for wire in endpoint_wire)
            if len(endpoint_wire) == len(block_output_wires) else None)
        if output_wires == permuted_output_wires:
            from compile.frames import permute_index
            wire_output_alphabet = tuple(
                permute_index(code, endpoint_wire, len(block_output_wires))
                for code in block_output_alphabet)
        elif output_wires == block_output_wires:
            wire_output_alphabet = tuple(block_output_alphabet)
        else:
            raise ProvenanceError(
                "Emit-CS Frame egress lost its endpoint wire transport")
        output_alphabet = _cs_reindex_endpoint_rows(
            wire_output_alphabet, endpoint_iso)
        expected_output_codes = tuple(
            scatter_code(code, output_wires, n_frame)
            for code in output_alphabet)
        if tuple(self.framed_boundary.egress.codes) \
                != expected_output_codes:
            raise ProvenanceError(
                "Emit-CS Frame egress is not the transported Block result")
        egress_route = self.framed_boundary.egress.route
        if egress_route is None or len(egress_route.parts) != 1:
            raise ProvenanceError(
                "Emit-CS Frame egress lost its one result factor")
        result_factor = egress_route.parts[0]
        if (result_factor.logical != occurrence_cod
                or tuple(result_factor.codes) != tuple(output_alphabet)
                or tuple(egress_route.placements[0]) != output_wires):
            raise ProvenanceError(
                "Emit-CS Frame egress reordered or retyped K's result")
        splice_route = self.splice_boundary.ingress.route
        if (not isinstance(splice_route, JoinRoute)
                or splice_route.transport is not authority.splice_transport):
            raise ProvenanceError(
                "Emit-CS splice does not retain its classified transport")
        t_face = self.scrutinee_artifact.egress_face
        producer_face = splice_route.producer_face
        if (t_face is None or producer_face is None
                or producer_face.cut_id
                   != self.scrutinee_artifact.cut_id
                or not same_ordered_codes(producer_face.codes, t_face.codes)
                or tuple(producer_face.labels) != tuple(t_face.labels)
                or tuple(producer_face.alphabet) != tuple(t_face.alphabet)
                or tuple(producer_face.interface_wires)
                   != tuple(t_face.interface_wires)):
            raise ProvenanceError(
                "Emit-CS classified splice is not sourced by the one T "
                "artifact")
        if (frame_authority.gate_count != self.frame_gate_count
                or self.frame_gate_count != 0):
            raise ProvenanceError("Emit-CS Frame is not gate-free")
        expected_phases = ((0, self.plan.alpha / _math.pi),
                           (1, self.plan.beta / _math.pi))
        if tuple(self.static_phases) != expected_phases:
            raise ProvenanceError(
                "Emit-CS did not apply alpha/beta once in half-turn units")
        counts = tuple(observed_counts[name] for name in (
            "m1_emissions", "m2_emissions", "scrutinee_emissions",
            "block_cs_count", "classified_splice_count", "frame_count"))
        if counts != (1, 1, 1, 1, 1, 1) or self.complete_count != 2:
            raise ProvenanceError(f"Emit-CS execution counts are {counts}")
        _validate_cs_execution_trace(self)
        if (self.frame_gate_count or self.synthetic_delta_count
                or self.synthetic_map_count or self.generic_tail_count):
            raise ProvenanceError(
                "Emit-CS used an obsolete executable path")
        return True


def _validate_cs_execution_trace(certificate):
    events = tuple(certificate.execution_trace)

    def one(operation, branch_index=None):
        matches = [(position, event)
                   for position, event in enumerate(events)
                   if event.operation == operation
                   and event.branch_index == branch_index]
        if len(matches) != 1:
            raise ProvenanceError(
                f"Emit-CS trace has {len(matches)} {operation} events")
        return matches[0]

    t_pos, t_event = one("T")
    m_events = (one("M", 0), one("M", 1))
    complete_events = (one("Complete", 0), one("Complete", 1))
    block_pos, block_event = one("Block")
    splice_pos, splice_event = one("Splice")
    frame_pos, frame_event = one("Frame")
    for index, ((m_pos, m_event), (complete_pos, complete_event)) in \
            enumerate(zip(m_events, complete_events)):
        detail = m_event.detail
        if (m_event.subject is not certificate.branch_artifacts[index]
                or not isinstance(detail, tuple) or len(detail) != 2
                or detail[0] is not certificate.plan.normalized_branches[index]
                or detail[1] is not certificate.branch_parameters[index]
                or complete_event.subject is not
                   certificate.completed_branches[index]
                or complete_event.detail is not None):
            raise ProvenanceError(
                f"Emit-CS trace lost M{index + 1}/Complete identity")
        if not m_pos < complete_pos < block_pos:
            raise ProvenanceError(
                f"Emit-CS trace reordered M{index + 1}/Complete/Block")
    if (t_event.subject is not certificate.scrutinee_artifact
            or t_event.detail is not certificate.plan.scrutinee):
        raise ProvenanceError("Emit-CS trace lost T identity")
    if (block_event.subject is not certificate.block_plan
            or block_event.detail is not None):
        raise ProvenanceError("Emit-CS trace lost Block identity")
    splice_detail = splice_event.detail
    if (splice_event.subject is not certificate.splice_boundary
            or not isinstance(splice_detail, tuple)
            or len(splice_detail) != 3
            or splice_detail[0] is not certificate.authority.splice_transport
            or splice_detail[1] is not certificate.splice_ingress_face
            or splice_detail[2] is not certificate.splice_egress_face):
        raise ProvenanceError("Emit-CS trace lost Splice identity")
    if (frame_event.subject is not certificate.frame_authority
            or frame_event.detail is not certificate.framed_boundary
            or frame_event.gate_count != certificate.frame_gate_count):
        raise ProvenanceError("Emit-CS trace lost Frame evidence")
    if not (block_pos < splice_pos < frame_pos and t_pos < splice_pos):
        raise ProvenanceError("Emit-CS trace violates execution dependencies")
    return True


def _terms_equal_shape(a, b):
    if a is b:
        return True
    if a is None or b is None:
        return False
    if type(a) is not type(b):
        return False
    if isinstance(a, Var):
        return a.name == b.name
    if isinstance(a, Pair):
        return (_terms_equal_shape(a.fst, b.fst)
                and _terms_equal_shape(a.snd, b.snd))
    return a == b


def _face_over_factor_ids(chart, factor_ids, cut, pol, where=""):
    """A CutFace naming exactly `factor_ids`, in that order, over
    `chart.route` -- the transported presentation of a body's result
    port after TenPack/tensor_splice re-addressed (but did not rename)
    its factors. Codes/placement come from the composite chart's own
    recorded factors; identities are RETAINED, never rediscovered."""
    r = chart.route
    if r is None:
        return None
    by_id = {f.factor_id: (i, f) for i, f in enumerate(r.parts)}
    if any(fid not in by_id for fid in factor_ids):
        return None
    ordered = [by_id[fid] for fid in factor_ids]
    # joint codes, first named factor most significant (the convention
    # CutFace.check_against validates a multi-factor face by)
    codes = concat_codes((f.codes, f.n_qubits) for _, f in ordered)
    labels, fibres = identity_projection(codes)
    place = []
    for _i, _f in ordered:
        place.extend(r.placements[_i] if r.placements else ())
    single = ordered[0][1] if len(ordered) == 1 else None
    return CutFace(
        factor_ids=tuple(factor_ids), polarity=pol, cut_id=cut,
        origin_cut=cut, codes=codes, placement=tuple(place),
        labels=labels, n_labels=code_count(codes),
        alphabet=codes, interface_wires=tuple(place),
        fibre_sizes=fibres,
        role=(single.role if single is not None else ""),
        logical=(single.logical if single is not None else None),
        whole_chart=False)

def _recognize_cs_shape(term):
    """Recognize the canonical post-C-str coherent-sharing constructor.

    This is deliberately pure and tri-state: a genuine constructor/type
    near-miss returns None; once this record exists, later failure is
    CSUnsupported and may never fall back to generic Seq compilation.
    """
    if not isinstance(term, Seq) or not isinstance(term.f, Pair):
        return None
    producer, continuation = term.f, term.g
    if not (isinstance(continuation, Seq)
            and isinstance(continuation.f, (DistL, DistR))):
        return None
    delta, rest = continuation.f, continuation.g
    map_types = (PlusMap, PhasedPlusMap)
    if isinstance(rest, Seq) and isinstance(rest.f, map_types):
        original_map, tail = rest.f, rest.g
    elif isinstance(rest, map_types):
        original_map, tail = rest, None
    else:
        return None

    if isinstance(delta, DistR):
        orientation = "R"
        shared_side = "left"
        shared_term, scrutinee = producer.fst, producer.snd
    else:
        orientation = "L"
        shared_side = "right"
        scrutinee, shared_term = producer.fst, producer.snd
    summands, expected = _cs_distributor_signature(delta, orientation)

    if (original_map.ty_left != expected[0]
            or original_map.ty_right != expected[1]):
        return None
    if isinstance(original_map, PhasedPlusMap):
        # The constructor records theta on the left and no right phase.
        alpha = float(original_map.theta)
        beta = 0.0
    else:
        alpha = beta = 0.0
    return _CSShape(
        occurrence=term,
        producer=producer,
        continuation=continuation,
        orientation=orientation,
        shared_side=shared_side,
        original_delta=delta,
        original_map=original_map,
        original_tail=tail,
        shared_term=shared_term,
        scrutinee=scrutinee,
        branch_terms=(original_map.left, original_map.right),
        summands=summands,
        expected_inputs=expected,
        alpha=alpha,
        beta=beta)


def _coherent_sharing_or_endpoint(term: Term) -> Term:
    """Emitter preparation for two Source-reachable normal forms, applied
    after normalization. Neither is a source rewrite, and neither
    consults register width, semantic dimension, wire placement, gates
    or matrices — recognition is from the TERM and its TYPING.

    1. COHERENT SHARING (the paper's CS-shapes / CS-part / CS-source and
       reference-emitter rule Emit-CS). Source case elaboration puts
       every higher-order distributor inside the canonical sandwich

           distributor ; ⊕map(R1, R2) ; inverse-distributor,

       applied to a pair whose non-sum component S is the shared
       context derivation and whose sum component T is the scrutinee.
       Recognized here as

           Seq(Pair(S, T), Seq(DistR(a,b,c), Seq(⊕map(R1,R2), tail)))
           Seq(Pair(T, S), Seq(DistL(a,b,c), Seq(⊕map(R1,R2), tail)))

       with the distributor's output summands equal (as types) to the
       map's declared summands. Each branch is re-derived per CS-source:

           q_i = R_i(S ⊗ b_i)      (DistR)
           q_i = R_i(b_i ⊗ S)      (DistL)

       with b_i a deterministically fresh formal summand port, and
       M_i = NF_LO(q_i). The shared derivation S is NOT erased: it
       appears in both alternative restrictions; its closed function-
       value components disappear only because normalizing q_i
       beta-reduces their uses into branch gates, and every live shared
       component remains free in M_i and is carried by the open-branch
       machinery on its in-carrier coordinates. Preparation keeps the
       recognized occurrence object unchanged. The dedicated emitter
       later emits both M_i artifacts once, completes them into one
       Block^cs, emits T once, performs the producer-first classified
       splice, and applies the retained structural endpoint through the
       gate-free Frame_{delta,K}. No transformed map, distributor, or
       Seq term is constructed.

       Near-miss shapes (wrong distributor/map typing, non-Pair
       producer, non-sandwich spine) stay on the ordinary path.

    2. STRUCTURAL ENDPOINT lowering (EndAct/StrAct): a Seq consumer leg
       that is a RECORDED STRUCTURAL ACTION COMPOSITE — a Seq-spine
       whose leaves are structural atoms and certified control
       operators (DatatypeControl / PhasedControl / Ctrl) — is an Atom
       application `s R`; the emitter's established implementation of
       that endpoint is its applied eta-form. Status is decided by the
       CONSTRUCTORS on the recorded spine, never by dimensions.
    """
    _STRUCTURAL_HEADS = (DistL, DistR, UndistL, UndistR, TwistTen,
                         TwistPlus, AssocTenL, AssocTenR, AssocPlusL,
                         AssocPlusR, TagPerm, WireIdentity, Id,
                         DatatypeControl, PhasedControl, Ctrl)

    def _structural_node(t):
        if isinstance(t, (Seq, TenTerm)):
            return _structural_node(t.f) and _structural_node(t.g)
        return isinstance(t, _STRUCTURAL_HEADS + (PlusMap, NPlusMap))

    def _has_control(t):
        if isinstance(t, (Seq, TenTerm)):
            return _has_control(t.f) or _has_control(t.g)
        return isinstance(t, (DatatypeControl, PhasedControl, Ctrl))

    def _has_map(t):
        if isinstance(t, (Seq, TenTerm)):
            return _has_map(t.f) or _has_map(t.g)
        return isinstance(t, (PlusMap, NPlusMap))

    def _pair_with_closed_value(t):
        if isinstance(t, Pair):
            return (_pair_with_closed_value(t.fst)
                    or _pair_with_closed_value(t.snd))
        return isinstance(t, Lam) and not _free_names(t)

    def is_structural_action(t, producer=None):
        # A recorded structural/dispatch composite consumer. Certified
        # CONTROL composites (datatype/phased/ctrl pipelines) are always
        # endpoint-lowered. A map-bearing structural chain (the Raw
        # layer's rearranged case, e.g. twists before the sandwich) is
        # lowered only when its producer is a value-carrying pair — the
        # wire-level application shape the emitter owns; first-order
        # map/distributor compositions stay on the ordinary Seq path.
        if not _structural_node(t):
            return False
        if _has_control(t):
            return True
        return (_has_map(t) and producer is not None
                and _pair_with_closed_value(producer))

    def go(t):
        if isinstance(t, Seq):
            if _recognize_cs_shape(t) is not None:
                # Preserve the exact occurrence for direct Emit-CS.
                return t
            if is_structural_action(t.g, producer=t.f):
                d, c = type_of(t.g)
                y = _fresh_name("endpoint_arg", _all_names(t))
                return Apply(Lam(y, d, c, Seq(Var(y, d), t.g)), go(t.f))
            return Seq(go(t.f), go(t.g))
        updates = {}
        for fn, v in _term_fields(t) if _is_term_node(t) else []:
            if _is_term_node(v):
                nv = go(v)
                if nv is not v:
                    updates[fn] = nv
            elif isinstance(v, tuple) and any(_is_term_node(i) for i in v):
                nv = tuple(go(i) if _is_term_node(i) else i for i in v)
                if any(x is not y_ for x, y_ in zip(nv, v)):
                    updates[fn] = nv
        return _rebuild(t, updates) if updates else t

    return go(term)


def _transport_artifacts(artifacts, route):
    """Move only egress evidence, including every issued cut face."""
    _pre_swap = tuple(route.new_to_old)
    _moved = []
    def _move_egress_face(face):
        if face is None:
            return None
        return _dc_replace(
            face,
            placement=locate(_pre_swap, face.placement),
            interface_wires=locate(_pre_swap, face.interface_wires))
    for _a in artifacts:
        _sb_a = _a.selected_boundary
        if _sb_a is not None and _sb_a.egress.space == "ambient":
            _moved_sb = _sb_a.transport_egress(_pre_swap)
            _egress_face = _move_egress_face(_a.egress_face)
            _letpair_egress_face = _move_egress_face(
                _a.letpair_egress_face)
            for _face in (_egress_face, _letpair_egress_face):
                if _face is not None:
                    _face.check_against(
                        _moved_sb.egress, _a.cut_id,
                        f"materialized occurrence {_a.occurrence}: ")
            _rfaces = None
            if _a.result_faces:
                _rfaces = {}
                for _fid, _rf in _a.result_faces.items():
                    _mf = _move_egress_face(_rf)
                    _mf.check_against(
                        _moved_sb.egress, _a.cut_id,
                        f"materialized occurrence {_a.occurrence} result: ")
                    _rfaces[_fid] = _mf
            _a = _dc_replace(
                _a, selected_boundary=_moved_sb,
                egress_face=_egress_face,
                letpair_egress_face=_letpair_egress_face,
                result_faces=_rfaces)
        _moved.append(_a)
    return _moved


def _compile_branch(branch, *, env=None, scope=None):
    """Sole route from a branch TERM to controlled-emission material.

    Returns (cmds, phase_ht). Invariant P: the caller MUST discharge phase_ht
    as an exact-tag relative phase at every tag value the branch covers --
    `_discharge_branch_phase` below does that. Commands are only obtainable
    together with the phase, so a call site cannot silently drop the scalar.

    A scalar z.I is unobservable standing alone and fully observable inside a
    branch. It was dropped independently at six sites, and each round of
    per-site fixes missed the others; that is why extraction is funnelled here
    rather than repeated at each emitter.
    """
    if env is not None:
        a = _compile_branch_artifact(branch, env=env, scope=scope)
        return a.cmds, a.phase

    def build():
        a = _compile_branch_artifact(branch, scope=scope)
        # Resolve any pending output permutation in LOCAL coordinates.
        # The enclosing control supplies the placement and promotes phase.
        commands = tuple(a.cmds)
        return (commands, a.phase), len(commands)

    return local_template(branch, "controlled", build)


class BranchArtifact(NamedTuple):
    """One branch, compiled ONCE: its commands, its scalar, BOTH of its own
    frames, and its exact unitary. The frames must travel with the commands -- re-deriving them
    later from `type_of` gives the declared type's width, which is not the
    artifact's frame width (DistL(Z3,I,I) declares 2 -> 3 but its artifact
    frames are 3 and 3), and the branch would then be lifted to the wrong
    coordinates."""
    body_commands: list
    phase: float
    fin: Frame
    fout: Frame
    circuit: object = None      # raw body, interpreted together with route
    # preserved from that one nested compilation, already resolved
    selected_boundary: object = None
    # the nested compilation's ROOT occurrence cut -- a real identity
    cut_id: object = None
    # the root occurrence's recorded per-polarity cut faces, carried so a
    # branch whose root is itself a Block presents its OWN issued projection
    # of that Block -- main labels apart from carried fibres -- rather than
    # one opaque merged factor
    ingress_face: object = None
    egress_face: object = None
    # Dedicated constructor-issued result face, distinct from the Seq face.
    letpair_egress_face: object = None
    # The root occurrence's exact result-interface placement and alphabet.
    # CS consumes this record even when a result factor descends from
    # retained delta rather than the branch payload root.
    egress_interface: object = None
    term: object = None          # exact normalized term compiled once
    parameter: object = None     # actual typed branch-main input supplied
    typed_inputs: tuple = ()     # actual adopted Gamma_i/delta views
    port_roots: tuple = ()       # actual payload/fibre roots supplied
    frozen: object = None        # deferred values the branch froze (by leaf id)

    route: Optional[WirePerm] = None

    def relative_to(self, common):
        if self.route is None:
            return self.body_commands
        return routed_commands(self.body_commands, self.route, common)

    @property
    def cmds(self):
        # A controlled use must include the relative action on the wires.
        return self.relative_to(None)

    @property
    def unitary(self):
        """The branch's exact unitary, phase included (pytket's get_unitary
        carries circuit.phase). Computed from the ONE compilation above --
        never a second compile."""
        if self.circuit is None:
            return None
        return (logical_matrix(self.circuit, self.route) if self.route is not None
                else self.circuit.get_unitary())

    def framed_action(self):
        """G_i = u(fout)^dagger U u(fin), in the branch's own frames."""
        u = self.unitary
        if u is None:
            raise ValueError("BranchArtifact carries no circuit")
        from compile.frames import semantic_action as _sa
        return _sa(self.fin, u, self.fout)


def _shared_route(arms):
    if any(a.route is None for a in arms):
        return None
    routes = [a.route for a in arms]
    common = common_route(routes)
    return None if common == identity(routes[0].n) else common


def _logical_unitary(term):
    return compile(term).logical_unitary()


def _compile_branch_artifact(branch, *, env=None, scope=None,
                             parameter=None, typed_env=None,
                             port_roots=None, already_normalized=False,
                             fragments_in=None):
    """Prepare ONE branch. `scope` parents its provenance to the enclosing
    occurrence; without it the branch would mint its own root.

    `fin`/`fout` are the branch's own LOCAL logical frames -- the exact ones
    the root occurrence of this single subcompile selected. A sub-compile
    given an `env` finishes by widening its public frames with the outer
    context it was handed, and taking those would carry ambient coordinates
    into a frame that is supposed to describe the branch alone. The COMPLETE
    interface, context included, is `selected_boundary`; a consumer that needs
    it reads that, rather than a silently widened fin/fout.
    """
    _sink = {}
    sub = compile(branch, materialize=False, env=dict(env), _prov_scope=scope,
                  _branch_parameter=parameter, _artifact_sink=_sink,
                  _typed_env=typed_env, _port_roots=port_roots,
                  _already_normalized=already_normalized,
                  _fragments_in=fragments_in) \
        if env is not None \
        else compile(branch, materialize=False, _prov_scope=scope,
                     _branch_parameter=parameter, _artifact_sink=_sink,
                     _port_roots=port_roots,
                     _already_normalized=already_normalized)
    _root = next((a for a in _sink.get("artifacts", ())
                  if a.occurrence == 0), None)
    if _root is None:
        raise TypeCheckError(
            f"branch {type(branch).__name__} produced no root occurrence, so "
            f"it has no local frames to travel with its commands")
    if already_normalized and _root.term is not branch:
        raise ProvenanceError(
            "exact normalized branch was rebuilt before root emission")
    artifact_term = _root.term if already_normalized else branch
    # A branch is consumed in logical coordinates. Its local frames were
    # issued in that order, but its selected boundary is on physical wires.
    # Cutgraph's root mirrors its *public* output frame, also physical.
    boundary, fout = sub.selected_boundary, _root.output_frame
    if sub.perm != identity(sub.perm.n):
        _root, = _transport_artifacts([_root], sub.perm)
        if boundary is not None:
            boundary = boundary.transport_egress(sub.perm.new_to_old)
        if _root.cut_id == ("cutgraph", "root"):
            fout = apply_wire_perm(fout, sub.perm.new_to_old)
    return BranchArtifact(_get_sub_cmds(sub.circuit), float(sub.circuit.phase),
                          _root.input_frame, fout, sub.circuit, route=sub.perm,
                          selected_boundary=boundary,
                          cut_id=sub.root_cut_id,
                          ingress_face=_root.ingress_face,
                          egress_face=_root.egress_face,
                          letpair_egress_face=_root.letpair_egress_face,
                          egress_interface=_root.egress_interface,
                          term=artifact_term, parameter=parameter,
                          typed_inputs=tuple((typed_env or {}).items()),
                          port_roots=tuple((port_roots or {}).items()),
                          frozen=_sink.get("frozen", {}))


_BRANCH_PHASE_TOLERANCE = 1e-10


def _discharge_branch_phase(circ, tag_qubits, tag_values, phase_ht):
    """Promote a branch's accumulated scalar to an exact-tag relative phase at
    every tag value the branch covers. Runs even when the branch emitted no
    gates, so a pure-GlobalPhase branch is not lost."""
    if abs(phase_ht) <= _BRANCH_PHASE_TOLERANCE:
        return
    if not tag_qubits:
        # a width-zero tag: the sole branch's phase is the global phase
        circ.add_phase(phase_ht)
        return
    for tv in tag_values:
        _emit_exact_tag_phase(circ, tag_qubits, tv, phase_ht)


def _emit_exact_tag_phase(circ, tag_qubits, tag_value, theta_ht):
    """Emit an exact-tag phase gate: multiply amplitudes by e^{iπ·θ_ht} on
    the specific basis state |tag_value⟩ of the tag register, identity elsewhere.

    Uses the anti-control pattern: X-flip bits that are 0 in the big-endian
    binary representation of tag_value, apply an all-controls-1 U1(θ_ht),
    then unflip. Big-endian: bit j=0 is the MSB. Matches NPlusMap's
    (branch_idx >> (k - 1 - j)) & 1 convention.

    Sole entry point for exact-tag phase emission; PhasedPlusMap and
    PhasedControl both call this so their tag conventions agree.
    """
    from pytket.circuit import QControlBox, Op
    k = len(tag_qubits)

    flips = [
        j for j in range(k)
        if ((tag_value >> (k - 1 - j)) & 1) == 0
    ]

    for j in flips:
        circ.X(tag_qubits[j])

    if k == 1:
        circ.add_gate(OpType.U1, [theta_ht], [tag_qubits[0]])
    elif k == 2:
        circ.add_gate(OpType.CU1, [theta_ht],
                      [tag_qubits[0], tag_qubits[1]])
    else:
        base = Op.create(OpType.U1, [theta_ht])
        circ.add_qcontrolbox(QControlBox(base, k - 1), tag_qubits)

    for j in reversed(flips):
        circ.X(tag_qubits[j])


def _emit_tag_perm_unitary(circ, p, tag_perm, k, offset, explain, log):
    """Emit a unitary implementing a summand-index permutation on the tag register.

    For nested sums with n > 2 summands, tag_perm is an arbitrary permutation
    of {0, ..., n-1}. This builds the corresponding permutation matrix on the
    k = ceil(log2(n)) tag qubits and emits it via Unitary2qBox / Unitary3qBox.

    Unused computational basis states (n <= idx < 2^k) map to themselves.
    """
    import math
    import numpy as np
    from pytket.circuit import Unitary2qBox

    n = len(tag_perm)
    dim = 2 ** k

    # Build dim x dim permutation matrix.
    # U|i⟩ = |tag_perm[i]⟩ for i < n, U|i⟩ = |i⟩ for i >= n.
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        U[tag_perm[i], i] = 1.0
    for i in range(n, dim):
        U[i, i] = 1.0

    # Get physical wire positions for the tag qubits
    tag_phys = [p.apply_new_to_old(offset + j) for j in range(k)]

    if k == 2:
        box = Unitary2qBox(U)
        circ.add_unitary2qbox(box, tag_phys[0], tag_phys[1])
    elif k == 3:
        from pytket.circuit import Unitary3qBox
        box = Unitary3qBox(U)
        circ.add_unitary3qbox(box, tag_phys[0], tag_phys[1], tag_phys[2])
    else:
        # For k > 3: pytket has no built-in Unitary4qBox+, but tag_perm IS
        # always a permutation matrix, so use ToffoliBox (synthesizes any
        # bit-string permutation as a sequence of multiplexed rotations).
        from pytket.circuit import ToffoliBox, ToffoliBoxSynthStrat
        perm_pairs = []
        for i in range(dim):
            j = tag_perm[i] if i < n else i  # identity on unused states
            # Big-endian bit-string: bit 0 is most-significant
            inp = tuple(bool((i >> (k - 1 - b)) & 1) for b in range(k))
            out = tuple(bool((j >> (k - 1 - b)) & 1) for b in range(k))
            perm_pairs.append((inp, out))
        box = ToffoliBox(perm_pairs, ToffoliBoxSynthStrat.Matching)
        circ.add_toffolibox(box, tag_phys)

    if explain:
        log.append(f"TagPerm {tag_perm} on {k} qubits, phys={tag_phys}")


def _get_sub_cmds(circuit):
    """Get commands from the body of a sub-circuit for controlled emission.

    QControlBox(op, n) wraps ANY op — including other QControlBoxes and
    UnitaryNqBoxes — so no decomposition is needed. This avoids the
    exponential gate blowup that DecomposeBoxes caused on iterated Ctrl.
    """
    return circuit.get_commands()


def _emit_nway_controlled(circ, tag_qubits, branch_idx, sub_cmds, wire_map_fn, *,
                          guarded_basis=False, guarded_phase=False):
    """Emit multi-controlled gates for a single branch of NPlusMap.

    For branch index `i` with `k` tag qubits (big-endian):
    1. X-flip: For each tag qubit j where bit (i >> (k-1-j)) & 1 == 0, apply X
    2. Multi-controlled gates: All k tag qubits are now 1 for branch i
    3. X-unflip: Undo the X gates from step 1
    """
    from pytket.circuit import QControlBox
    k = len(tag_qubits)
    if k == 0:
        # a width-zero tag (one summand): the sole branch runs unconditioned
        for cmd in sub_cmds:
            circ.add_gate(cmd.op, [wire_map_fn(q.index[0]) for q in cmd.qubits])
        return

    if guarded_phase or guarded_basis:
        guard = tuple((wire, bool(branch_idx & (1 << (k - 1 - j))))
                      for j, wire in enumerate(tag_qubits))
        if guarded_phase:
            from compile.guarded_affine_phase import emit_guarded_affine_phase
            from compile.rewrite_cost import CircuitCost
            # Compare on the actual guard and placement before committing
            # either branch. The scalar common to both stays with the caller.
            affine = Circuit(circ.n_qubits)
            if emit_guarded_affine_phase(affine, sub_cmds, wire_map_fn, guard):
                ordinary = Circuit(circ.n_qubits)
                _emit_nway_controlled(ordinary, tag_qubits, branch_idx, sub_cmds,
                                      wire_map_fn, guarded_basis=guarded_basis)
                chosen = CircuitCost().choose(ordinary, affine, placed=True)
                circ.append(chosen)
                return chosen is affine
        if guarded_basis:
            from compile.guarded_basis import emit_guarded_commands
            if emit_guarded_commands(circ, sub_cmds, wire_map_fn, guard):
                return

    # X-flip: make all tag bits 1 for this branch
    for j in range(k):
        if not ((branch_idx >> (k - 1 - j)) & 1):
            circ.X(tag_qubits[j])

    # Multi-controlled gates
    for cmd in sub_cmds:
        phys_qubits = [wire_map_fn(q.index[0]) for q in cmd.qubits]
        ctrl_op = _CTRL_GATE_MAP.get(cmd.op.type)
        if ctrl_op is not None and k == 1:
            circ.add_gate(ctrl_op, cmd.op.params, [tag_qubits[0]] + phys_qubits)
        elif cmd.op.type in (OpType.CnX, OpType.CCX):
            # CnX/CCX: n-ary controlled X; prepend k more controls
            circ.add_gate(OpType.CnX, [], tag_qubits + phys_qubits)
        else:
            qcb = QControlBox(cmd.op, k)
            circ.add_qcontrolbox(qcb, tag_qubits + phys_qubits)

    # X-unflip
    for j in range(k):
        if not ((branch_idx >> (k - 1 - j)) & 1):
            circ.X(tag_qubits[j])


def _emit_closed_selector_route(circ, branches, tags, payload, focus, share_swaps, index_reads):
    """Choose a selector synthesis on the branch circuits' existing placement."""
    from compile.guarded_basis import emit_shared_guarded_swaps
    from compile.indexed_readout import closed_selector_reads, multiplexer_steps

    wires = [*tags, *payload]
    local_tags = list(range(len(tags)))
    local_payload = list(range(len(tags), len(wires)))
    plan = None if focus is None else focus.plan(local_tags, local_payload)
    reads = None if index_reads is None else closed_selector_reads(index_reads, local_tags, local_payload)
    if plan is None and not reads:
        if share_swaps and emit_shared_guarded_swaps(
            circ, [commands for commands, _ in branches], tags, payload,
        ):
            return "Shared guarded swaps"
        return None

    from compile.rewrite_cost import CircuitCost

    candidates = []
    if plan is not None:
        binary = Circuit(len(wires))
        plan.emit(binary)
        _discharge_branch_phase(binary, [], [0], branches[0][1])
        candidates.append((binary, "Binary focus"))
    if reads:
        direct = Circuit(len(wires))
        for controls, source, target in multiplexer_steps(reads, local_tags):
            if not controls:
                direct.CX(source, target)
            elif len(controls) == 1:
                direct.CCX(controls[0], source, target)
            else:
                direct.add_gate(OpType.CnX, [], [*controls, source, target])
        common_phase = branches[0][1]
        if all(phase == common_phase for _, phase in branches):
            _discharge_branch_phase(direct, [], [0], common_phase)
        else:
            for sector, (_, phase) in enumerate(branches):
                _discharge_branch_phase(direct, local_tags, [sector], phase)
        candidates.append((direct, "Indexed XOR read"))

    flat = Circuit(len(wires))
    shared = share_swaps and emit_shared_guarded_swaps(
        flat, [commands for commands, _ in branches], local_tags, local_payload,
    )
    if not shared:
        for i, (commands, phase) in enumerate(branches):
            _emit_nway_controlled(flat, local_tags, i, commands,
                                  local_payload.__getitem__, guarded_basis=True)
            _discharge_branch_phase(flat, local_tags, [i], phase)

    chosen = CircuitCost().choose(flat, *(c for c, _ in candidates), placed=True)
    if chosen is flat:
        if not shared:
            return None
        description = "Shared guarded swaps"
    else:
        description = next(name for c, name in candidates if c is chosen)

    for cmd in chosen.get_commands():
        circ.add_gate(cmd.op, [wires[qubit.index[0]] for qubit in cmd.qubits])
    circ.add_phase(chosen.phase)
    return description


# Module-level map from gate types to their controlled versions
_CTRL_GATE_MAP = {
    OpType.H: OpType.CH,
    OpType.S: OpType.CS,
    OpType.Sdg: OpType.CSdg,
    OpType.X: OpType.CX,
    OpType.Y: OpType.CY,
    OpType.Z: OpType.CZ,
    OpType.Rz: OpType.CRz,
    OpType.Rx: OpType.CRx,
    OpType.Ry: OpType.CRy,
    OpType.CX: OpType.CCX,
}


def _small_structural_exponential(body, generator, angle, dense_box):
    """Choose a certified local spectrum with a favorable basis-gate cost."""
    from compile.structural_exponential import certified_small_exponential

    # A dense box keeps its scalar inside the operation. Preserve it there
    # when an enclosing branch would discard this separate phase.
    if not _math.isfinite(angle) or 0 < abs(angle) <= _BRANCH_PHASE_TOLERANCE:
        return None

    choices = _SMALL_EXP_CHOICES.get()
    key = body, angle, generator.tobytes()
    if choices is not None:
        try:
            if key in choices:
                return choices[key]
        except TypeError:
            # Some raw terms carry unhashable fields.
            choices = None

    try:
        candidate = certified_small_exponential(body, generator, angle)
        if candidate is not None and not _small_spectrum_saves_gates(candidate, dense_box):
            candidate = None
    except (TypeCheckError, RuntimeError, ValueError):
        # Optional synthesis cannot invalidate the verified dense path.
        candidate = None
    if choices is not None:
        choices[key] = candidate
    return candidate


def _small_spectrum_saves_gates(candidate, dense_box):
    from compile.rewrite_cost import CircuitCost

    width = candidate.n_qubits
    dense = Circuit(width).add_gate(dense_box, list(range(width)))
    cost = CircuitCost()

    def score(local, controls):
        if controls:
            tags = list(range(controls))
            word = (1 << controls) - 1
            circ = Circuit(controls + width)
            _emit_nway_controlled(circ, tags, word, local.get_commands(),
                                  lambda wire: wire + controls, guarded_basis=True)
            _discharge_branch_phase(circ, tags, (word,), float(local.phase))
        else:
            circ = local
        return cost.score(Compiled(circ, identity(circ.n_qubits)))[1]

    # Compare the local unguarded cost and representative exact guards
    # without expanding or costing any of the enclosing circuit.
    saves = False
    for controls in range(3):
        before, after = score(dense, controls), score(candidate, controls)
        if after > before:
            return False
        saves |= after < before
    return saves


def _sub_wire_to_full(sub_wire, sub_tw, offset, k):
    """Map sub-circuit wire index to full-circuit logical wire index.

    Sub-circuit layout: [inner_tag₀..inner_tag_{tw-1} | payload₀..]
    Full layout (big-endian): [MSB | (k-1 inner tag bits) | payload₀..]
    MSB is at offset (the control qubit).

    The sub-circuit's tag bits must map to the LAST `sub_tw` inner tag bit
    positions, not the FIRST. The leaves of an n-leaf summand are encoded
    at basis states 0..n-1 in the sub-circuit, which corresponds to the
    LOW-ORDER bits being free. In the full circuit's flat encoding (after
    Strategy A's tag permutation P), the left summand's leaves occupy
    positions 0..n_left-1, which use the LOW-ORDER inner tag bits — i.e.,
    the LAST inner tag bits in big-endian ordering.

    For sub_tw == k-1 (left summand fills the MSB=0 half), both first-bits
    and last-bits orderings coincide, so this used to work for balanced
    binary cases.
    """
    if sub_wire < sub_tw:
        # Last sub_tw inner tag bits: q[offset + k - sub_tw .. offset + k - 1]
        return offset + k - sub_tw + sub_wire
    else:
        return offset + k + (sub_wire - sub_tw)  # payload


def _ordered_free_vars(t: Term, bound: frozenset = frozenset()) -> list:
    """Free variables in left-to-right AST order, deduplicated.

    Returns a list of (name, ty) pairs for each unique free variable.
    """
    if isinstance(t, Deferred):
        # a retained value: no wires of its own; its commands act on the
        # context components named by the scope that imported it
        return [(n_, ty_) for n_, ty_ in t.ctx if n_ not in bound]
    if isinstance(t, (Freeze, Export)):
        return []
    if isinstance(t, Var):
        return [(t.name, t.ty)] if t.name not in bound else []
    if isinstance(t, FunVar):
        return ([(t.name, Arrow(t.dom, t.cod))]
                if t.name not in bound else [])
    if isinstance(t, LetPair):
        pv = _ordered_free_vars(t.pair, bound)
        bv = _ordered_free_vars(t.body, bound | {t.x, t.y})
        seen = {name for name, _ in pv}
        return pv + [(n, ty) for n, ty in bv if n not in seen]
    if isinstance(t, Lam):
        return _ordered_free_vars(t.body, bound | {t.name})
    if isinstance(t, Pair):
        lv = _ordered_free_vars(t.fst, bound)
        rv = _ordered_free_vars(t.snd, bound)
        seen = {name for name, _ in lv}
        return lv + [(n, ty) for n, ty in rv if n not in seen]
    if isinstance(t, Apply):
        lv = _ordered_free_vars(t.f, bound)
        rv = _ordered_free_vars(t.arg, bound)
        seen = {name for name, _ in lv}
        return lv + [(n, ty) for n, ty in rv if n not in seen]
    if isinstance(t, Seq):
        lv = _ordered_free_vars(t.f, bound)
        rv = _ordered_free_vars(t.g, bound)
        seen = {name for name, _ in lv}
        return lv + [(n, ty) for n, ty in rv if n not in seen]
    if isinstance(t, (PlusMap, PhasedPlusMap, Case)):
        lv = _ordered_free_vars(t.left, bound)
        rv = _ordered_free_vars(t.right, bound)
        seen = {name for name, _ in lv}
        return lv + [(n, ty) for n, ty in rv if n not in seen]
    if isinstance(t, CaseExpr):
        sv = _ordered_free_vars(t.scrut, bound)
        lv = _ordered_free_vars(t.left, bound | {t.x})
        rv = _ordered_free_vars(t.right, bound | {t.y})
        out, seen = [], set()
        for name, ty in sv + lv + rv:
            if name not in seen:
                out.append((name, ty))
                seen.add(name)
        return out
    if isinstance(t, NPlusMap):
        result = []
        seen = set()
        for branch in t.branches:
            for name, ty in _ordered_free_vars(branch, bound):
                if name not in seen:
                    result.append((name, ty))
                    seen.add(name)
        return result
    if isinstance(t, TenTerm):
        lv = _ordered_free_vars(t.f, bound)
        rv = _ordered_free_vars(t.g, bound)
        seen = {name for name, _ in lv}
        return lv + [(n, ty) for n, ty in rv if n not in seen]
    if isinstance(t, Capture):
        return _ordered_free_vars(t.term, bound)
    if isinstance(t, CasePar):
        return _ordered_free_vars(t.case, bound)
    if isinstance(t, HandleFamily):
        out, seen = [], set()
        for sub in tuple(t.providers) + (t.client,):
            for name, ty in _ordered_free_vars(sub, bound):
                if name not in seen:
                    out.append((name, ty))
                    seen.add(name)
        return out
    return []  # Structural isos, gates, Id, etc.


def _resolve_term(t: Term, term_env: dict) -> Term:
    """Resolve a term through the term environment.

    If t is a Var whose name is in term_env, return the bound term.
    Otherwise return t as-is.
    """
    if isinstance(t, Var) and t.name in term_env:
        return term_env[t.name]
    return t


def _find_lam(f: Term, term_env: dict) -> 'Lam | None':
    """Extract the underlying Lam from a function term, for β-reduction.

    Handles:
    - Lam directly
    - Var(name) where name maps to a Lam in term_env
    - Seq(lam, Id) wrapping (used to prevent eager β-reduction in demos)
    Returns None if no Lam can be found.
    """
    if isinstance(f, Lam):
        return f
    if isinstance(f, Var) and f.name in term_env:
        inner = term_env[f.name]
        if isinstance(inner, Lam):
            return inner
    if isinstance(f, Seq):
        # Seq(lam, Id) is transparent — peel off Id
        if isinstance(f.g, Id):
            return _find_lam(f.f, term_env)
        if isinstance(f.f, Id):
            return _find_lam(f.g, term_env)
    return None


def _peel_apply_chain(t: Term, term_env: dict) -> 'Term | None':
    """Try to fully β-reduce a chain of nested Applies ending in a Lam-stack.

    Pattern: Apply(Apply(...Apply(Lam(x_1, Lam(x_2, ... Lam(x_n, body))), v_1), v_2), ..., v_n)
    Reduces to: body[v_1/x_1][v_2/x_2]...[v_n/x_n]

    The outermost Lam variable x_1 receives the innermost Apply's argument v_1.
    Returns the reduced body, or None if the chain cannot be fully reduced
    (e.g., not enough Lams, or a Lam doesn't use its bound variable — falling
    back protects deferred-value semantics for select_2/qswitch-style terms).
    """
    apply_chain = []
    current = t
    while isinstance(current, Apply):
        apply_chain.append(current)
        current = current.f

    if len(apply_chain) < 2:
        return None  # Single Apply — let existing single-Apply path handle it

    base = current
    if isinstance(base, Var) and base.name in term_env:
        base = term_env[base.name]
    if isinstance(base, Seq) and isinstance(base.g, Id):
        base = base.f

    if not isinstance(base, Lam):
        return None

    # apply_chain is outer→inner. The OUTERMOST Apply (apply_chain[0]) provides
    # the argument for the INNERMOST Lam. So we iterate args inner→outer to
    # match Lams outer→inner.
    args_inner_to_outer = [ac.arg for ac in reversed(apply_chain)]

    body = base
    for arg in args_inner_to_outer:
        if not isinstance(body, Lam):
            return None
        if not _contains_var(body.body, body.name):
            # Lam doesn't use its binding — protect arg's gates by falling back.
            return None
        body = _substitute(body.body, body.name, arg)

    return body


@node_fact
def _requires_cutgraph(t) -> bool:
    """Does the derivation use continuations or the sealed higher-order case?"""
    if isinstance(t, (Inverse, RepresentationScope)):
        return False  # the closed operation is lowered in its own occurrence
    if isinstance(t, (Capture, HandleFamily, CasePar)):
        return True
    return any(_requires_cutgraph(sub) for sub in _subterms(t))


def _case_with_open_ports(t: Term):
    """Both layouts of a certified case retain their shared context."""
    if isinstance(t, Seq):
        from compile.caseplan import plan_of
        plan = plan_of(t)
        if (plan is not None and _contains_lolli(plan.ctx_ty)
                and all(arm.forwards_payload for arm in plan.arms)):
            return plan
    return None


@node_fact
def _has_datatype_case_with_function_context(t: Term) -> bool:
    """Find a certified Datatype.cases that shares function-typed ports."""
    if isinstance(t, (Inverse, RepresentationScope)):
        return False
    plan = _case_with_open_ports(t)
    if plan is not None and not plan.sum_on_right:
        return True
    return any(_has_datatype_case_with_function_context(sub) for sub in _subterms(t))


@node_fact
def _uses_open_ports(t: Term) -> bool:
    """Find application sites owned by this expression, including both
    forms of a certified Source case. A raw sum or controlled operation
    has its own branch ABI and owns any applications inside its blocks.
    """
    if isinstance(t, Apply) and isinstance(t.f, Var):
        return True
    if _case_with_open_ports(t) is not None:
        return True
    return (isinstance(t, (Apply, Lam, LetPair, Pair, Seq, TenTerm))
            and any(_uses_open_ports(s) for s in _subterms(t)))


def _signed_root(term: Term) -> bool:
    """Identify a public higher-order value after beta reduction.

    A raw morphism abstracted over a context still has an implicit input.
    Its body produces the result of the morphism rather than the declared
    function value. It keeps the separate block-emission convention.
    """
    from lang.types import has_arrow
    if not isinstance(term, Lam):
        return False
    supplied = False
    while isinstance(term, Lam):
        supplied |= has_arrow(term.dom)
        cod, term = term.cod, term.body
    return ((has_arrow(cod) or (supplied and _uses_open_ports(term)))
            and type_of(term)[1] == cod)


def _cutgraph_input(term: Term, already_normalized: bool):
    """Select the cut graph's input, or return None for an ordinary term."""
    from compile.signed_sums import needs_sectors
    if _requires_cutgraph(term) or needs_sectors(term):
        return term
    if not _has_datatype_case_with_function_context(term):
        return None
    # Inspect the sealed case before substitution, then expose the lambda's
    # public carrier after applying any shared functions.
    term = term if already_normalized else _normalize(term)
    assert_well_typed(term)
    _assert_first_order_sum_payloads(term)
    return term


def _contains_lolli(ty) -> bool:
    """True iff the type has an Arrow (Lolli) anywhere."""
    if isinstance(ty, Arrow):
        return True
    if isinstance(ty, Ten):
        return _contains_lolli(ty.left) or _contains_lolli(ty.right)
    if isinstance(ty, Plus):
        return _contains_lolli(ty.left) or _contains_lolli(ty.right)
    return False


def _first_order(ty) -> bool:
    return not _contains_lolli(ty)


def _aligned_bundle(t):
    from compile.signed_sums import bundle_map
    return any(_contains_lolli(a) for a in type_of(t)) and bundle_map(t)


def _assert_first_order_sum_payloads(term: Term) -> None:
    """Retain the ground-output guard on case and control constructs.

    A closed functorial map can also transport whole typed bundles. Maps
    which open those bundles have already entered the signed cut graph.
    A width match alone never licenses either extension.
    """
    def _check_sum_output(t: Term, site: str) -> None:
        _, cod = type_of(t)
        if isinstance(cod, Plus) and _contains_lolli(cod):
            raise TypeCheckError(
                f"{site}: sum payloads must be first-order (contain no Lolli).\n"
                f"Function values may be consumed inside a branch, but not "
                f"returned on a summand.\n"
                f"Offending output type: {_pretty_ty(cod)}\n"
                f"(This is the defense-in-depth check in to_pytket.py — the "
                f"OCaml surface's case sugars and datatype `control` should "
                f"have already caught this. If you're seeing this from OCaml "
                f"source, please report it as a missing guard.)"
            )
        # Also catch Case (whose cod is a Plus of the branch cods) and
        # anything whose cod contains a Plus-of-Lolli anywhere.
        if _plus_with_lolli_anywhere(cod):
            raise TypeCheckError(
                f"{site}: nested sum with Lolli payload detected.\n"
                f"Offending output type: {_pretty_ty(cod)}"
            )

    def _walk(t: Term) -> None:
        # Check this node if it produces a sum.
        if isinstance(t, PlusMap):
            if not _aligned_bundle(t):
                _check_sum_output(t, "PlusMap")
        elif isinstance(t, NPlusMap):
            if not _aligned_bundle(t):
                _check_sum_output(t, "NPlusMap")
        elif isinstance(t, Case):
            _check_sum_output(t, "Case")
        elif isinstance(t, CaseExpr):
            # CaseExpr is desugared to Seq(scrut, Case(...)) at compile time,
            # but the first-order guard runs BEFORE desugaring — check here
            # too so the ordinary OCaml case path cannot bypass the restriction.
            _check_sum_output(t, "CaseExpr")
        elif isinstance(t, PhasedPlusMap):
            _check_sum_output(t, "PhasedPlusMap")
        elif isinstance(t, PhasedControl):
            _check_sum_output(t, "PhasedControl")
        # Recurse into subterms.
        for child in _subterms(t):
            _walk(child)

    _walk(term)


def _plus_with_lolli_anywhere(ty) -> bool:
    """True iff ty contains a Plus whose summands contain an Arrow."""
    if isinstance(ty, Plus):
        if _contains_lolli(ty.left) or _contains_lolli(ty.right):
            return True
        return _plus_with_lolli_anywhere(ty.left) or _plus_with_lolli_anywhere(ty.right)
    if isinstance(ty, Ten):
        return _plus_with_lolli_anywhere(ty.left) or _plus_with_lolli_anywhere(ty.right)
    if isinstance(ty, Arrow):
        return _plus_with_lolli_anywhere(ty.dom) or _plus_with_lolli_anywhere(ty.cod)
    return False


def _subterms(t: Term):
    """Yield the immediate subterms of t."""
    if isinstance(t, Contextual):
        yield from t.maps
        return
    if isinstance(t, (Inverse, ValidTagControl)):
        yield t.body
    elif isinstance(t, RepresentationScope):
        yield t.forward
        yield t.body
    elif isinstance(t, DatatypeControl):
        yield from t.branches
    elif isinstance(t, Seq):
        yield t.f; yield t.g
    elif isinstance(t, TenTerm):
        yield t.f; yield t.g
    elif isinstance(t, Pair):
        yield t.fst; yield t.snd
    elif isinstance(t, LetPair):
        yield t.pair; yield t.body
    elif isinstance(t, Lam):
        yield t.body
    elif isinstance(t, Apply):
        yield t.f; yield t.arg
    elif isinstance(t, Case):
        yield t.left; yield t.right
    elif isinstance(t, CaseExpr):
        yield t.scrut; yield t.left; yield t.right
    elif isinstance(t, PlusMap):
        yield t.left; yield t.right
    elif isinstance(t, PhasedPlusMap):
        yield t.left; yield t.right
    elif isinstance(t, NPlusMap):
        for b in t.branches:
            yield b
    elif isinstance(t, Ctrl):
        yield t.body
    elif isinstance(t, ExpInvolution):
        yield t.body
    elif isinstance(t, Capture):
        yield t.term
    elif isinstance(t, CasePar):
        yield t.case
    elif isinstance(t, HandleFamily):
        for u in t.providers:
            yield u
        yield t.client
    # Otherwise no subterms.


def _is_neutral_spine(t: Term) -> bool:
    """Is this a canonical neutral variable spine?

        neutral ::= Var | Apply(neutral, normal_argument)

    Decided from the DERIVATION SHAPE alone -- never from widths, frames,
    fixtures or observed placements. The whole spine is walked before any
    emission, so a non-neutral head buried under applications is refused
    before its argument or head is compiled.

    The `normal_argument` side is enforced by this same guard: compiling an
    inner application runs it again on that application's own head.
    """
    while isinstance(t, Apply):
        t = t.f
    return isinstance(t, Var)


def _ambient_chart(chart, wires, n, logical=None, root=None):
    """A premise-local chart lifted onto its OWN recorded ambient wires.

    A chart that is already ambient is returned as it stands. Nothing is
    inferred: the placement is the artifact's own record for that polarity.

    TRANSPORT first, then whatever the CALLER supplied: a chart that already
    records its factors' link carries it forward, and only a route-less
    premise takes the derivation-selected `root` its consumer read from its
    own record. This rule never chooses between roots itself.
    """
    if chart.space == "ambient":
        if chart.n_qubits != n:
            raise TypeCheckError(
                f"an ambient chart spans {chart.n_qubits} wires, not {n}")
        return chart
    wires = tuple(wires)
    if len(wires) != chart.n_qubits:
        raise TypeCheckError(
            f"the chart is {chart.n_qubits} qubits but its recorded "
            f"placement names {len(wires)} wires {wires}")
    _r = _recorded_root(chart)
    if _r is None:
        _r = root
    f = ChartFactor(factor_id=f"port:{chart.label or 'port'}",
                    source=FactorSource((SourcePortRef(
                        ref=f"port:{chart.label or 'port'}",
                        origin_cut=(chart.label or "port"),
                        path=("port",),
                        root=_r),)),
                    name=chart.label or "port", owner=None,
                    n_qubits=chart.n_qubits, codes=chart.codes,
                    role="residual", logical=logical)
    rep, places = scatter_repart((wires,), n)
    return par_then_repart((f,), rep, n, chart.label or "port",
                           placements=places, kind="scatter")


def _child_root(art, side):
    """The external root an immediate child ALREADY serves.

    A child that is a bound variable merely ROUTED a binding into this slot,
    and its RoutingOnly certificate names that binding: the occurrence it
    serves is the one it brought, not whichever root its consumer happens to
    have in scope. A child with its own chart already carries its link, and a
    nested spine's factors carry theirs. When nothing records one, this
    returns None -- a child outside any branch has no external root, and
    inventing one would put an unrelated occurrence on a branch's payload.
    """
    sb = getattr(art, "selected_boundary", None)
    if sb is not None and not isinstance(sb, str):
        r = _recorded_root(sb.ingress if side == "ingress" else sb.egress)
        if r is not None:
            return r
    cert = getattr(art, "routing", None)
    if cert is not None and cert.owner_id is not None:
        return cert.owner_id
    return None


def _child_factor(chart, wires, name, owner, logical, side, role="operand",
                  root=None, source=None):
    """One immediate child's selected chart, as ONE ordered factor.

    A premise-local chart sits at the child artifact's own recorded placement
    for THIS polarity. A chart that is already AMBIENT is localised from its
    own recorded scatter schedule, so its support is what that schedule
    names -- never the whole register, never the wires whose bits vary.
    Sparse order is carried through untouched.
    """
    if chart.space == "ambient":
        nq, codes, w = localize_scatter(chart)
    else:
        if len(wires) != chart.n_qubits:
            raise TypeCheckError(
                f"{name}: the {side} chart is {chart.n_qubits} qubits but "
                f"its recorded {side} placement names {len(wires)} wires "
                f"{tuple(wires)}")
        nq, codes, w = chart.n_qubits, chart.codes, tuple(wires)
    # TRANSPORT first, then whatever the CALLER supplied. A child outside any
    # branch has no external branch root and records none: that is not an
    # error here, it is simply nothing to link to, and `reaches()` refuses
    # later if someone tries to classify it inside a branch anyway. What is
    # never done is picking a root because one happens to be in scope.
    if source is None:
        _r = _recorded_root(chart)
        if _r is None:
            _r = root
        source = FactorSource((SourcePortRef(
            ref=str(owner), origin_cut=owner,
            path=("operand", name, side), root=_r),))
    return ChartFactor(factor_id=f"operand:{owner}:{name}",
                       source=source,
                       name=name, owner=owner, n_qubits=nq, codes=codes,
                       role=role, logical=logical), w


def _exhaustive_face_source(chart, face, where=""):
    """Retain every presenter source when a face exhausts a routed result.

    The factor identities are the authority. Equal width, dimension, codes,
    or support do not make a proper face exhaustive.
    """
    if face is None or chart.route is None:
        return None
    route_ids = tuple(f.factor_id for f in chart.route.parts)
    face_ids = tuple(face.factor_ids)
    if (len(face_ids) != len(route_ids)
            or set(face_ids) != set(route_ids)):
        return None
    by_id = {f.factor_id: f for f in chart.route.parts}
    refs = []
    seen = set()
    for fid in face_ids:
        factor = by_id[fid]
        if factor.source is None:
            raise ProvenanceError(
                f"{where}result presenter {fid!r} records no source")
        for ref in factor.source.refs:
            if ref.ref in seen:
                continue
            seen.add(ref.ref)
            refs.append(ref)
    return FactorSource(tuple(refs))


def _wrap_result_face(chart, face, factor, placement, cut, pol, where=""):
    """Carry an issued result projection through one explicit wrapper.

    A relational child is wrapped in its recorded row order.  Its face is
    therefore reindexed by code, never replaced by an identity projection.
    The face's semantic alphabet and cut placement remain the issued ones.
    """
    if not face.alphabet:
        raise ProvenanceError(
            f"{where}result face carries no semantic alphabet")
    if face.is_identity_projection() and factor.codes == face.codes:
        labels, sizes = identity_projection(factor.codes)
    else:
        by_code = {code: i for i, code in enumerate(face.codes)}
        missing = tuple(code for code in factor.codes if code not in by_code)
        if missing:
            raise ProvenanceError(
                f"{where}wrapped result rows {missing[:6]} are absent from the "
                "issued result face")
        labels = tuple(face.labels[by_code[code]] for code in factor.codes)
        sizes = [0] * face.n_labels
        for label in labels:
            sizes[label] += 1
        if any(size == 0 for size in sizes):
            raise ProvenanceError(
                f"{where}wrapping the result loses semantic labels "
                f"{tuple(i for i, size in enumerate(sizes) if not size)}")
        sizes = tuple(sizes)
    return CutFace(
        factor_ids=(factor.factor_id,), polarity=pol, cut_id=cut,
        origin_cut=cut, codes=factor.codes,
        placement=tuple(placement), labels=labels,
        n_labels=face.n_labels, alphabet=face.alphabet,
        interface_wires=tuple(face.interface_wires),
        fibre_sizes=sizes, role=factor.role,
        logical=factor.logical, descriptor=factor.descriptor,
        whole_chart=False)


def _compose_result_faces(chart, faces, cut, pol, where=""):
    """Tensor issued child projections without replacing their labels."""
    faces = tuple(faces)
    if not faces:
        return None
    route = chart.route
    if route is None:
        raise ProvenanceError(f"{where}result chart records no route")
    by_id = {factor.factor_id: factor for factor in route.parts}
    factor_ids = tuple(fid for face in faces for fid in face.factor_ids)
    missing = tuple(fid for fid in factor_ids if fid not in by_id)
    if missing:
        raise ProvenanceError(
            f"{where}result faces name absent factors {missing}")
    if len(set(factor_ids)) != len(factor_ids):
        raise ProvenanceError(
            f"{where}result faces repeat a presenter {factor_ids}")
    if any(face.polarity != pol for face in faces):
        raise ProvenanceError(
            f"{where}cannot compose result faces of different polarity")
    if any(not face.alphabet for face in faces):
        raise ProvenanceError(
            f"{where}a result face carries no semantic alphabet")

    codes = concat_codes((face.codes, sum(by_id[fid].n_qubits
                                          for fid in face.factor_ids))
                         for face in faces)
    alphabet = concat_codes((face.alphabet, len(face.interface_wires))
                            for face in faces)
    if all(face.is_identity_projection() for face in faces):
        labels, sizes = identity_projection(codes)
    else:
        labels = (0,)
        for face in faces:
            labels = tuple(prefix * face.n_labels + label
                           for prefix in labels for label in face.labels)
        counts = [0] * len(alphabet)
        for label in labels:
            counts[label] += 1
        sizes = tuple(counts)
    single = by_id[factor_ids[0]] if len(factor_ids) == 1 else None
    composed = CutFace(
        factor_ids=factor_ids, polarity=pol, cut_id=cut, origin_cut=cut,
        codes=codes,
        placement=tuple(w for face in faces for w in face.placement),
        labels=labels, n_labels=code_count(alphabet),
        alphabet=alphabet,
        interface_wires=tuple(
            w for face in faces for w in face.interface_wires),
        fibre_sizes=sizes,
        role=(single.role if single is not None else ""),
        logical=(single.logical if single is not None else None),
        descriptor=(single.descriptor if single is not None else None),
        whole_chart=False)
    composed.check_against(chart, cut, where)
    return composed

def _recorded_root(chart):
    """The external root a chart's own factors already record, or None.

    TRANSPORT ONLY. A lift or an operand pullback re-presents an existing
    semantic occurrence, so it carries that occurrence's link forward. When
    the chart records none -- a route-less atomic child -- this returns None
    and the CALLER must supply the derivation-selected root. No helper picks
    between a branch's source and target roots merely because one is in
    scope: they are different occurrences, and "whichever is available" is
    not a derivation.
    """
    if chart is None or getattr(chart, "route", None) is None:
        return None
    seen = {r.root for f in chart.route.parts if f.source is not None
            for r in f.source.refs}
    seen.discard(None)
    if len(seen) == 1:
        return seen.pop()
    if len(seen) > 1:
        raise TypeCheckError(
            f"chart {getattr(chart, 'label', '?')!r} records factors linked "
            f"to several roots {sorted(map(str, seen))}; a pullback cannot "
            f"choose between them")
    return None


def _slot_wires(perm, offset, w):
    """The ambient wires a width-`w` slot at `offset` names under `perm`.

    Empty when the slot does not fit the register: a boundary wider than the
    register is not placed by this rule, and saying so is better than
    returning a truncated tuple that reads as a placement.
    """
    if w < 0 or offset < 0 or offset + w > len(perm):
        return ()
    return tuple(perm[offset + i] for i in range(w))


def _whole_premise_face(chart, iface_rec, cut, pol, where="", *,
                        result_face=None):
    """Present a routed premise on its recorded interface.

    A constructor-issued result face names the presenters by factor ID.
    Otherwise the premise presents all route factors jointly. The
    operand/residual pattern of a route also occurs in tensor results,
    so it cannot identify a neutral application's proper residual.

    The alphabet belongs to the recorded interface embedding. Express the
    presenters' states on that interface and check coverage in both
    directions.
    """
    if chart is None or iface_rec is None:
        return None
    r = chart.route
    if r is None or (not r.reconstructible and not isinstance(r, JoinRoute)):
        return None
    wires = tuple(iface_rec.ordered_wires)
    alphabet = iface_rec.local_codes
    if not alphabet:
        return None
    n = chart.n_qubits
    indices = (faces_to_indices(chart, result_face, where)
               if result_face is not None else range(len(r.parts)))
    if isinstance(r, JoinRoute):
        # A splice may have permuted the parent rows without losing a single
        # presenter state. Certify this polarity independently and leave the
        # row-to-label projection to split_at_face on the original relation.
        chart.validate_joint()
        if not r.covers_product(indices):
            return None
    pres = [(r.parts[i], tuple(r.placements[i])) for i in indices]
    if not pres:
        return None
    # Every label must have a preimage. Cardinalities disprove impossible
    # full-face projections without enumerating a wide ambient register.
    interface = set(wires)
    # A factor projected onto k of its physical wires contributes at most
    # 2**k distinct labels, even when its full carrier is much larger.
    # Missing interface bits stay constant. This is an upper bound only:
    # the ordinary coverage proof still has to succeed below.
    capacity = _math.prod(min(f.dim, 1 << len(interface.intersection(pl)))
                          for f, pl in pres)
    if capacity < code_count(alphabet):
        return None
    origin_cut = result_face.origin_cut if result_face is not None else cut
    compact = factored_cut_face(pres, wires, alphabet, cut, pol, origin_cut)
    if compact is not None:
        return compact
    alpha = tuple(alphabet)
    if len(set(alpha)) != len(alpha):
        return None
    # joint presenter states, first named factor most significant, each
    # projected onto the interface's recorded coordinates
    joint = [(0, ())]
    for f, pl in pres:
        joint = [(amb | scatter_code(cd, pl, n), cs + (cd,))
                 for amb, cs in joint for cd in f.codes]
    pos = {a: i for i, a in enumerate(alpha)}
    codes, labels = [], []
    for amb, cs in joint:
        sym = gather_code(amb, wires, n)
        if sym not in pos:
            return None                    # the record does not present it
        v = 0
        for (f, _pl), cd in zip(pres, cs):
            v = (v << f.n_qubits) | cd
        codes.append(v)
        labels.append(pos[sym])
    if set(labels) != set(range(len(alpha))):
        return None                        # the record is wider than the rows
    if len(set(codes)) != len(codes):
        return None
    sizes = [0] * len(alpha)
    for L in labels:
        sizes[L] += 1
    return CutFace(
        factor_ids=tuple(f.factor_id for f, _ in pres), polarity=pol,
        cut_id=cut, origin_cut=origin_cut,
        codes=tuple(codes),
        placement=tuple(w for _, pl in pres for w in pl),
        labels=tuple(labels), n_labels=len(alpha), alphabet=alpha,
        interface_wires=wires, fibre_sizes=tuple(sizes),
        whole_chart=False)


def _issue_block_face(chart, plan, main_codes, main_in_block, main_wires,
                      cut, pol):
    """THE Block cut face, from the ANTECEDENT branch projections.

    One rule for both open-sum adapters, at module level so neither can
    diverge from it. Each completed branch's per-polarity projection DEFINES
    its cut alphabet -- its recorded symbols, in its recorded order,
    expressed on the cut coordinates through its own recorded schedule --
    and the branch alphabets are tagged into their sectors and concatenated
    in summand order. The completed Block's rows only VALIDATE bidirectional
    coverage: every row must present exactly the symbol its recorded label
    projects to, and every projected symbol is backed by rows because the
    projection covers its own alphabet. Rows never define, shrink or reorder
    the alphabet, and nothing here searches for the presenting factor by
    overlap or by which bits vary.

    `main_codes` is the occurrence-recorded antecedent main interface, and
    it is REQUIRED: a face issued against nothing would leave a parent label
    with no Block state behind it undetectable.
    """
    if main_codes is None:
        raise UnsupportedFrame(
            f"open sum {pol}: no antecedent main interface was recorded; a "
            f"Block face is validated against the occurrence's own recorded "
            f"interface, never against the rows' first-appearance image")
    f = chart.route.parts[0]
    # THE DEFINED ALPHABET, branch by branch, in summand order.
    alpha, offsets = [], {}
    for blk in plan.branches:
        proj = (blk.ingress_projection if pol == "ingress"
                else blk.egress_projection)
        if proj is None:
            raise UnsupportedFrame(
                f"open sum {pol}: branch {blk.index} carries no completed "
                f"{pol} projection; the antecedent branch projections define "
                f"the alphabet and are required")
        if proj.polarity != pol:
            raise UnsupportedFrame(
                f"open sum {pol}: branch {blk.index} was handed its "
                f"{proj.polarity} projection; the two polarities are "
                f"constructed independently and must not be swapped")
        offsets[blk.index] = len(alpha)
        alpha.extend(branch_cut_symbols(
            proj, plan.tag_bit(blk.index), main_wires, plan.ambient_width,
            f"open sum {pol}, branch {blk.index}: "))
    if len(set(alpha)) != len(alpha):
        raise UnsupportedFrame(
            f"open sum {pol}: two branches present one cut symbol; the "
            f"tagged branch alphabets are not disjoint")
    # THE ROWS VALIDATE. Every Block state must carry exactly the symbol its
    # branch projection recorded for its label -- a row presenting anything
    # else means the fibre leaked onto the cut or the projection lied.
    labels = [None] * code_count(f.codes)
    for blk in plan.branches:
        proj = (blk.ingress_projection if pol == "ingress"
                else blk.egress_projection)
        incl = plan.inclusion(blk.index, pol)
        if len(incl) != len(proj.labels):
            raise UnsupportedFrame(
                f"open sum {pol}: branch {blk.index} includes {len(incl)} "
                f"states but its completed projection records "
                f"{len(proj.labels)} rows")
        for k, p_pos in enumerate(incl):
            sub = gather_code(f.codes[p_pos], main_in_block, f.n_qubits)
            L = offsets[blk.index] + proj.labels[k]
            if not plan.independent_polarities and sub != alpha[L]:
                raise UnsupportedFrame(
                    f"open sum {pol}: branch {blk.index} state {k} presents "
                    f"cut symbol {sub} but its recorded label projects to "
                    f"{alpha[L]}; the rows must confirm the projected "
                    f"alphabet, never redefine it")
            labels[p_pos] = L
    if any(L is None for L in labels):
        raise UnsupportedFrame(
            f"open sum {pol}: a Block state belongs to no branch inclusion; "
            f"the parent is not the ordered exhaustion of its blocks")
    # COVERAGE, against the antecedent main interface. A parent label with
    # no Block state behind it is a hole in the sum, and shrinking the
    # alphabet to fit would hide exactly that.
    missing = list(remaining(main_codes, alpha))
    if missing:
        raise UnsupportedFrame(
            f"open sum {pol}: the occurrence-selected parent presents cut "
            f"symbols {tuple(main_codes)} but the Block covers none of "
            f"{missing}; the alphabet is not shrunk to fit")
    extra = list(remaining(alpha, main_codes))
    if extra:
        raise UnsupportedFrame(
            f"open sum {pol}: the Block presents {extra}, which the "
            f"occurrence-selected parent does not record")
    sizes = [0] * len(alpha)
    for L in labels:
        sizes[L] += 1
    return CutFace(
        factor_ids=(f.factor_id,), polarity=pol, cut_id=cut,
        origin_cut=cut, codes=tuple(f.codes),
        placement=tuple(chart.route.placements[0]),
        labels=tuple(labels), n_labels=len(alpha),
        alphabet=tuple(alpha),
        interface_wires=tuple(main_wires), fibre_sizes=tuple(sizes),
        role=f.role, logical=f.logical, descriptor=f.descriptor,
        whole_chart=False)


def _preflight_open_use_block(plan, ambient_width):
    """Validate EVERY block before the parent gains a command or a phase.

    Names the Block and the branch in every failure. Nothing here mutates
    anything; the caller emits into a scratch circuit and appends only after
    this returns.
    """
    where = "open use-block"
    plan.validate()
    if plan.ambient_width != ambient_width:
        raise UnsupportedFrame(
            f"{where}: the plan is over {plan.ambient_width} wires but the "
            f"target circuit has {ambient_width}")
    tw = tuple(plan.tag_wires)
    if len(set(tw)) != len(tw):
        raise UnsupportedFrame(f"{where}: tag wires {tw} are not injective")
    for w in tw:
        if not (0 <= w < ambient_width):
            raise UnsupportedFrame(
                f"{where}: tag wire {w} is outside a {ambient_width}-wire "
                f"register")
    seen_tags = set()
    for b in plan.branches:
        name = f"{where}, branch {b.index}"
        if b.tag_value in seen_tags:
            raise UnsupportedFrame(
                f"{name}: tag value {b.tag_value} is used twice")
        seen_tags.add(b.tag_value)
        if not (0 <= b.tag_value < (1 << len(tw))):
            raise UnsupportedFrame(
                f"{name}: tag value {b.tag_value} is not representable by "
                f"{len(tw)} tag wire(s)")
        art = b.artifact
        if art is None or b.artifact.selected_boundary is None:
            raise UnsupportedFrame(
                f"{name}: no prepared artifact or selected boundary")
        sb = art.selected_boundary
        if sb.ingress.dim != sb.egress.dim:
            raise UnsupportedFrame(
                f"{name}: the prepared boundary is {sb.ingress.dim} in and "
                f"{sb.egress.dim} out; the two polarities do not balance")
        l2a = tuple(b.local_to_ambient)
        if len(set(l2a)) != len(l2a):
            raise UnsupportedFrame(
                f"{name}: local_to_ambient {l2a} is not injective")
        for w in l2a:
            if not (0 <= w < ambient_width):
                raise UnsupportedFrame(
                    f"{name}: local_to_ambient names wire {w}, outside a "
                    f"{ambient_width}-wire register")
        if set(l2a) & set(tw):
            raise UnsupportedFrame(
                f"{name}: its placement {l2a} overlaps the tag wires {tw}")
        if set(l2a) & set(plan.spectators):
            raise UnsupportedFrame(
                f"{name}: its placement {l2a} reaches a spectator "
                f"{sorted(set(l2a) & set(plan.spectators))}")
        n_local = art.circuit.n_qubits if art.circuit is not None else len(l2a)
        if len(l2a) != n_local:
            raise UnsupportedFrame(
                f"{name}: local_to_ambient names {len(l2a)} wires for a "
                f"{n_local}-qubit prepared circuit")
        for cmd in art.cmds:
            idx = [q.index[0] for q in cmd.qubits]
            for w in idx:
                if not (0 <= w < len(l2a)):
                    raise UnsupportedFrame(
                        f"{name}: command {cmd.op.type.name} uses branch wire "
                        f"{w}, which local_to_ambient does not record")
            mapped = [l2a[w] for w in idx]
            if len(set(mapped)) != len(mapped):
                raise UnsupportedFrame(
                    f"{name}: command {cmd.op.type.name} would receive a "
                    f"physical wire twice (mapped {mapped})")
            if set(mapped) & set(tw):
                raise UnsupportedFrame(
                    f"{name}: command {cmd.op.type.name} would touch the "
                    f"outer tag wire(s) {sorted(set(mapped) & set(tw))}")
        if art.circuit is not None:
            lk = leakage(sb.ingress, art.unitary, sb.egress)
            if lk >= 1e-10:
                raise UnsupportedFrame(
                    f"{name}: the prepared branch leaks {lk:.3e} out of its "
                    f"own selected boundary; it cannot be blocked")
    return True


def _emit_open_use_block(circuit, plan):
    """Emit an open sum DIRECTLY from its completed-branch Block.

    Every block is validated first, then built into a SCRATCH circuit which is
    appended only on success, so a malformed later branch cannot leave the
    parent half-written. No Align, no A_pre/A_post: the plan's charts already
    satisfy the block equation, and adding transport here would be a
    heuristic covering a defect rather than a repair.

    An inactive resource receives no gate -- its contribution is the identity
    -- and each branch's circuit-global phase is discharged exactly once, at
    its own tag value.
    """
    _preflight_open_use_block(plan, circuit.n_qubits)
    scratch = Circuit(circuit.n_qubits)
    tw = list(plan.tag_wires)
    for b in plan.branches:
        # A branch with no commands contributes the identity. Emitting the
        # tag X-flip/unflip pair around nothing would add two redundant gates
        # per empty arm without changing the semantics.
        if b.artifact.cmds:
            _emit_nway_controlled(scratch, tw, b.tag_value, b.artifact.cmds,
                                  (lambda l2a: (lambda w: l2a[w]))(
                                      tuple(b.local_to_ambient)))
        # The recorded commands omit the branch circuit's global phase, so it
        # is promoted here, once, to a relative phase on that branch's sector.
        _discharge_branch_phase(scratch, tw, [b.tag_value], b.artifact.phase)
    circuit.append(scratch)
    return plan


def _has_boundary_rule(t: Term) -> bool:
    """Terms whose selected boundary is NOT simply their frames.

    `Apply` builds the accumulated variable-spine chart, `Pair` the Par of
    its children, `LetPair` the Splice of its producer with its TenPacked
    body. Every other term defaults, and says so. Listing them here is what
    makes the default explicit: an occurrence in this set that records
    nothing is a rule that failed to fire, and is rejected rather than
    quietly defaulted.
    """
    return isinstance(t, (Apply, Pair, LetPair, Seq))


# ---------------------------------------------------------------------------
# Retained fragments: composition through INTERNAL open ports.
#
# A captured computation (Capture) or an exported higher-order extra
# (HandleFamily) is compiled ONCE, with its hole/binder abstract, into a
# scratch register, and then kept -- not as an opaque block to be appended,
# but as its ordered command list over identified scratch LINES. Each line
# is a physical scratch qubit; its input end and output end are the
# fragment's ports. A port is CONNECTED by binding its line to a main-register
# physical wire: the computation's context at creation, the hole's answer
# when the continuation is applied, the result when it is read. A command
# is emitted onto the main circuit only when every line it touches is bound
# AND every earlier command on those lines has been emitted, so the
# consumer's gates on a connected line fall between the fragment's upstream
# and downstream gates exactly where the data flow puts them (x -> H -> Z ->
# H for `let (p,k) = d(λh. H(h(H x))) in k (Z p)`). Capture itself therefore
# emits nothing: it is a statement about which ends are connected.
# ---------------------------------------------------------------------------

class _RetainedFragment:
    """Commands over scratch lines, flushed by line liveness."""

    __slots__ = ("cmds", "lines", "phase", "n", "live", "emitted",
                 "phase_done", "label", "context", "lineage", "binder_ports",
                 "handle_lines", "iface_calls", "carried_targets",
                 "port_views", "proxy_exports", "frozen_in", "iface_hosts")

    def __init__(self, cmds, phase, n_scratch, label):
        self.cmds = list(cmds)
        self.lines = [tuple(q.index[0] for q in c.qubits) for c in self.cmds]
        self.phase = float(phase)
        self.n = int(n_scratch)
        self.live = {}                      # scratch line -> main wire
        self.emitted = [False] * len(self.cmds)
        self.phase_done = False
        self.label = label
        self.context = ()
        self.lineage = {}
        self.binder_ports = {}
        self.handle_lines = frozenset()   # scratch lines of outer handles
        # calls of the ENCLOSING handled interfaces inside this value:
        # (interface, lines delivered into its argument port, result lines)
        self.iface_calls = ()
        # deliveries into ENCLOSING ports an outer value (merged into this
        # one) owed: scratch line -> (context function, index); they become
        # this value's port targets when its record is issued
        self.carried_targets = {}
        # scope imports settled when the value is connected: the final cells
        # (scratch lines or None) of each enclosing port table the value's
        # body delivered into, the extras its calls of enclosing providers
        # produced (("lines", scratch) or ("frozen", leaf)), and the records
        # it froze
        self.port_views = {}
        self.proxy_exports = ()
        self.frozen_in = {}
        # pid -> the enclosing interface a proxy of this value's own
        # sub-compilation stood for (to re-host its frozen exports)
        self.iface_hosts = {}

    def bind(self, scratch, main, where=""):
        prev = self.live.get(scratch)
        if prev is not None and prev != int(main):
            raise ProvenanceError(
                f"{where}{self.label}: scratch line {scratch} is already "
                f"connected to main wire {prev}, not {main}")
        self.live[scratch] = int(main)

    def _ready(self, i):
        ls = self.lines[i]
        if any(l not in self.live for l in ls):
            return False
        lset = set(ls)
        for j in range(i):
            if not self.emitted[j] and lset & set(self.lines[j]):
                return False
        return True

    def flush(self, circ):
        """Emit every command whose lines are all connected, in an order
        that preserves the per-line order of the original compilation."""
        emitted, progressed = 0, True
        while progressed:
            progressed = False
            for i, cmd in enumerate(self.cmds):
                if not self.emitted[i] and self._ready(i):
                    circ.add_gate(cmd.op, [self.live[l] for l in self.lines[i]])
                    self.emitted[i] = True
                    emitted += 1
                    progressed = True
        if not self.phase_done and self.phase != 0.0:
            circ.add_phase(self.phase)
            self.phase_done = True
        return emitted

    def pending(self):
        return [i for i, e in enumerate(self.emitted) if not e]


@dataclass
class _FragCont:
    """A function VALUE realized by a retained fragment: applying it binds
    `in_lines` to the argument's wires and reads the result off `out_lines`;
    `carrier` is the [dom | cod] layout reserved for it in the main register
    (the key consumers find it by, and where it is forced if never applied)."""
    frag: _RetainedFragment
    in_lines: tuple
    out_lines: tuple
    dom: object
    cod: object
    carrier: tuple
    label: str
    # When the value's parameter is an arrow applied directly once inside
    # it, the hole's recorded ports: the question (lines the computation
    # hands to its parameter, live after the upstream flush) and the answer
    # (the lines it reads the parameter's result from).
    hole_question: tuple = ()
    hole_answer: tuple = ()
    # Input lines the value's body delivered into a port of a context
    # function (λh. k (h p) hands the hole's answer to k): scratch line ->
    # (context variable, index into its bundle). Connecting such a line is a
    # port delivery in the enclosing table, not a scratch binding.
    port_targets: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PlacedResult:
    """A placed component: a REFERENCE to the producer's authoritative
    CutFace -- (occurrence, side, factor_id) -- plus its declared type. The
    artifact's face and chart are the one placement authority; both are
    transported together at materialization."""
    occurrence: int
    side: str
    factor_id: str
    type: object


@dataclass(frozen=True)
class RetainedResult:
    """A retained component: a typed value identity bound in the value
    environment under `handle_key`; its open ports and captured context
    live in the compilation's private fragment. No placement."""
    value_id: str
    type: object
    handle_key: tuple


@dataclass(frozen=True)
class TensorResult:
    left: object
    right: object
    type: object


def _result_leaves(tree):
    if isinstance(tree, TensorResult):
        return _result_leaves(tree.left) + _result_leaves(tree.right)
    return [tree]


def _result_all_placed(tree):
    return all(isinstance(x, PlacedResult) for x in _result_leaves(tree))


def _resolve_placed(artifact, placed, where=""):
    """The placed component's wires from the artifact's own issued face and
    chart: faces_to_indices by factor identity, check_against for placement
    and alphabet. Resolves in the artifact's current coordinates."""
    if artifact.occurrence != placed.occurrence:
        raise ProvenanceError(
            f"{where}the result component was issued at occurrence "
            f"{placed.occurrence}, not {artifact.occurrence}")
    faces = artifact.result_faces or {}
    face = faces.get(placed.factor_id)
    if face is None:
        raise ProvenanceError(
            f"{where}the issuing occurrence carries no result face for "
            f"factor {placed.factor_id!r}")
    chart = (artifact.selected_boundary.egress if placed.side == "egress"
             else artifact.selected_boundary.ingress)
    face.check_against(chart, artifact.cut_id, where)
    idx = faces_to_indices(chart, face, where or "placed result")
    wires = tuple(w for i in idx for w in chart.route.placements[i])
    if tuple(face.placement) != wires:
        raise ProvenanceError(
            f"{where}the face is placed on {face.placement} but the chart "
            f"schedules its factor on {wires}")
    if len(wires) != width(placed.type):
        raise ProvenanceError(
            f"{where}the placed component resolves to {len(wires)} wires "
            f"for a {width(placed.type)}-wide type")
    return wires


@dataclass(frozen=True)
class ContinuationResult:
    """The typed result tree a continuation occurrence RETURNS. For a
    capture:

        Tensor(Placed(P), Retained(Q -o R))

    `logical` is P (x) (Q -o R). The PLACED component is a REFERENCE to the
    issuing occurrence's canonical result face -- (occurrence, side,
    factor_id) -- never a copy of its placement: the artifact's face and
    egress chart are the one authority, and both are transported together
    when pending routing is materialized, so the same factor resolves to
    the live line's coordinate before and after (`resolve_placed`). The
    RETAINED component is a stable value identity with its type: the
    continuation bound in the value environment under `handle_key`, with no
    ambient placement and no wire. The live fragment behind it stays
    private to the compilation."""
    logical: object
    tree: object

    # convenience views of the capture shape (left placed, right retained)
    @property
    def placed_type(self):
        return self.tree.left.type

    @property
    def retained_type(self):
        return self.tree.right.type

    @property
    def placed_factor_id(self):
        return self.tree.left.factor_id

    @property
    def handle_key(self):
        return self.tree.right.handle_key

    def resolve_placed(self, artifact, where=""):
        return _resolve_placed(artifact, self.tree.left, where)


@dataclass
class _HandledIface:
    """The client-side view of provider i inside a HandleFamily: bound in the
    term environment under the interface's name. A call through it runs the
    provider and exports K_i; a value use materializes the provider's own
    [A_i | B_i] carrier."""
    index: int
    provider: object
    a_ty: object
    b_ty: object
    k_ty: object
    exports: list
    # the cut of the call that issued the extra (its receipt), when known
    export_cut: object = None

    def export(self, wires, where="", cut=None):
        """The extra as PLACED data lines."""
        if self.exports[self.index] is not None:
            raise ProvenanceError(
                f"{where}HandleFamily: interface {self.index} exported its "
                f"extra twice")
        self.exports[self.index] = tuple(int(w) for w in wires)
        self.export_cut = cut

    def export_retained(self, fc, where="", cut=None):
        """The extra as a RETAINED value (a handle)."""
        if self.exports[self.index] is not None:
            raise ProvenanceError(
                f"{where}HandleFamily: interface {self.index} exported its "
                f"extra twice")
        self.exports[self.index] = fc
        self.export_cut = cut


def _is_handled_tree(v) -> bool:
    if isinstance(v, _HandledIface):
        return True
    return (isinstance(v, Pair) and _is_handled_tree(v.fst)
            and _is_handled_tree(v.snd))


def _handled_tree_width(v) -> int:
    if isinstance(v, _HandledIface):
        return width(v.a_ty) + width(v.b_ty)
    return _handled_tree_width(v.fst) + _handled_tree_width(v.snd)


def compile_with_artifacts(term: Term, *, materialize: bool = False,
                           explain: bool = False, env: Env = None, rewrite: bool = False,
                           clean_workspace: int | None = None):
    """`compile`, plus every occurrence artifact produced along the way.

    Two occurrences of the same AST object appear as two artifacts at two
    offsets, which is what a splice needs and what `id()`-keyed recording
    could not express.
    """
    out = {}
    res = compile(term, materialize=materialize, explain=explain, env=env, rewrite=rewrite,
                  clean_workspace=clean_workspace, _artifact_sink=out)
    return res, out.get("artifacts", [])


def _compile_ordinary_leaf(term: Term, *, records=None) -> Compiled:
    """Emit an ordinary leaf without redispatching it to the cut graph."""
    return compile(term, _ordinary_leaf=True, _artifact_sink=records)


class _LocalBlock(NamedTuple):
    """Read-only input to placement. All occurrence evidence stays local."""
    circuit: Circuit
    perm: WirePerm
    input_frame: Frame
    output_frame: Frame
    placed: object


def _local_block(term, *, ordinary_leaf=False):
    def build():
        records = None if not ordinary_leaf and _requires_cutgraph(term) else {}
        sub = (_compile_ordinary_leaf(term, records=records) if ordinary_leaf
               else compile(term, materialize=False, _artifact_sink=records))
        local = _LocalBlock(sub.circuit, sub.perm, sub.input_frame, sub.output_frame,
                            (records or {}).get("placed_exchanges"))
        weight = sub.circuit.n_gates + sub.circuit.n_qubits
        if any(f is None or f.ports or not _first_order(f.logical)
               for f in (sub.input_frame, sub.output_frame)):
            weight = None
        return local, weight

    return local_template(term, "leaf" if ordinary_leaf else "block", build)


def _prefer_cheaper_rewrite(compiler):
    """Publish the circuit and artifacts from the same successful attempt."""
    @wraps(compiler)
    def checked(term, *, rewrite=False, _artifact_sink=None, **options):
        if not rewrite:
            return compiler(term, _artifact_sink=_artifact_sink, **options)

        from compile.rewrite_cost import CircuitCost

        changed = []
        candidate_artifacts = {} if _artifact_sink is not None else None
        try:
            candidate = compiler(term, rewrite=True, _rewrite_changes=changed,
                                 _artifact_sink=candidate_artifacts, **options)
        except (TypeCheckError, ProvenanceError, UnsupportedFrame, AlignError, NotImplementedError):
            return compiler(term, _artifact_sink=_artifact_sink, **options)

        if changed:
            audits = (_CS_PLANNED, _CS_EXECUTED, _CS_UNSUPPORTED, _USE_BLOCK_OBSERVED)
            candidate_audits = [list(audit) for audit in audits]
            original_artifacts = {} if _artifact_sink is not None else None
            original = compiler(term, _artifact_sink=original_artifacts, **options)
            if CircuitCost().choose(original, candidate) is original:
                if _artifact_sink is not None:
                    _artifact_sink.update(original_artifacts)
                return original
            for audit, saved in zip(audits, candidate_audits):
                audit[:] = saved

        if _artifact_sink is not None:
            _artifact_sink.update(candidate_artifacts)
        return candidate

    return checked


def _with_workspace(compiler):
    """Plan clean resources exactly once, after composition and cost selection."""
    @wraps(compiler)
    @analysis_scope
    def planned(term, *, clean_workspace=None, **options):
        if clean_workspace is None:
            return compiler(term, **options)
        if type(clean_workspace) is not int or clean_workspace < 0:
            raise ValueError("clean_workspace must be a nonnegative integer")
        from compile.clean_workspace import synthesize
        from compile.uniform_scope import uniform_scopes

        prepared = uniform_scopes(term)
        if prepared is not term:
            assert_well_typed(term)
        result = compiler(prepared, **options)
        final = synthesize(result, clean_workspace)
        sink = options.get("_artifact_sink")
        if sink is not None and final.perm != result.perm:
            from core.perm import inverse
            motion = compose(inverse(final.perm), result.perm)
            sink["artifacts"] = _transport_artifacts(sink["artifacts"], motion)
        return final

    return planned


def _prefer_specialization(compiler):
    """Specialize known providers once, then price alternative implementations.

    A provider with a certified inverse has a canonical scope presentation.
    Keep label transport and open-cut fusion optional. Neither transformation
    is needed to identify a provider and neither is guaranteed to save gates.
    """
    @wraps(compiler)
    @analysis_scope
    def checked(term, *, rewrite=False, _artifact_sink=None, **options):
        if (not rewrite or _CS_COMPILE_DEPTH.get() or options.get("env") is not None
                or any(name.startswith("_") for name in options)):
            return compiler(term, rewrite=rewrite, _artifact_sink=_artifact_sink, **options)

        from compile.clean_workspace import cheaper_executable
        from compile.cutgraph import CutGraphRefusal, root_domains
        from compile.specialization import fuse_open_cuts, specialize_program, transport_labels
        from compile.signed_sums import needs_sectors

        declined = (TypeCheckError, ProvenanceError, UnsupportedFrame, AlignError,
                    CutGraphRefusal, RuntimeError, ValueError)
        # Protect the source interface, including the question/answer slots
        # of a function returned by a morphism.
        domains = root_domains(term) if _requires_cutgraph(term) or needs_sectors(term) else None
        try:
            normalized = specialize_program(term)
        except declined:
            normalized = term

        incumbent = None
        if normalized is not term:
            records = {} if _artifact_sink is not None else None
            try:
                entry, exit_frame = select_frames(term)
                result = compiler(normalized, rewrite=True, _artifact_sink=records,
                                  _public_domains=domains, **options)
                if (frames_agree(entry, result.input_frame) and
                        frames_agree(exit_frame, result.logical_output_frame())):
                    if records is not None:
                        _artifact_sink.update(records)
                    if result.log is not None:
                        result.log.append("Selected closed specialization before rewriting")
                    incumbent, term = result, normalized
            except declined:
                # The source may still compile even if a recovered scope
                # cannot be lowered. A fresh root resets the trial's audits.
                pass
        if incumbent is None:
            incumbent = compiler(term, rewrite=True, _artifact_sink=_artifact_sink, **options)

        audits = (_CS_PLANNED, _CS_EXECUTED, _CS_UNSUPPORTED, _USE_BLOCK_OBSERVED)
        for rule, description in ((transport_labels, "label transport"),
                                  (fuse_open_cuts, "open cut fusion")):
            try:
                alternative = rule(term)
            except declined:
                continue
            if alternative is term:
                continue

            saved = [list(audit) for audit in audits]
            records = {} if _artifact_sink is not None else None
            try:
                trial = compiler(alternative, rewrite=True, _artifact_sink=records,
                                 _public_domains=domains, **options)
                if (frames_agree(incumbent.input_frame, trial.input_frame)
                        and frames_agree(incumbent.logical_output_frame(),
                                         trial.logical_output_frame())
                        and cheaper_executable(trial, incumbent)):
                    if records is not None:
                        _artifact_sink.update(records)
                    if trial.log is not None:
                        trial.log.append(f"Selected {description} after final routing cost")
                    incumbent = trial
                    continue
            except declined:
                pass
            for audit, previous in zip(audits, saved):
                audit[:] = previous
        return incumbent

    return checked


# Keep the incumbent directly available as compile.__wrapped__. Both
# entries establish an analysis scope, nested uses reuse the outer one.
@_prefer_specialization
@_with_workspace
@_prefer_cheaper_rewrite
@_root_scoped_emission
def compile(term: Term, *, materialize: bool = False, explain: bool = False,
            env: Env = None, rewrite: bool = False, clean_workspace: int | None = None,
            _rewrite_changes=None, _artifact_sink=None, _public_domains=None,
            _prov_scope: "ProvenanceScope" = None,
            _branch_parameter: "BranchParameter" = None,
            _typed_env: dict = None,
            _port_roots: dict = None,
            _already_normalized: bool = False,
            _track_binders: tuple = (),
            _track_env: tuple = (),
            _fragments_in: dict = None,
            _ordinary_leaf: bool = False) -> Compiled:
    """Pass clean_workspace=N to enable final guarded synthesis with up to
    N clean wires outside the carrier. None retains the existing emission.
    Zero enables only the alternatives requiring no extra wires.

    `_prov_scope` is INTERNAL. A public compile mints exactly one
    ProvenanceScope root; nested branch preparation passes a child of the
    enclosing occurrence's scope so its identities are transitive descendants
    rather than a second, unrelated universe.

    `_typed_env` is INTERNAL too: the branch-local VIEW of resources the
    enclosing derivation already owns, keyed by the name `env` uses. A plain
    `env={name: wires}` says only where a resource sits, so this compilation
    would mint a fresh owner for it and the resource inside would not be the
    resource outside. When a typed view is handed down, its owner and its
    introduction lineage are ADOPTED here rather than re-established later by
    matching a name, a type, a dimension, an encoding or a wire."""
    # Passing the empty environment must not change the calling convention.
    # Nested compilation has an explicit scope even without free variables.
    if env is not None and not env and _prov_scope is None and _fragments_in is None:
        env = None
    # Check for Feedback - not currently supported
    if _contains_feedback(term):
        raise NotImplementedError(
            "Feedback terms are not currently supported. "
            "The Feedback constructor exists for future use but has no compilation path."
        )
    if rewrite:
        from compile.rewrite_protocol import rewrite_program
        assert_well_typed(term)

        def apply_rewrites(original):
            rewritten = rewrite_program(original)
            if rewritten is not original and _rewrite_changes is not None:
                _rewrite_changes.append(True)
            return rewritten

        term = apply_rewrites(term)

    # Keep the two source faces visible to the algebraic rewriter.
    # Lowering only one leg first can destroy its inverse certificate.
    if env is None and _prov_scope is None and not _requires_cutgraph(term):
        from compile.linear_wiring import schedule_wiring
        term = schedule_wiring(term)
    cutgraph_term = None
    public = env is None and _fragments_in is None and _prov_scope is None
    if public:
        cutgraph_term = _cutgraph_input(term, _already_normalized)

    # Normalize: substitute LetPair bindings, mirroring OCaml elaboration.
    # This ensures Case branches contain no free variables before type-checking.
    if cutgraph_term is None and not _already_normalized:
        term = _normalize(term)
        if rewrite:
            term = apply_rewrites(term)
        term = _coherent_sharing_or_endpoint(term)

    signed = False
    if cutgraph_term is None:
        assert_well_typed(term)
        _assert_first_order_sum_payloads(term)
        if public and _signed_root(term):
            # A body rotation only places the result. Connect the question
            # ports while the binder and every operand are still available.
            cutgraph_term = term
            signed = True

    if cutgraph_term is not None:
        if _ordinary_leaf:
            raise UnsupportedFrame(
                f"ordinary leaf {type(term).__name__} requires the typed cut graph")
        from compile.cutgraph import compile_cutgraph
        cuts = [] if _artifact_sink is not None else None
        from compile.signed_sums import needs_sectors, compile_sectors
        args = dict(materialize=materialize, explain=explain,
                    artifacts=cuts, public_domains=_public_domains)
        if needs_sectors(cutgraph_term) or (
                signed and _plus_with_lolli_anywhere(type_of(term)[1])):
            res = compile_sectors(cutgraph_term, **args)
        else:
            res = compile_cutgraph(cutgraph_term, **args)
        if _artifact_sink is not None:
            # one compilation supplies the operator and its evidence: the root
            # artifact carries the charts the lowering issued, the others the
            # issued cut receipts
            _artifact_sink.setdefault("artifacts", []).append(Artifact(
                term=term, occurrence=0, offset=0,
                input_frame=res.input_frame, output_frame=res.output_frame,
                perm_at_exit=tuple(res.perm.new_to_old),
                cut_id=("cutgraph", "root"),
                selected_boundary=res.selected_boundary))
            _artifact_sink["artifacts"].extend(cuts)
        return res

    dom, cod = type_of(term)

    # For terms with encode/decode, we always need 2 wires (Q=1, I+I=2).
    # Even if roundtrip Q→Q has width 1, internally we need 2 wires.
    if False:   # superseded: allocation_width handles encode/decode structurally
        n = 2
    else:
        # Compute internal width needed for higher-order terms
        # One authority for the register width, shared with select_frames.
        # No fail-open fallback: if the emitter cannot select frames we stop.
        try:
            _sel_in, _sel_out = select_frames(term)
        except UnsupportedFrame:
            raise                      # dedicated error, surfaced verbatim
        except Exception as _e:
            raise TypeCheckError(
                f"cannot select boundary frames for {type(term).__name__}: "
                f"{_e}")
        n = max(allocation_width(term, env),
                _sel_in.n_qubits, _sel_out.n_qubits)
        # When env is supplied (sub-compile of open PlusMap branches), it may
        # reference physical wire positions beyond the term's declared width.
        # Make sure the circuit is large enough.
        if env:
            for phys_list in env.values():
                for phys in phys_list:
                    if phys + 1 > n:
                        n = phys + 1

    # --- public Lam-root allocation == selected carrier --------------------
    # A function VALUE is its wire bundle: at a public compilation root
    # (closed, no surrounding env) whose term is a Lam, the register IS the
    # wA+wB carrier that select_frames chose. (+) introduces its tag and
    # prescribed block/padding coordinates, but those are already inside the
    # selected carrier, so any allocation beyond it is allocator drift --
    # refused here, BEFORE the circuit is created or mutated, instead of
    # surviving to finalization as a root 'fn_layout' residual. Scope:
    #   * Apply/Cup/Cap-rooted artifacts keep their emission-determined
    #     function-layout workspace (the certified beta-boundary residual
    #     mechanism, test_nf1_partS_beta_boundary) -- not touched;
    #   * first-order root drift keeps failing via Invariant W below;
    #   * sub-compiles with an env carry typed outer-context coordinates;
    #   * open roots carry free-variable context;
    #   * the legacy EncodeQubit/DecodeQubit ancilla policy is excluded.
    if (env is None and isinstance(term, Lam)
            and n > max(_sel_in.n_qubits, _sel_out.n_qubits)):
        from typing_.check import _free_var_width as _fvw_root
        if _fvw_root(term) == 0 and _requires_cutgraph(term):
            # a function value IS its carrier; the width heuristic counts a
            # retained value's function type as lines it never takes before
            # its export, so the carrier is the register
            n = max(_sel_in.n_qubits, _sel_out.n_qubits)
        elif _fvw_root(term) == 0 and not _contains_encode_decode(term):
            raise TypeCheckError(
                f"public-root allocation of {n} qubits exceeds the selected "
                f"boundary carrier ({_sel_in.n_qubits} in / "
                f"{_sel_out.n_qubits} out) for {type(term).__name__}: "
                f"a Lam value is exactly its carrier wire bundle, so this "
                f"drift is refused before emission rather than recorded as "
                f"a root 'fn_layout' residual.")

    # --- derivation-selected frame recording -------------------------------
    # The typed term IS the derivation: the emitter handling each constructor
    # selects and RECORDS its boundary frames, sectors and ports here.
    # Downstream compilation transports or aligns what was recorded; it must
    # never reconstruct embeddings, sectors, ports or payload locations from
    # type_of. Keyed by id(subterm) so producer and consumer frames at a
    # splice stay independently addressable (checkpoint 2 consumes these).
    # Keyed by OCCURRENCE, not by id(subterm): the same AST object may appear
    # twice at different offsets, and id() would collapse the two derivations
    # into one entry. Each entry into `go` takes the next sequence number, so
    # producer and consumer at a splice stay independently addressable.
    frame_registry = {}
    _occurrence = [0]

    def _record_frames(occ, t_, fin, fout, in_ports=(), out_ports=()):
        frame_registry[occ] = (type(t_).__name__, fin, fout,
                               tuple(in_ports), tuple(out_ports))
        return fin, fout

    def _lam_effective_egress(t_, body_art):
        """A lambda's EFFECTIVE egress is its [dom | cod] carrier with the
        body's effective egress (the chart the body actually places, cut
        transports included) at the cod positions; the selection made before
        the body ran (`select_frames`) is the allocation-time view, this is
        the emitted one. Used when the body's chart is a chart of the cod on
        exactly the cod wires."""
        if body_art is None or body_art.output_frame is None:
            return
        bo = body_art.output_frame
        wB = width(t_.cod)
        if bo.n_qubits != wB or code_count(bo.codes) != semantic_dim(t_.cod):
            return
        from compile.frames import tensor_frame as _tf
        car = _tf(canonical_frame(t_.dom), bo, label="lam carrier")
        _frame_override[_cur_occ[0]] = Frame(
            logical=type_of(t_)[1], n_qubits=car.n_qubits, codes=car.codes,
            expr=car.expr, label="lam carrier (effective)", ports=car.ports)

    def _select_default_frames(t_):
        """Delegates to the single module-level `select_frames`.

        There is deliberately no second copy of the selection policy here:
        the allocator and the emitter must agree by construction, and a
        duplicated policy is how they drift apart.
        """
        return select_frames(t_)

    def go(t: Term, offset: int = 0, env: Env = None, *, is_value: bool = False):
        """Emit `t` and return its EFFECTIVE artifact for this occurrence."""
        occ = _occurrence[0]
        _occurrence[0] += 1
        # Minted per VISIT, so two occurrences of one AST object never share a
        # cut lineage. Identity of the term object is deliberately not used.
        # Forked per VISIT from the compile-scoped namespace, so two
        # occurrences of one AST object never share a cut lineage and two
        # sibling subcompiles cannot collide.
        _cut_ids[occ] = _prov.fork().cut()
        try:
            fin, fout = select_frames(t)
        except UnsupportedFrame:
            raise
        except Exception as _e:
            raise TypeCheckError(
                f"cannot select boundary frames for {type(t).__name__}: {_e}")
        entry = tuple(p.new_to_old)
        _n0, _ph0 = circ.n_gates, float(circ.phase)
        prev_occ = _cur_occ[0]
        _cur_occ[0] = occ
        try:
            _go_body(t, offset, env, is_value=is_value,
                     parent_in=fin, parent_out=fout)
        finally:
            _cur_occ[0] = prev_occ
        _n_emitted = circ.n_gates - _n0
        _phase_delta = float(circ.phase) - _ph0
        # An emitter may report a TRANSPORTED output frame (Seq after Align);
        # that effective frame, not the selected one, is what propagates.
        # An open sum additionally reports its INGRESS: its main placement is
        # selected around owned context at emission time, so the default
        # selection made before the body ran is not where the interface
        # actually sits. The two sides are overridden independently.
        fout = _frame_override.pop(occ, fout)
        fin = _frame_in_override.pop(occ, fin)
        # The selected boundary is resolved HERE, per occurrence, before the
        # artifact exists -- never left as a description for the root to
        # interpret. An occurrence whose term has a selected-boundary rule
        # must have recorded one; otherwise a rule that silently failed to
        # fire would be indistinguishable from the ordinary default.
        # ORDER: build and validate the routing certificate, resolve the
        # boundary completely, then build the Artifact carrying it.
        _rc = _routing_sink.pop(occ, None)
        _exit0 = tuple(p.new_to_old)
        if _rc is not None:
            _rc = RoutingOnly(perm_at_entry=entry, perm_at_exit=_exit0,
                              n_cmds=_n_emitted, phase_delta=_phase_delta,
                              **_rc)
            _rc.validate(f"occurrence {occ}: ")
        _sb = _boundary_sink.pop(occ, None)
        # ROOT-SCOPED: the parameter is consumed only by the occurrence it was
        # issued for. A nested Var never sees it.
        if _rc is not None and occ == 0 and _branch_parameter is not None:
            _sb = _var_boundary(t, _rc, _branch_parameter, entry, _exit0,
                                offset, _cut_ids[occ], len(p.new_to_old))
        elif _sb is None:
            if _has_boundary_rule(t):
                raise TypeCheckError(
                    f"{type(t).__name__} has a selected-boundary rule but "
                    f"recorded no boundary for occurrence {occ}; a missing "
                    f"rule must not fall through to the frame default "
                    f"(docs/COMPILER_INVARIANTS.md)")
            _sb = SelectedBoundary.from_frames(fin, fout)
        elif isinstance(_sb, str):
            # An explicit request for the default, with the reason recorded.
            _sb = SelectedBoundary.from_frames(fin, fout, origin=_sb)
        # The two placements, derived SEPARATELY. The egress is the slot this
        # occurrence leaves its result on; the ingress is where its input
        # arrived, which for a term that CLAIMS a slot (Var binding a context
        # resource, Seq inheriting its producer's) is not the entry naming of
        # that slot -- those emitters record their own and the default is
        # used otherwise.
        _exit = tuple(p.new_to_old)
        # The slot an occurrence LEAVES its result on. An emitter that knows
        # better records it: an open sum's result sits on its main
        # coordinates, and the context beside it was carried, not produced.
        _egr_w = _egress_sink.pop(occ, None)
        if _egr_w is None:
            _egr_w = _slot_wires(_exit, offset, fout.n_qubits)
        _ing_w = _placement_sink.pop(occ, None)
        if _ing_w is None:
            _ing_w = _slot_wires(entry, offset, fin.n_qubits)
        # THE interface records. An emitter that transported or re-placed its
        # effective Frame issues them; otherwise the occurrence's interface is
        # its own selected slot, which is a recorded placement too.
        # The emitter records WHICH COORDINATES its interface occupies; the
        # codes come from the occurrence's own effective frame. Separating
        # the two is what keeps the record from having to agree with a frame
        # it was not built from.
        # Each entry is (ordered wires, inherited record or None). The wires
        # are the placement the emitter selected; the inherited record, when
        # present, is the child interface this one continues, and its origin
        # is carried forward so a transported interface never looks freshly
        # selected here.
        _sink_in, _sink_out = _interface_sink.pop(occ,
                                                  ((None, None), (None, None)))
        _reg_now = len(p.new_to_old)

        def _iface(frame, ws, pol, inherited=None):
            if ws is None or frame.n_qubits not in (len(ws), _reg_now):
                return None
            return interface_from_frame(
                frame, ws, _reg_now, cut_id=_cut_ids[occ], polarity=pol,
                origin_cut=(inherited.origin_cut if inherited is not None
                            else None),
                where=f"occurrence {occ} {pol}: ")

        _w_in, _inh_in = _sink_in
        _w_out, _inh_out = _sink_out
        _ifc_in = _iface(fin, _w_in if _w_in is not None else _ing_w,
                         "ingress", _inh_in)
        _ifc_out = _iface(fout, _w_out if _w_out is not None else _egr_w,
                          "egress", _inh_out)
        # A ROUTE-LESS premise gets an exhaustive atomic face, minted here
        # from the compilation's own provenance scope. Its codes and its
        # placement are then used to VALIDATE that presentation, never to
        # discover it.
        _face_in, _face_out = _face_sink.pop(occ, (None, None))
        _lp_face_in, _lp_face_out = _letpair_face_sink.pop(occ, (None, None))

        def _atomic(chart, rec, pol, given):
            if given is not None:
                given.check_against(chart, _cut_ids[occ],
                                    f"occurrence {occ} {pol}: ")
                return given
            if chart is None or chart.route is not None or rec is None:
                return None
            if chart.dim != code_count(rec.local_codes):
                return None          # not an identity projection; not ours
            # The alphabet is this premise's OWN ordered cut sub-codes --
            # read off the interface it recorded, not invented as 0..dim.
            alpha = rec.local_codes
            labels, fibres = identity_projection(alpha)
            return CutFace(
                factor_ids=(_prov.fork().owner(),), polarity=pol,
                cut_id=_cut_ids[occ], origin_cut=_cut_ids[occ],
                codes=chart.codes,
                placement=tuple(chart.support(f"occurrence {occ} {pol}: ")),
                labels=labels, n_labels=code_count(alpha),
                alphabet=alpha,
                interface_wires=tuple(rec.ordered_wires),
                fibre_sizes=fibres,
                role="residual", whole_chart=True)

        # An atomic face is issued only when BOTH polarities are route-less:
        # that is the frame-default premise the atomic form exists for. A
        # premise with a route on either side needs its own issuer, and
        # minting an atomic face for the other polarity would name a factor
        # the routed side does not contain.
        if _sb is not None and not isinstance(_sb, str):
            if _sb.ingress.route is None and _sb.egress.route is None:
                _face_in = _atomic(_sb.ingress, _ifc_in, "ingress", _face_in)
                _face_out = _atomic(_sb.egress, _ifc_out, "egress", _face_out)
            for _f, _ch, _pol in ((_face_in, _sb.ingress, "ingress"),
                                  (_face_out, _sb.egress, "egress")):
                if _f is not None:
                    _f.check_against(_ch, _cut_ids[occ],
                                     f"occurrence {occ} {_pol}: ")
        # The LetPair-facing result authority, validated against this
        # occurrence's boundary before it is attached (a stale or forged
        # face is refused before any consumer reads it).
        if _sb is not None and not isinstance(_sb, str):
            for _lpf, _ch, _pol in ((_lp_face_in, _sb.ingress, "ingress"),
                                    (_lp_face_out, _sb.egress, "egress")):
                if _lpf is not None:
                    _lpf.check_against(_ch, _cut_ids[occ],
                                       f"occurrence {occ} letpair {_pol}: ")
        art = Artifact(term=t, occurrence=occ, offset=offset,
                       ingress_face=_face_in, egress_face=_face_out,
                       letpair_ingress_face=_lp_face_in,
                       letpair_egress_face=_lp_face_out,
                       ingress_interface=_ifc_in, egress_interface=_ifc_out,
                       input_frame=fin, output_frame=fout,
                       perm_at_entry=entry, perm_at_exit=tuple(p.new_to_old),
                       plan=_plan_sink.pop(occ, None),
                       cut_id=_cut_ids[occ],
                       placement=_placement_plans.pop(occ, None),
                       selected_boundary=_sb,
                       ingress_wires=_ing_w, egress_wires=_egr_w,
                       n_cmds=_n_emitted, phase_delta=_phase_delta,
                       routing=_rc,
                       substitution=_subst_sink.pop(occ, None),
                       factorization=_factorization_sink.pop(occ, ()),
                       cs_execution=_cs_execution_sink.pop(occ, None),
                       continuation_result=_cont_result_sink.pop(occ, None),
                       result_faces=_result_faces_sink.pop(occ, None))
        frame_registry[occ] = art
        artifacts.append(art)
        return art

    artifacts = []
    _frame_override = {}
    _frame_in_override = {}
    _factorization_sink = {}
    _cs_execution_sink = {}
    _cont_result_sink = {}
    _result_faces_sink = {}
    _plan_sink = {}
    _cut_ids = {}
    _prov = _prov_scope if _prov_scope is not None else ProvenanceScope()
    _binding_cache = {}
    # THE EXTERNAL SEMANTIC ROOTS this compilation serves, per polarity,
    # supplied by the derivation that prepared it. A port minted inside here
    # records its link to one of them AT MINT TIME.
    _roots = dict(_port_roots or {})
    _placement_plans = {}
    _boundary_sink = {}
    _subst_sink = {}
    _placement_sink = {}
    _egress_sink = {}
    _interface_sink = {}
    _face_sink = {}
    _letpair_face_sink = {}
    _use_block_sink = {}
    _routing_sink = {}
    # name -> the identity minted where that name was BOUND.
    # Saved and restored around every binder, so a Var reads the
    # identity of the binder that lexically encloses it -- never one
    # manufactured from its name, type, width, wires or own cut.
    _binder_ids = {}
    _binder_intro = {}

    def _bind_ids(**names):
        prev = (dict(_binder_ids), dict(_binder_intro))
        for nm in names:
            site = _prov.fork()
            _binder_ids[nm] = site.owner()
            _binder_intro[nm] = site.cut()
        return prev

    def _unbind_ids(prev):
        prev_ids, prev_intro = prev
        _binder_ids.clear()
        _binder_ids.update(prev_ids)
        _binder_intro.clear()
        _binder_intro.update(prev_intro)

    # The public `env={name: wires}` boundary IS a binder: it is where those
    # resources enter this derivation, so an identity is minted here rather
    # than left absent and reconstructed later from a name or a type.
    #
    # UNLESS the enclosing derivation handed one down. Then this compilation
    # is not where the resource enters at all -- it entered outside -- and
    # minting here would make the branch's copy a different resource that
    # merely happens to have the same type on the same wires.
    for _env_nm in (env or ()):
        _tv = (_typed_env or {}).get(_env_nm)
        if _tv is None:
            site = _prov.fork()
            _binder_ids[_env_nm] = site.owner()
            _binder_intro[_env_nm] = site.cut()
            continue
        if tuple(_tv.wires) != tuple(env[_env_nm]):
            raise ProvenanceError(
                f"handed-down binding {_env_nm!r} records wires "
                f"{tuple(_tv.wires)} but this compilation was given "
                f"{tuple(env[_env_nm])}")
        _binder_ids[_env_nm] = _tv.owner_id
        _binder_intro[_env_nm] = _tv.intro_cut
        _binding_cache[(_env_nm, tuple(_tv.wires),
                        _tv.owner_id, _tv.intro_cut)] = _tv
    for _env_nm in (_typed_env or ()):
        if not env or _env_nm not in env:
            raise ProvenanceError(
                f"a typed view of {_env_nm!r} was handed down but this "
                f"compilation has no such resource in scope")
    # Payload binders introduced by a CaseExpr, carried through its
    # desugaring by object identity. Without this record the binder
    # is indistinguishable from an unresolved free variable at the
    # PlusMap, because the desugaring drops the names.
    _payload_binders = {}
    _cur_occ = [0]
    from compile.exchange_blocks import PlacedExchanges, factor_binary
    circ = Circuit(n)
    exchanges = PlacedExchanges(circ)
    p = identity(n)
    # Track pending tag flips (X gates to emit after permutation tracking)
    pending_tag_flips: List[int] = []
    log: List[str] = []
    # Track variable → original Term bindings for deferred Apply β-reduction.
    # When a Lam is compiled as a function value (inside a Pair/arg), its body
    # is deferred. At Apply(Var(f), arg) time, the Lam body is retrieved and
    # compiled on-the-fly with the argument in place.
    term_env: dict[str, Term] = {}
    # Track deferred function values by physical wire positions.
    # When a Lam is compiled as a value (is_value=True), we record its
    # physical wire range so PlusMap branch sub-compilations can reconstruct
    # the input value and β-reduce Apply(Var("f"), ...) terms.
    deferred_fns: dict[tuple[int, ...], Term] = {}
    # Retained fragments (Capture continuations, HandleFamily extras), keyed
    # by the carrier wires their consumers are bound to; `pending_fragments`
    # lists every fragment not yet applied so the root can force each onto
    # its own carrier -- a value is its wire bundle, gates are never lost.
    fragments: dict[tuple[int, ...], _FragCont] = {}
    pending_fragments: list = []

    # ---- scoped typed port tables ------------------------------------------
    # The continuation primitives are typed wire pairings (handoff §"typed
    # wires"). A port table -- one cell per canonical wire of a binder's type,
    # holding the line identified with that port or None once consumed -- is
    # kept ONLY for binders a pairing touches: the neutral operand of `d` and
    # its views p/k, and a parameter applied to, or applied with, such a view.
    # An application between tracked sides DELIVERS by typed path (tensor
    # preserves direction, an arrow domain reverses it): a neutral spine or
    # variable handed over identifies the two channels (their lines swap);
    # anything else replaces the target's line (data). The Lam egress of a
    # tracked binder lays its slot out from its table; every other binder
    # keeps the ordinary rotation, so ordinary applications and the public
    # pins are untouched. Nothing here consults gate history.
    ports: dict = {}             # name -> (cells, start, width)
    _keep_ports: set = set()     # Var occurrences that are heads/operands, not value uses
    # A port's LINEAGE: every line ever delivered into a cell, in order, keyed
    # by the cell's identity (its table and absolute index). The final mutable
    # cells can be consumed or rebound later; the record of each connection
    # is what a retained computation's ports are read from.
    port_lineage: dict = {}      # (id(cells), index) -> [line, ...]
    # The port tables of tracked lambda binders at the end of their bodies,
    # kept for the enclosing compilation (a fragment's hole is such a binder).
    binder_ports: dict = {}      # name -> (cells, start, width)
    lam_layouts: dict = {}       # tracked binder -> ([A-slot lines], [B-slot lines])
    _neutral_capture_source: dict = {}   # id(Capture term) -> retyped variable
    # a captured computation that forwards its hole to a context function:
    # the question is that function's own port, and P is a VIEW of it
    _forwarded_question: dict = {}       # id(Capture term) -> (name, lo)
    # an abstract head's domain slot, while its retained-value operand is
    # being realized (the operand is compiled onto the head's own carrier)
    _operand_carrier: list = [None]
    # retained values handed into the alternatives of the NEXT coherent
    # block: name -> (value, its context lines by alternative binding)
    _cs_fragments_in: list = [None]
    # deferred values the alternatives of the LAST prepared block froze,
    # per alternative, by leaf id (re-hosted on the common boundary)
    _cs_frozen_out: list = [None]
    frozen_out: dict = {}
    proxies: dict = {}       # imported provider proxies, by proxy id
    imported_ports: list = []
    imported_ports_init = {}     # pid -> the cells as imported
    scope_consumed: set = set()  # lines a retained cut in this scope consumed
    port_displaced: dict = {}    # (table, cell) -> lines a delivery displaced
    # A LetPair over a one-interface family whose body applies the extra
    # exactly once, to a term in scope: the application is composed into the
    # family's coherent alternatives before the block is prepared, and the
    # family reports the composed result type for the extra.

    def _port_tracked(name):
        return name in ports

    def _port_bind(name, lines):
        if name in ports:
            return
        ports[name] = ([int(w) for w in lines], 0, len(lines))

    def _port_view(new, name, lo, w):
        cells, start, _ = ports[name]
        ports[new] = (cells, start + lo, w)

    def _port_lines(name, lo=0, w=None):
        cells, start, width_ = ports[name]
        if w is None:
            w = width_ - lo
        return [cells[start + lo + i] for i in range(w)]

    def _port_consume_all(name):
        if name in ports:
            cells, start, width_ = ports[name]
            for i in range(width_):
                cells[start + i] = None

    def _port_unbind(name, prev):
        if prev is None:
            ports.pop(name, None)
        else:
            ports[name] = prev

    class _Side:
        __slots__ = ("cells", "lo", "lines")

        def __init__(self, cells=None, lo=0, lines=None):
            self.cells, self.lo, self.lines = cells, lo, lines

        def line(self, i):
            return (self.cells[self.lo + i] if self.cells is not None
                    else self.lines[i])

        def put(self, i, w):
            if self.cells is not None:
                self.cells[self.lo + i] = w
                port_lineage.setdefault((id(self.cells), self.lo + i),
                                        []).append(w)

        def sub(self, off):
            if self.cells is not None:
                return _Side(self.cells, self.lo + off)
            return _Side(lines=self.lines[off:])

    def _side_of(name, lo=0):
        cells, start, _ = ports[name]
        return _Side(cells, start + lo)

    def _deliver(ty, tgt, src, identify):
        """`src` flows INTO the port slice `tgt` of type `ty`. `identify`
        (the source is a neutral spine or variable handed over unchanged)
        swaps the two channels' lines; otherwise the target takes the
        source line as data and a tracked source cell is consumed."""
        if isinstance(ty, Arrow):
            wP = width(ty.dom)
            _deliver(ty.dom, src, tgt, identify)                 # tgt.dom -> src.dom
            _deliver(ty.cod, tgt.sub(wP), src.sub(wP), identify)  # src.cod -> tgt.cod
            return
        for i in range(width(ty)):
            line, tgt_line = src.line(i), tgt.line(i)
            if line is None:
                continue
            if identify and src.cells is not None and tgt_line is not None:
                src.put(i, tgt_line)
                tgt.put(i, line)
            else:
                tgt.put(i, line)
                if src.cells is not None:
                    src.put(i, None)

    def _spine_head(term):
        """(name, lo, type) of a neutral spine's head value, by its table."""
        chain, cur = [], term
        while isinstance(cur, Apply):
            chain.append(cur)
            cur = cur.f
        if not isinstance(cur, Var) or cur.name not in ports:
            return None
        lo, ty = 0, cur.ty
        for _ in reversed(chain):
            if not isinstance(ty, Arrow):
                return None
            lo += width(ty.dom)
            ty = ty.cod
        return cur.name, lo, ty

    def _spine_base(term):
        cur = term
        while isinstance(cur, Apply):
            cur = cur.f
        return cur if isinstance(cur, Var) else None

    def _lam_egress_by_ports(name, wA, wB, offset_, label):
        """[A-slot | B-slot] for a TRACKED binder: the A-slot from its port
        table (a consumed port, or one whose line is the body output, takes
        a junk line -- first the lines the plain rotation would have placed
        there), the B-slot the body output at [offset_, offset_+wB)."""
        nonlocal p
        body = [p.new_to_old[offset_ + i] for i in range(wB)]
        cells_lines = _port_lines(name)
        held = set()
        for cells, start, width_ in ports.values():
            for i in range(width_):
                if cells[start + i] is not None:
                    held.add(cells[start + i])
        chosen = []
        for i in range(wA):
            c = cells_lines[i] if i < len(cells_lines) else None
            chosen.append(None if (c is None or c in body or c in chosen) else c)
        taken = set(body) | {c for c in chosen if c is not None}
        reg = len(p.new_to_old)
        order = list(range(offset_ + wB, reg)) + list(range(0, offset_ + wB))
        junk = [p.new_to_old[pos] for pos in order
                if p.new_to_old[pos] not in taken and p.new_to_old[pos] not in held]
        junk += [p.new_to_old[pos] for pos in order
                 if p.new_to_old[pos] not in taken and p.new_to_old[pos] in held]
        junk.reverse()
        for i in range(wA):
            if chosen[i] is None:
                if not junk:
                    raise TypeCheckError(
                        f"{label}: no free line for a consumed port of "
                        f"{name!r} in a {reg}-wire register")
                chosen[i] = junk.pop()
        if explain:
            log.append(f"{label}: ports {cells_lines} body {body} -> slot "
                       f"{chosen}")
        # the tracked binder's [A-slot | B-slot] lines, recorded for a
        # retained computation's bundle (its context leftovers are not slots)
        lam_layouts[name] = (tuple(chosen), tuple(body))
        _route_wires_to(chosen + body, offset_, label)
    # Handle ids for retained values bound in the value environment: negative
    # so they can never be mistaken for a wire. A handle occupies no line
    # until it is applied (never) or exported as a real function carrier.
    _handle_next = [-1]
    value_records: dict = {}      # handle key -> (TensorResult subtree, issuing artifact)
    # Continuation nodes an enclosing LetPair will project; any other
    # consumer receives the node's FULL declared interface, so the node
    # exports (realizes) its retained components itself.
    _destructured: set = set()

    def _type_leaves(ty, lines):
        """The typed leaves of a bundle on its ordered lines: tensors and
        arrows are split by their component widths; a first-order sum, a
        qubit and a unit are leaves (a sum keeps its tagged code space)."""
        if isinstance(ty, Ten):
            wl = width(ty.left)
            return (_type_leaves(ty.left, lines[:wl])
                    + _type_leaves(ty.right, lines[wl:]))
        if isinstance(ty, Arrow):
            wd = width(ty.dom)
            return (_type_leaves(ty.dom, lines[:wd])
                    + _type_leaves(ty.cod, lines[wd:]))
        return [(ty, tuple(lines))]

    def _spent_factors(cut, typed_bundles, spent, label):
        """The lines in `spent` as residual factors carrying their ORIGINAL
        codes: each consumed leaf of a context bundle (a D3 slot keeps its
        three codes on two wires) is one factor; lines not covered by a whole
        leaf are carried as the qubit tensor of their width."""
        spent_order = list(spent)
        spent = set(spent)
        out, covered, k = [], set(), 0
        for name, ty, lines in typed_bundles:
            for leaf_ty, leaf_lines in _type_leaves(ty, list(lines)):
                if leaf_lines and all(w in spent for w in leaf_lines):
                    out.append((ChartFactor(
                        factor_id=f"{label}-spent:{cut}:{k}",
                        source=FactorSource((SourcePortRef(
                            ref=f"{label}-spent:{cut}:{k}", origin_cut=cut,
                            path=(label, "spent", name)),)),
                        name=f"spent:{name}", owner=cut,
                        n_qubits=len(leaf_lines),
                        codes=tuple(canonical_frame(leaf_ty).codes),
                        role="residual", logical=leaf_ty), tuple(leaf_lines)))
                    covered |= set(leaf_lines)
                    k += 1
        # factors in the order the spent lines were presented (the leftover
        # layout is a recorded contract), each leaf's lines in type order
        order = {w: i for i, w in enumerate(spent_order)}
        out.sort(key=lambda fp: min(order[w] for w in fp[1]))
        rest = [w for w in spent_order if w not in covered]
        if rest:
            sp_ty = _qubits_ty(len(rest))
            out.append((ChartFactor(
                factor_id=f"{label}-spent:{cut}:rest",
                source=FactorSource((SourcePortRef(
                    ref=f"{label}-spent:{cut}:rest", origin_cut=cut,
                    path=(label, "spent")),)),
                name="spent", owner=cut, n_qubits=len(rest),
                codes=tuple(canonical_frame(sp_ty).codes),
                role="residual", logical=sp_ty), tuple(rest)))
        return out

    def _export_at_node(occ, cr, offset_, env_, label):
        """A continuation node consumed by position (a lambda body, a pair
        component, the root): every retained component is realized on free
        lines, the whole result is laid out in tree order at offset_, and
        the occurrence's egress is the full declared type."""
        sb0 = _boundary_sink[occ]
        by_id = {f.factor_id: f for f in sb0.egress.route.parts}
        cut = _cut_ids[occ]
        lines, factors, places, faces = [], [], [], {}
        for leaf in _result_leaves(cr.tree):
            if isinstance(leaf, PlacedResult):
                face = _result_faces_sink[occ][leaf.factor_id]
                factors.append(by_id[leaf.factor_id])
                places.append(tuple(face.placement))
                faces[leaf.factor_id] = face
                lines.extend(face.placement)
            else:
                fc = fragments.get(tuple(leaf.handle_key))
                if fc is None:
                    raise ProvenanceError(
                        f"{label}: retained value {leaf.value_id!r} is gone")
                pending_fragments.remove(fc)
                fragments.pop(fc.carrier, None)
                carrier = _realize_handle(fc, offset_, env_, extra=lines)
                # the realized function value: one factor on its [dom|cod]
                # carrier, typed by the arrow, with its own issued face
                fid = f"realized:{cut}:{leaf.value_id}"
                codes = tuple(canonical_frame(leaf.type).codes)
                factors.append(ChartFactor(
                    factor_id=fid,
                    source=FactorSource((SourcePortRef(
                        ref=fid, origin_cut=cut,
                        path=("export", leaf.value_id)),)),
                    name=fc.label, owner=cut, n_qubits=len(carrier),
                    codes=codes, role="residual", logical=leaf.type))
                places.append(tuple(carrier))
                faces[fid] = CutFace(
                    factor_ids=(fid,), polarity="egress", cut_id=cut,
                    origin_cut=cut, codes=codes, placement=tuple(carrier),
                    labels=tuple(range(len(codes))), n_labels=len(codes),
                    alphabet=codes, interface_wires=tuple(carrier),
                    fibre_sizes=tuple([1] * len(codes)), role="residual",
                    logical=leaf.type, whole_chart=False)
                lines.extend(carrier)
        _route_wires_to(lines, offset_, label)
        # the egress IS the full declared interface, in tree order, as a
        # chart of the placed faces and the realized carriers; lines the
        # producer took and still owns beside them leave as one residual
        # factor so the boundary balances (see _emit_handle_family)
        reg = len(p.new_to_old)
        ing = sb0.ingress
        if sb0.ingress.route is not None:
            _in_parts = list(zip(sb0.ingress.route.parts,
                                 sb0.ingress.route.placements))
            _in_lines = [w for _f, pl in _in_parts for w in pl]
            _spent = list(remaining(_in_lines, lines))
            if _spent:
                bundles = [(f.name, f.logical, list(pl)) for f, pl in _in_parts
                           if f.logical is not None]
                for f_, pl_ in _spent_factors(cut, bundles, _spent, "export"):
                    factors.append(f_)
                    places.append(pl_)
            # a realized carrier's lines were free before this occurrence:
            # they enter its ingress as the value's own typed slot, so the
            # exported boundary balances on the common output boundary (a
            # coherent alternative's completion reads both polarities)
            _carriers = [(f, pl) for f, pl in zip(factors, places)
                         if f.factor_id.startswith("realized:")
                         and not (set(pl) & set(_in_lines))]
            if _carriers:
                in_factors = [f for f, _pl in _in_parts]
                in_places = [tuple(pl) for _f, pl in _in_parts]
                for f, pl in _carriers:
                    in_factors.append(ChartFactor(
                        factor_id=f"carrier-in:{f.factor_id}",
                        source=FactorSource((SourcePortRef(
                            ref=f"carrier-in:{f.factor_id}", origin_cut=cut,
                            path=("export", "carrier", "ingress")),)),
                        name=f.name, owner=cut, n_qubits=f.n_qubits,
                        codes=tuple(f.codes), role="operand",
                        logical=f.logical))
                    in_places.append(tuple(pl))
                rep_i, pl_i = scatter_repart(tuple(in_places), reg)
                ing = par_then_repart(tuple(in_factors), rep_i, reg,
                                      f"{label}^-", placements=pl_i,
                                      kind="scatter")
                ing.validate_joint()
        rep_e, pl_e = scatter_repart(tuple(places), reg)
        egr = par_then_repart(tuple(factors), rep_e, reg, f"{label}^+",
                              placements=pl_e, kind="scatter")
        egr.validate_joint()
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin=f"{sb0.origin}:exported",
            authority=DERIVED)
        _result_faces_sink[occ] = faces
        # the exported value's WHOLE result face: every placed face and
        # realized carrier, in tree order, as one face typed by the declared
        # result -- what a consumer composing this occurrence (a coherent
        # alternative's completion, a tensor elimination) reads
        _res_ids = tuple(fid for fid in faces)
        _codes = tuple(canonical_frame(cr.logical).codes)
        whole = CutFace(
            factor_ids=_res_ids, polarity="egress", cut_id=cut,
            origin_cut=cut, codes=_codes, placement=tuple(lines),
            labels=tuple(range(len(_codes))), n_labels=len(_codes),
            alphabet=_codes, interface_wires=tuple(lines),
            fibre_sizes=tuple([1] * len(_codes)), role="residual",
            logical=cr.logical, whole_chart=len(_res_ids) > 1)
        _letpair_face_sink[occ] = (None, whole)
        _face_sink[occ] = (None, whole)
        _cont_result_sink.pop(occ, None)
        _frame_override[occ] = canonical_frame(cr.logical, label=f"{label}^+")
        _egress_sink[occ] = tuple(lines)
        if explain:
            log.append(f"{label}: realized on {lines}")

    def _qubits_ty(n):
        from lang.types import Q as _Qt
        if n == 0:
            return Unit()
        ty = _Qt()
        for _ in range(n - 1):
            ty = Ten(ty, _Qt())
        return ty

    def _ten_of_tys(tys):
        acc = tys[0]
        for x in tys[1:]:
            acc = Ten(acc, x)
        return acc

    def _chart_factors(art, pol, label):
        """[(factor, placement)] presenting one polarity of an artifact's
        boundary on its recorded wires, from its records: a scatter chart's
        own factors; a local chart lifted onto its placement; a routed
        ambient chart as the one factor on its support; a frame default as
        the one factor of its frame on its wires."""
        from compile.frames import _bits_on as _bo
        reg = len(p.new_to_old)
        sb = art.selected_boundary
        wires = tuple(int(w) for w in (art.ingress_wires if pol == "ingress"
                                       else art.egress_wires))
        role = "operand" if pol == "ingress" else "residual"
        frame = art.input_frame if pol == "ingress" else art.output_frame
        if sb is not None and not isinstance(sb, str):
            ch = sb.ingress if pol == "ingress" else sb.egress
            rt = ch.route
            if ch.space == "local":
                if len(wires) != ch.n_qubits:
                    raise UnsupportedFrame(
                        f"{label}: occurrence {art.occurrence} records a "
                        f"{ch.n_qubits}-wire local {pol} chart on {len(wires)} "
                        f"wires")
                ch = _ambient_chart(ch, wires, reg,
                                    logical=(frame.logical if frame is not None
                                             else None),
                                    root=_child_root(art, pol))
                rt = ch.route
            if rt is not None and rt.placements and \
                    len(rt.placements) == len(rt.parts):
                return [(f, tuple(int(w) for w in pl))
                        for f, pl in zip(rt.parts, rt.placements)]
            sup = tuple(ch.support(f"{label}: "))
            lg = (frame.logical if frame is not None
                  and frame.n_qubits == len(sup) else None)
            f = ChartFactor(
                factor_id=f"whole:{art.cut_id}:{pol}",
                source=FactorSource((SourcePortRef(
                    ref=f"whole:{art.cut_id}:{pol}", origin_cut=art.cut_id,
                    path=("whole", pol)),)),
                name=ch.label or "whole", owner=art.cut_id, n_qubits=len(sup),
                codes=tuple(_bo(c, sup, reg) for c in ch.codes),
                role=role, logical=lg)
            return [(f, sup)]
        if frame is None or frame.n_qubits != len(wires):
            raise UnsupportedFrame(
                f"{label}: occurrence {art.occurrence} has no {pol} chart and "
                f"its frame does not sit on its recorded wires")
        f = ChartFactor(
            factor_id=f"frame:{art.cut_id}:{pol}",
            source=FactorSource((SourcePortRef(
                ref=f"frame:{art.cut_id}:{pol}", origin_cut=art.cut_id,
                path=("frame", pol)),)),
            name=frame.label or "frame", owner=art.cut_id,
            n_qubits=frame.n_qubits, codes=tuple(frame.codes), role=role,
            logical=frame.logical)
        return [(f, wires)]

    def _ambient_egress(art, label):
        """An artifact's egress chart in the ambient register."""
        reg = len(p.new_to_old)
        sb = art.selected_boundary
        if sb is not None and not isinstance(sb, str):
            if sb.egress.space == "ambient":
                if sb.egress.n_qubits != reg:
                    raise UnsupportedFrame(
                        f"{label}: occurrence {art.occurrence} claims an "
                        f"ambient egress of {sb.egress.n_qubits} wires in a "
                        f"{reg}-wire register")
                return sb.egress, True
            return _ambient_chart(
                sb.egress, tuple(art.egress_wires), reg,
                logical=(art.output_frame.logical if art.output_frame is not None
                         else None),
                root=_child_root(art, "egress")), False
        frame = art.output_frame
        if frame is None or frame.n_qubits != len(art.egress_wires):
            raise UnsupportedFrame(
                f"{label}: occurrence {art.occurrence} has no egress chart and "
                f"its frame does not sit on its recorded wires")
        return _ambient_chart(chart_of_frame(frame, "local"),
                              tuple(art.egress_wires), reg,
                              logical=frame.logical,
                              root=_child_root(art, "egress")), False

    def _spectator_factors(whole_term, consumed, covered, env_, cut, label):
        """Every live context line the composite reads from the environment
        beyond what its first stage consumed, typed by its binder, in
        left-to-right order."""
        out = []
        for name, ty in _ordered_free_vars(whole_term):
            if name in consumed or name not in env_ or _is_handle(env_[name]):
                continue
            lines = tuple(int(w) for w in env_[name])
            if not lines or set(lines) & covered:
                continue
            covered |= set(lines)
            out.append((ChartFactor(
                factor_id=f"spectator:{cut}:{name}",
                source=FactorSource((SourcePortRef(
                    ref=f"ctx:{name}", origin_cut=cut,
                    path=("elimination", "context", name)),)),
                name=name, owner=cut, n_qubits=len(lines),
                codes=tuple(canonical_frame(ty).codes), role="operand",
                logical=ty), lines))
        return out

    def _elimination_cut(occ, in_factors, consumed, whole_term, body_art, env_,
                         label):
        """The REAL cut of an elimination `body o (first (x) id)`: ingress =
        the first stage's presented ingress factors beside every live context
        line the rest reads from the environment (each typed by its binder),
        egress = the body's own egress chart; the body's result face is
        inherited. Nothing is copied from the first stage alone: a later
        argument the body consumes is part of this cut's negative side."""
        reg = len(p.new_to_old)
        cut = _cut_ids[occ]
        factors = [(f, tuple(int(w) for w in pl)) for f, pl in in_factors]
        covered = {w for _f, pl in factors for w in pl}
        factors += _spectator_factors(whole_term, consumed, covered, env_, cut,
                                      label)
        if not factors:
            factors = [(ChartFactor(
                factor_id=f"unit:{cut}",
                source=FactorSource((SourcePortRef(
                    ref=f"unit:{cut}", origin_cut=cut, path=("unit",)),)),
                name="I", owner=cut, n_qubits=0, codes=(0,), role="operand",
                logical=Unit()), ())]
        rep_i, pl_i = scatter_repart(tuple(pl for _f, pl in factors), reg)
        ing = par_then_repart(tuple(f for f, _pl in factors), rep_i, reg,
                              f"{label}^-", placements=pl_i, kind="scatter")
        ing.validate_joint()
        egr, same_as_body = _ambient_egress(body_art, label)
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin=label, authority=DERIVED)
        # the ingress frame: the positional tensor of the factors on their
        # lines, in order (a None-typed factor is a frame-default qubit
        # factor and is typed as such)
        lines_in, tys, combos = [], [], [0]
        for f, pl in factors:
            lines_in.extend(pl)
            lg = f.logical
            if lg is None:
                if code_count(f.codes) != (1 << f.n_qubits):
                    raise UnsupportedFrame(
                        f"{label}: untyped factor {f.factor_id!r} with "
                        f"{code_count(f.codes)} codes on {f.n_qubits} wires")
                lg = _qubits_ty(f.n_qubits)
            tys.append(lg)
            combos = [(c << f.n_qubits) | cd for c in combos for cd in f.codes]
        _frame_in_override[occ] = Frame(
            logical=_ten_of_tys(tys), n_qubits=len(lines_in),
            codes=tuple(combos), label=f"{label}^-")
        _placement_sink[occ] = tuple(lines_in)
        if body_art.output_frame is not None and \
                body_art.output_frame.n_qubits == len(body_art.egress_wires):
            _frame_override[occ] = body_art.output_frame
            _egress_sink[occ] = tuple(body_art.egress_wires)
        face = None
        if same_as_body:
            src = body_art.letpair_egress_face or body_art.egress_face
            if src is not None:
                face = src.recut(cut, "egress")
        if face is None and egr.route is not None:
            face = _face_over_factor_ids(
                egr, tuple(f.factor_id for f in egr.route.parts), cut,
                "egress", f"{label}: ")
        if face is not None:
            _letpair_face_sink[occ] = (None, face)
            _face_sink[occ] = (None, face)
        if body_art.continuation_result is not None:
            # the body's issued result record travels to this occurrence:
            # its faces recut here (the egress chart IS the body's, so the
            # factors are present) and its placed leaves re-pointed, so a
            # consumer resolves them against THIS artifact
            cr = body_art.continuation_result

            def _rebase(node):
                if isinstance(node, PlacedResult):
                    return PlacedResult(occ, node.side, node.factor_id, node.type)
                if isinstance(node, TensorResult):
                    return TensorResult(_rebase(node.left), _rebase(node.right),
                                        node.type)
                return node
            _cont_result_sink[occ] = ContinuationResult(
                logical=cr.logical, tree=_rebase(cr.tree))
            _result_faces_sink[occ] = {
                fid: f.recut(cut, "egress")
                for fid, f in (body_art.result_faces or {}).items()}
        if explain:
            log.append(f"{label}: ingress {[(f.name, pl) for f, pl in factors]}")

    def _placed_factors(sub, art, label):
        """The placed leaves of a result subtree as (factor, placement), by
        factor identity in the issuing artifact's egress chart."""
        sb = art.selected_boundary
        if sb is None or isinstance(sb, str) or sb.egress.route is None:
            raise ProvenanceError(
                f"{label}: the issuing occurrence {art.occurrence} has no "
                f"routed egress chart")
        by_id = {f.factor_id: f for f in sb.egress.route.parts}
        out = []
        for leaf in _result_leaves(sub):
            if isinstance(leaf, PlacedResult):
                face = (art.result_faces or {}).get(leaf.factor_id)
                if face is None or leaf.factor_id not in by_id:
                    raise ProvenanceError(
                        f"{label}: placed component {leaf.factor_id!r} has no "
                        f"issued face")
                out.append((by_id[leaf.factor_id], tuple(face.placement)))
        return out

    def _new_handle(w):
        """A fresh handle: at least one negative id, so a zero-width retained
        value still has its own distinct identity."""
        n = max(int(w), 1)
        key = tuple(range(_handle_next[0], _handle_next[0] - n, -1))
        _handle_next[0] -= n
        return key

    def _is_handle(ws):
        return any(w < 0 for w in ws)

    def _bind_result_component(child, art):
        """The value-environment entry for one child of a result tree: wires
        for a placed component (resolved against the issuing artifact), the
        handle key for a retained one, and for a mixed tensor a fresh key
        whose subtree is kept for a later projection."""
        if isinstance(child, PlacedResult):
            return list(_resolve_placed(art, child, "LetPair (result): "))
        if isinstance(child, RetainedResult):
            return list(child.handle_key)
        if _result_all_placed(child):
            out = []
            for leaf in _result_leaves(child):
                out.extend(_resolve_placed(art, leaf, "LetPair (result): "))
            return out
        key = _new_handle(width(child.type))
        value_records[key] = (child, art)
        return list(key)

    def _export_result_tree(tree, art, offset_, env_):
        """A result tree used as a VALUE: every retained leaf is realized on
        a free carrier (its computation forced onto it), every placed leaf
        resolved, in tree order."""
        out = []
        for leaf in _result_leaves(tree):
            if isinstance(leaf, PlacedResult):
                out.extend(_resolve_placed(art, leaf, "export: "))
            else:
                fc = fragments.get(tuple(leaf.handle_key))
                if fc is None:
                    raise ProvenanceError(
                        f"export: retained value {leaf.value_id!r} is gone")
                pending_fragments.remove(fc)
                fragments.pop(fc.carrier, None)
                out.extend(_realize_handle(fc, offset_, env_, extra=out))
        return out

    def _realize_handle(fc, offset_, env_, extra=(), carrier=None):
        """Export a retained value as a real function carrier: free lines for
        its [dom | cod] layout; the computation is forced onto them (the
        argument enters on the dom lines, the result leaves at the cod
        positions). Returns the layout lines. `extra` names lines the
        caller has already placed beside this one. `carrier` names the
        lines to realize on instead of free ones: an abstract head's own
        domain slot, when the value is that head's operand (the eager lambda
        operand is compiled onto the head's carrier the same way)."""
        if not _is_handle(fc.carrier):
            return list(fc.carrier)
        wIn = width(fc.dom)
        if carrier is not None:
            real = list(carrier)
            if len(real) != wIn + width(fc.cod) or \
                    set(real) & set(fc.frag.live.values()):
                raise ProvenanceError(
                    f"retained value: the head's domain slot {real} cannot "
                    f"carry the {fc.label} value")
        else:
            real = _fresh_main_wires(wIn + width(fc.cod), offset_, env_,
                                     extra=set(fc.frag.live.values()) | set(extra),
                                     where="retained value")
        fragments.pop(fc.carrier, None)
        fc.carrier = tuple(real)
        fragments[fc.carrier] = fc
        # An input line the body delivered into a context port is already
        # that port's line: exporting the value does not deliver a fresh line
        # into the port -- the port's own line IS the exported input slot, as
        # the neutral capture and the eager lambda value lay it out -- and
        # the fresh carrier line reserved for it stays a spare.
        spent_ports = {}
        for s_, m_ in zip(fc.in_lines, fc.carrier[:wIn]):
            tgt = fc.port_targets.get(s_)
            if tgt is None:
                fc.frag.bind(s_, m_, "value (fragment): ")
            else:
                cells, start, _w = ports[tgt[0]]
                spent_ports[m_] = cells[start + tgt[1]]
        _run_fragment_ifaces(fc, offset_, env_, "value (fragment)")
        fc.frag.flush(circ)
        if fc.frag.pending():
            raise UnsupportedFrame(
                f"value: {len(fc.frag.pending())} command(s) of the retained "
                f"{fc.label} act on lines connected to nothing")
        out = [fc.frag.live[s_] for s_ in fc.out_lines]
        # The dom slots, by the eager lambda value's layout rule
        # (_lam_egress_by_ports): a parameter line that reaches the result
        # leaves its slot to a spare line; a parameter line CONSUMED inside
        # the value -- delivered into a port of the captured context, as the
        # continuation of λh. k (h p) hands the hole's answer to k -- has
        # left that port's own line spent, and the slot takes that line
        # first. The line the argument travelled on is then a leftover, as it
        # is for the eager lambda, so a closed export of the continuation
        # routes exactly like the lambda value it stands for.
        entered = list(fc.carrier[:wIn])
        out_set = set(out)
        spare = deque(remaining(fc.carrier, out_set, entered))
        ctx_main = [fc.frag.live[l] for _n, _ty, ls in fc.frag.context
                    for l in ls if l in fc.frag.live]
        spent = deque(remaining(ctx_main, out_set, extra, fc.carrier))
        dom = []
        for m_ in entered:
            if m_ in spent_ports and spent_ports[m_] is not None \
                    and spent_ports[m_] not in out_set:
                # delivered into a context port by lineage: that port's own
                # line is the spent one, and the slot takes it
                take = spent_ports[m_]
            elif m_ in out_set:
                take = spare.popleft() if spare else None
            else:
                take = (spent.popleft() if spent
                        else spare.popleft() if spare else m_)
            if take is None:
                raise ProvenanceError(
                    f"value: the retained {fc.label} has no spare carrier "
                    f"line for a dom slot")
            dom.append(take)
        return list(dom) + list(out)

    def _reserved_main_wires(env_, extra=()):
        reserved = set(extra)
        for ws in env_.values():
            reserved.update(ws)
        for fc in pending_fragments:
            reserved.update(fc.carrier)
            reserved.update(fc.frag.live.values())
        for key in deferred_fns:
            reserved.update(key)
        return reserved

    def _fresh_main_wires(count, offset_, env_, extra=(), where=""):
        """`count` wires carrying no binding, no retained line and no
        reserved carrier, taken from the positions at and above `offset_`
        first (this occurrence's own workspace by allocation)."""
        reserved = _reserved_main_wires(env_, extra)
        reg = len(p.new_to_old)
        out = []
        for pos in list(range(offset_, reg)) + list(range(0, offset_)):
            w = p.new_to_old[pos]
            if w in reserved or w in out:
                continue
            out.append(w)
            if len(out) == count:
                return out
        raise TypeCheckError(
            f"{where}: the {reg}-wire register has no {count} free wires for "
            f"a retained carrier ({len(reserved)} reserved)")

    def _route_wires_to(wires, offset_, label):
        """Make logical positions [offset_, offset_+len) read exactly these
        physical wires, in order (pending permutation only; no gate)."""
        nonlocal p
        wires = [w for w in wires if w >= 0]      # handles have no position
        if not wires:
            return
        inv = inverse(p)
        cur = [inv.new_to_old[w] for w in wires]
        if cur != list(range(offset_, offset_ + len(wires))):
            p = compose(_var_route_perm(cur, offset_), p)
            if explain:
                log.append(f"{label}: route {cur} -> "
                           f"[{offset_},{offset_ + len(wires)})")

    def _retain_lambda_fragment(lam, env_, *, where):
        """Sub-compile `lam` with its binder ABSTRACT, its context bound to
        scratch lines, and return the fragment with its ports:
        (fragment, binder_lines, bundle_lines, artifacts, context_main)."""
        # a scope alias (a Deferred naming an imported interface) is that
        # interface to this computation: import it as one
        for _nm, _ty in _deferred_iface_names(lam).items():
            lam = _substitute(lam, _nm, Var(_nm, _ty))
        fv = _ordered_free_vars(lam)
        scratch_env, binds, pos = {}, [], 0
        iface_ctx = {}           # name -> enclosing _HandledIface it calls
        tuple_subst = {}         # interface tuple name -> its projected leaves
        # the scope import: outer retained values the computation uses, with
        # the port tables they deliver into and the providers they call
        records, port_specs, iface_specs, imported = {}, {}, {}, []
        main_at = {}             # main wire -> (scratch env name, index) bound
        pending_records = []
        for name, ty in fv:
            if name in env_ and _is_handle(env_[name]) \
                    and tuple(env_[name]) in fragments:
                pending_records.append((name, ty))
                continue
            if name not in env_:
                raise TypeCheckError(
                    f"{where}: the retained computation's free variable "
                    f"{name!r} is not bound in the environment")
            if _is_handled_tree(term_env.get(name)):
                # an ENCLOSING handled interface: the computation gets it as
                # an abstract function on scratch lines; the provider runs
                # when the value is connected (see _run_fragment_ifaces)
                hi = term_env.get(name)
                if not isinstance(hi, _HandledIface):
                    # a tuple of interfaces named whole: its leaves, each an
                    # interface of its own, in the tuple's shape
                    def _leaves_of(v, t_):
                        if isinstance(v, _HandledIface):
                            nm_ = _fresh_name(f"{name}_leaf", _all_names(lam) | set(scratch_env))
                            iface_ctx[nm_] = v
                            scratch_env[nm_] = list(range(pos_box[0], pos_box[0] + width(t_)))
                            pos_box[0] += width(t_)
                            return Var(nm_, t_)
                        return Pair(_leaves_of(v.fst, t_.left), _leaves_of(v.snd, t_.right))
                    pos_box = [pos]
                    tuple_term = _leaves_of(hi, ty)
                    pos = pos_box[0]
                    tuple_subst[name] = tuple_term
                    continue
                if ty != Arrow(hi.a_ty, hi.b_ty):
                    raise TypeCheckError(
                        f"{where}: interface {name!r} is {hi.a_ty} -o {hi.b_ty} "
                        f"but used at {ty}")
                iface_ctx[name] = hi
                scratch_env[name] = list(range(pos, pos + width(ty)))
                pos += width(ty)
                continue
            main = list(env_[name])
            if len(main) != width(ty):
                raise TypeCheckError(
                    f"{where}: {name!r} is bound to {len(main)} wires but "
                    f"typed {width(ty)} wide")
            scratch_env[name] = list(range(pos, pos + len(main)))
            binds.extend(zip(scratch_env[name], main))
            for j, m_ in enumerate(main):
                main_at.setdefault(m_, (name, j))
            pos += len(main)

        # the open-Lam rule binds the parameter right after the computation's
        # own context, at [ctx_w, ctx_w + wDom): those lines are reserved
        # before the import takes further scratch lines
        ctx_w = pos
        pos += width(lam.dom)

        def scratch_for(main_wire, sname_hint):
            """the scratch line already bound to this main wire, or a new
            one under `sname_hint` (a wire the computation's own context and
            an imported value's context share is ONE line)"""
            nonlocal pos
            if main_wire in main_at:
                return main_at[main_wire]
            scratch_env.setdefault(sname_hint, [])
            scratch_env[sname_hint].append(pos)
            binds.append((pos, main_wire))
            main_at[main_wire] = (sname_hint, len(scratch_env[sname_hint]) - 1)
            pos += 1
            return main_at[main_wire]

        for name, ty in pending_records:
            # an OUTER retained value: imported as its own instance in the
            # sub-compile (same record, this scope's pending state), its live
            # context on scratch lines bound to its main wires, the heads it
            # delivers into as port views, the providers it calls as
            # proxies; the computation applies or exports it where its
            # derivation does, and what the sub-compile changed is settled
            # when this value is connected
            fc_o = fragments[tuple(env_[name])]
            if not isinstance(ty, Arrow) or width(ty) != \
                    width(fc_o.dom) + width(fc_o.cod):
                raise TypeCheckError(
                    f"{where}: {name!r} is a retained value of "
                    f"{fc_o.dom} -o {fc_o.cod} but used at {ty}")
            ctx_names = {}
            rel = _relevant_lines(fc_o)
            for cname, cty, lines in fc_o.frag.context:
                for l in lines:
                    if l in fc_o.frag.live and l in rel:
                        ctx_names[l] = scratch_for(fc_o.frag.live[l],
                                                   f"%rec:{name}:{cname}")
            targets = {}
            for sl, (g, idx) in fc_o.port_targets.items():
                targets[sl] = (g, idx)
                if g not in port_specs:
                    if g not in ports:
                        raise ProvenanceError(
                            f"{where}: the retained value {fc_o.label} "
                            f"delivers into {g!r}, which is not a tracked "
                            f"head here")
                    cells, start, w_ = ports[g]
                    port_specs[g] = [
                        None if cells[start + j] is None
                        else scratch_for(cells[start + j], f"%port:{g}")
                        for j in range(w_)]
            calls = []
            for hi_o, d, c, bp in fc_o.frag.iface_calls:
                pid = f"proxy:{id(hi_o)}"
                if pid not in iface_specs:
                    iface_specs[pid] = (hi_o.provider, hi_o.a_ty, hi_o.b_ty,
                                        hi_o.k_ty, hi_o.index, hi_o)
                    for nm, ty_ in _ordered_free_vars(hi_o.provider):
                        if nm in env_ and not _is_handle(env_[nm]) \
                                and nm not in scratch_env:
                            for m_ in env_[nm]:
                                scratch_for(m_, nm)
                calls.append((pid, d, c, bp))
            records[name] = (fc_o, ctx_names, targets, calls)
            imported.append(fc_o)
        # an imported value is a DEFERRED variable in the computation: typed
        # by its function type, on no wire of the judgment
        lam_c = lam
        for name, ty in pending_records:
            lam_c = _substitute(lam_c, name, Deferred(name, ty))
        for name, tt in tuple_subst.items():
            lam_c = _normalize(_substitute(lam_c, name, tt))
        # the import's own context entries, fixed before the sub-compile
        # (which may rebind names in its environment as it emits)
        fv_names = {n_ for n_, _t in fv}
        import_ctx = tuple((sname, _qubits_ty(len(ls)), tuple(ls))
                           for sname, ls in scratch_env.items()
                           if sname not in fv_names and sname not in iface_ctx)
        sink = {}
        wDom, wCod = width(lam.dom), width(lam.cod)
        # The open-Lam rule binds its parameter at [ctx_w, ctx_w + wDom) and
        # the body may need its own internal width beyond the carrier; the
        # scratch register must hold all of it. `allocation_width` sizes
        # from the operands and the environment's coordinates, so the
        # highest coordinate this fragment needs is declared through the
        # environment (a pad entry no Var ever reads).
        need = max(pos, ctx_w + max(_internal_width(lam), wDom + wCod))
        scratch_env["%fragment-pad"] = [need - 1]
        sub = compile(lam_c, materialize=False, env=scratch_env,
                      _prov_scope=_prov.fork(), _artifact_sink=sink,
                      _already_normalized=True,
                      _track_binders=(lam.name,),
                      _track_env=tuple(iface_ctx),
                      _fragments_in=({"records": records, "ports": port_specs,
                                      "ifaces": {pid: v[:5] for pid, v in iface_specs.items()}}
                                     if records else None))
        arts = sink.get("artifacts", [])
        root = next((a for a in arts if a.occurrence == 0), None)
        if root is None:
            raise ProvenanceError(f"{where}: the retained computation "
                                  f"recorded no root occurrence")
        # The open-Lam rule binds the parameter at [ctx_w, ctx_w + wDom)
        # with the identity permutation at entry: those ARE its lines.
        binder_lines = tuple(range(ctx_w, ctx_w + wDom))
        layout = sink.get("lam_layouts", {}).get(lam.name)
        if layout is not None:
            # the tracked parameter's recorded [A-slot | B-slot]: the slot
            # from its ports and the body's actual result lines, never a
            # context leftover (an enclosing provider's spare line) read off
            # the whole egress
            bundle_lines = tuple(layout[0]) + tuple(layout[1])
        else:
            bundle_lines = tuple(root.egress_wires)      # [dom-slot | cod-slot]
        if len(bundle_lines) != wDom + wCod:
            raise ProvenanceError(
                f"{where}: the retained computation's recorded egress names "
                f"{len(bundle_lines)} wires for a {wDom}+{wCod} bundle")
        frag = _RetainedFragment(_get_sub_cmds(sub.circuit),
                                 sub.circuit.phase, sub.circuit.n_qubits,
                                 where)
        for s_, m_ in binds:
            frag.bind(s_, m_, f"{where}: ")
        # the captured context, typed: (name, type, scratch lines) per
        # variable, for the cut records of a later application
        frag.context = tuple((name, ty, tuple(scratch_env[name]))
                             for name, ty in fv
                             if name not in records and name not in iface_ctx) + import_ctx
        frag.lineage = sink.get("port_lineage", {})
        frag.binder_ports = sink.get("binder_ports", {})
        frag.handle_lines = frozenset(
            l for nm in list(iface_ctx) for l in scratch_env[nm])
        if records:
            # the imported values are consumed by this value now
            for fc_o in imported:
                if fc_o in pending_fragments:
                    pending_fragments.remove(fc_o)
                fragments.pop(fc_o.carrier, None)
            # a port view settles only the cells the computation CHANGED:
            # the enclosing scope may consume or rebind the others meanwhile
            frag.port_views = {
                g: (list(cells),
                    [None if sp is None else scratch_env[sp[0]][sp[1]]
                     for sp in port_specs[g]])
                for g, cells in sink.get("port_views", {}).items()}
            frag.proxy_exports = tuple(
                (iface_specs[pid][5], ex)
                for pid, ex in sink.get("proxy_exports", {}).items())
            frag.frozen_in = sink.get("frozen", {})
            frag.iface_hosts = {pid: v[5] for pid, v in iface_specs.items()}
        if iface_ctx:
            tables = sink.get("port_tables", {})
            calls = []
            for name, hi in iface_ctx.items():
                if name not in tables:
                    raise ProvenanceError(
                        f"{where}: interface {name!r} recorded no port table "
                        f"in the nested computation")
                cells, start, _w = tables[name]
                wA_ = width(hi.a_ty)

                def _delivered(lo, w_, what):
                    got = []
                    for i in range(w_):
                        hist = [l for l in frag.lineage.get((id(cells), start + lo + i), ())
                                if l is not None]
                        if not hist:
                            raise UnsupportedFrame(
                                f"{where}: the nested computation never connects "
                                f"{what} of the interface {name!r} (port "
                                f"{lo + i} unconnected)")
                        got.append(hist[-1])
                    return tuple(got)
                delivered = _delivered(0, wA_, "the argument")
                b_lines = list(scratch_env[name][wA_:])
                b_plan = None
                if _contains_lolli(hi.b_ty):
                    # the answer is (or holds) a callable: each callable leaf's
                    # question lines are what the computation delivered into
                    # that leaf's domain port, its answer lines the leaf's
                    # codomain slice; data leaves are plain result lines
                    b_plan, lo = [], 0

                    def _b_leaves(ty, lines):
                        if isinstance(ty, Ten):
                            wl = width(ty.left)
                            return _b_leaves(ty.left, lines[:wl]) + \
                                _b_leaves(ty.right, lines[wl:])
                        return [(ty, list(lines))]
                    for leaf_ty, leaf_lines in _b_leaves(hi.b_ty, b_lines):
                        if isinstance(leaf_ty, Arrow):
                            wd = width(leaf_ty.dom)
                            b_plan.append((leaf_ty,
                                           _delivered(wA_ + lo, wd, "a callable answer's question"),
                                           tuple(leaf_lines[wd:])))
                        else:
                            b_plan.append((leaf_ty, None, tuple(leaf_lines)))
                        lo += len(leaf_lines)
                calls.append((hi, delivered, tuple(b_lines), b_plan))
            frag.iface_calls = tuple(calls)
        return frag, binder_lines, bundle_lines, arts, [m for _, m in binds]

    def _shift_b_plan(bp, f):
        if bp is None:
            return None
        return [(ty, (None if d is None else tuple(f(l) for l in d)),
                 tuple(f(l) for l in c)) for ty, d, c in bp]

    def _retain_lambda_handle(lam, env_, *, where, label):
        """A LAMBDA VALUE as a retained fragment under a fresh handle: its
        carrier is not chosen here -- the consumer that realizes it does
        (an abstract head's own domain slot, free wires at an export). This
        is the one representation of a function value the emitter has; an
        eager lambda in a value position is this, not a body drawn onto
        whatever lines sit at its slot."""
        frag, binder_lines, bundle_lines, _arts, _ctx = \
            _retain_lambda_fragment(lam, env_, where=where)
        wDom = width(lam.dom)
        frag.flush(circ)                     # context-only gates, if any
        key = _new_handle(wDom + width(lam.cod))
        fc = _FragCont(frag, binder_lines, bundle_lines[wDom:], lam.dom,
                       lam.cod, key, label)
        fragments[key] = fc
        pending_fragments.append(fc)
        return fc

    def _retain_value_fragment(lam, env_, offset_, extra, *, where, label):
        """Retain a LAMBDA VALUE (an exported extra, a continuation built by
        the family) on a fresh carrier; returns its _FragCont."""
        frag, binder_lines, bundle_lines, _arts, _ctx = \
            _retain_lambda_fragment(lam, env_, where=where)
        wDom = width(lam.dom)
        frag.flush(circ)                     # context-only gates, if any
        carrier = _fresh_main_wires(wDom + width(lam.cod), offset_, env_,
                                    extra=set(extra) | set(frag.live.values()),
                                    where=where)
        fc = _FragCont(frag, binder_lines, bundle_lines[wDom:], lam.dom,
                       lam.cod, tuple(carrier), label)
        fragments[fc.carrier] = fc
        pending_fragments.append(fc)
        return fc

    def _apply_fragment(t, offset_, env_):
        """Apply(Var k, arg) where k is bound to a retained fragment: the
        argument's wires become the fragment's input lines, every command
        that is now connected is emitted, and the result is read off the
        output lines wherever they ended up."""
        key = tuple(env_[t.f.name])
        fc = fragments.pop(key)
        pending_fragments.remove(fc)
        _apply_fragment_fc(fc, t.arg, offset_, env_,
                           f"Apply (fragment '{t.f.name}')")

    def _apply_fragment_fc(fc, arg_term, offset_, env_, label):
        """Apply the retained value `fc` (already taken off the pending
        list) to the data argument `arg_term`."""
        occ = _cur_occ[0]
        wIn = width(fc.dom)
        # The fragment's still-live context: lines with commands pending or
        # flowing to the result, other than the input lines -- these are
        # part of this application's ingress alongside the argument.
        _pend = {l for i in fc.frag.pending() for l in fc.frag.lines[i]}
        _pend |= set(fc.out_lines)
        ctx_main = [fc.frag.live[l] for l in sorted(_pend)
                    if l in fc.frag.live and l not in fc.in_lines]
        _a_arg = go(arg_term, offset_, env_)
        data = [p.new_to_old[offset_ + i] for i in range(wIn)]
        for s_, m_ in zip(fc.in_lines, data):
            sp_ = _connect_in_line(fc, s_, m_, f"{label}: ")
            if sp_ is not None:
                # the line the port held before the delivery is displaced:
                # it stays in this scope as a spent line and leaves an
                # alternative with the port's view
                port_displaced.setdefault(tuple(fc.port_targets[s_]), []).append(int(sp_))
        _run_fragment_ifaces(fc, offset_, env_, label)
        fc.frag.flush(circ)
        if fc.frag.pending():
            raise UnsupportedFrame(
                f"Apply (fragment): {len(fc.frag.pending())} command(s) of the "
                f"retained {fc.label} act on lines connected neither to its "
                f"context nor to its argument; refusing rather than dropping "
                f"them")
        out = []
        for s_ in fc.out_lines:
            if s_ not in fc.frag.live:
                raise ProvenanceError(
                    f"Apply (fragment): result line {s_} of the retained "
                    f"{fc.label} was never connected")
            out.append(fc.frag.live[s_])
        # a result read off a context function's answer cell spends that
        # cell: the line leaves as data and the port no longer owns it
        for _nm, (cells_, start_, w_) in ports.items():
            for j_ in range(w_):
                if cells_[start_ + j_] is not None and int(cells_[start_ + j_]) in out:
                    cells_[start_ + j_] = None
        _route_wires_to(out, offset_, "Apply (fragment)")
        # The application's REAL cut (appcut:beta model): ingress = the
        # actual argument lifted from its recorded placement beside the
        # retained value's captured context as typed factors (their original
        # types, codes, owners, on their live lines); egress = the computed
        # result, one factor typed R with an issued result face.
        # the cut's ingress: the argument, the value's own captured context,
        # and the lexical resources of every provider its discharge ran
        # (owed calls, transitively), each owner once
        context = _context_factor(fc, "retained", exclude=data)
        covered = set(data) | {w for _f, pl in context for w in pl}
        for hi_ in _reachable_ifaces(fc):
            _al, phys = _scope_ifaces([hi_.provider], env_)
            context += _binding_factors(phys, env_, covered, _cut_ids[occ],
                                        "retained-provider")
        _publish_retained_cut(occ, _a_arg, context, out, fc.cod, "retained")
        if explain:
            log.append(f"{label}: argument on {data}, result on {out}")

    def _force_fragment_onto_carrier(fc):
        """A retained value that was never applied IS its carrier bundle: the
        input enters on the carrier's dom wires and the result must leave on
        its cod positions (an eager lambda value's layout)."""
        nonlocal p
        wIn = width(fc.dom)
        for s_, m_ in zip(fc.in_lines, fc.carrier[:wIn]):
            _connect_in_line(fc, s_, m_, "root (fragment): ")
        _run_fragment_ifaces(fc, 0, {}, "root (fragment)")
        fc.frag.flush(circ)
        if fc.frag.pending():
            raise UnsupportedFrame(
                f"root: {len(fc.frag.pending())} command(s) of the retained "
                f"{fc.label} act on lines connected to nothing")
        out = [fc.frag.live[s_] for s_ in fc.out_lines]
        for cw, om in zip(fc.carrier[wIn:], out):
            if cw == om:
                continue
            inv = inverse(p)
            pc, po = inv.new_to_old[cw], inv.new_to_old[om]
            tr = list(range(len(p.new_to_old)))
            tr[pc], tr[po] = po, pc
            p = compose(WirePerm(len(tr), tr), p)
        if explain:
            log.append(f"root: forced retained {fc.label} onto its carrier "
                       f"{fc.carrier}")

    def _a_root_cut(arts):
        root = next((a for a in arts if a.occurrence == 0), None)
        return root.cut_id if root is not None else "retained"

    def _capture_fragment(t, lam, offset_, env_):
        """Capture of a CONCRETE computation λh. body: retain body with h
        abstract; the hole's argument lines are the P ports (connected,
        flushed up to the hole), its answer lines the Q ports, the result
        lines the R ports. All three are read from the sub-compilation's
        recorded authorities, never from slot arithmetic."""
        occ = _cur_occ[0]
        wP, wQ, wR = width(t.p), width(t.q), width(t.r)
        frag, binder_lines, bundle_lines, arts, ctx_main = \
            _retain_lambda_fragment(lam, env_, where="Capture")
        question, answer, r_lines, hole, targets = _hole_ports(
            lam, arts, binder_lines, bundle_lines, "Capture", frag=frag)
        _bind_port_targets(targets, env_)
        _ctx_of = {}
        for _cn, _cty, _cls in frag.context:
            for _i, _l in enumerate(_cls):
                _ctx_of[_l] = (_cn, _i)
        if question and all(l in _ctx_of for l in question) and \
                len({_ctx_of[l][0] for l in question}) == 1 and \
                [_ctx_of[l][1] for l in question] == list(range(
                    _ctx_of[question[0]][1], _ctx_of[question[0]][1] + wP)):
            _qn, _qlo = _ctx_of[question[0]]
            if _qn in env_ and not _is_handle(env_[_qn]):
                _port_bind(_qn, env_[_qn])
                _forwarded_question[id(t)] = (_qn, _qlo)
        frag.flush(circ)              # everything upstream of the hole
        q_main = []
        for s_ in question:
            if s_ not in frag.live:
                raise ProvenanceError(
                    f"Capture: question line {s_} is not connected to the "
                    f"environment")
            q_main.append(frag.live[s_])
        # The continuation is a HANDLE in the value environment: typed
        # identity, answer input and result output lines, captured context.
        # It reserves no wire; applying it connects lines, exporting it as a
        # carrier realizes one then.
        key = _new_handle(wQ + wR)
        fc = _FragCont(frag, answer, r_lines, t.q, t.r, key,
                       "capture continuation", port_targets=targets)
        fragments[key] = fc
        pending_fragments.append(fc)
        _route_wires_to(q_main, offset_, "Capture")
        # ---- the issued result record ---------------------------------
        # The P component is a PHYSICAL face: its factor is issued from the
        # hole's recorded AppCut operand egress (the question as the
        # computation upstream of the hole left it), placed on the question's
        # main lines, with P's canonical codes. The egress chart of this
        # occurrence is exactly that factor; the ingress chart is the
        # captured context on its recorded lines.
        reg = len(p.new_to_old)
        cut = _cut_ids[occ]
        if hole is not None and hole.selected_boundary is not None \
                and not isinstance(hole.selected_boundary, str) \
                and hole.selected_boundary.egress.route is not None:
            _ops = [f for f in hole.selected_boundary.egress.route.parts
                    if f.role == "operand"]
            q_ref = SourcePortRef(
                ref=(_ops[0].factor_id if _ops else str(hole.cut_id)),
                origin_cut=hole.cut_id, path=("capture", "question"))
        else:
            # the hole is reached through a context function's domain: the
            # question is that function's own port, recorded by lineage
            q_ref = SourcePortRef(
                ref=f"capture-question:{cut}", origin_cut=_a_root_cut(arts),
                path=("capture", "question", "forwarded"))
        p_codes = tuple(canonical_frame(t.p).codes)
        P_factor = ChartFactor(
            factor_id=f"capture-question:{cut}",
            source=FactorSource((q_ref,)),
            name="P", owner=cut, n_qubits=wP, codes=p_codes,
            role="residual", logical=t.p)
        rep_e, pl_e = scatter_repart((tuple(q_main),), reg)
        egr = par_then_repart((P_factor,), rep_e, reg, "capture^+",
                              placements=pl_e, kind="scatter")
        egr.validate_joint()
        # the captured context as the fragment records it: its live main
        # lines, typed -- an outer retained value merged into this fragment
        # contributes its own captured context, a handle contributes none
        ctx_tys = [ty for _n, ty, _ls in frag.context]
        ctx_main = [frag.live[l] for _n, _ty, ls in frag.context for l in ls]
        if ctx_tys:
            gamma_ty = ctx_tys[0]
            for ty in ctx_tys[1:]:
                gamma_ty = Ten(gamma_ty, ty)
        else:
            gamma_ty = Unit()
        G_factor = ChartFactor(
            factor_id=f"capture-context:{cut}",
            source=FactorSource((SourcePortRef(
                ref=str(_a_root_cut(arts)), origin_cut=_a_root_cut(arts),
                path=("capture", "context")),)),
            name="Gamma", owner=cut, n_qubits=width(gamma_ty),
            codes=tuple(canonical_frame(gamma_ty).codes),
            role="operand", logical=gamma_ty)
        rep_i, pl_i = scatter_repart((tuple(ctx_main),), reg)
        ing = par_then_repart((G_factor,), rep_i, reg, "capture^-",
                              placements=pl_i, kind="scatter")
        ing.validate_joint()
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin="capture:result",
            authority=DERIVED)
        p_face = CutFace(
            factor_ids=(P_factor.factor_id,), polarity="egress",
            cut_id=cut, origin_cut=q_ref.origin_cut,
            codes=p_codes, placement=tuple(q_main),
            labels=tuple(range(len(p_codes))), n_labels=len(p_codes),
            alphabet=p_codes, interface_wires=tuple(q_main),
            fibre_sizes=tuple([1] * len(p_codes)),
            role="residual", logical=t.p, whole_chart=False)
        _letpair_face_sink[occ] = (None, p_face)
        _face_sink[occ] = (None, p_face)
        _frame_in_override[occ] = canonical_frame(gamma_ty, label="capture^-")
        _placement_sink[occ] = tuple(ctx_main)
        _frame_override[occ] = canonical_frame(t.p, label="capture^+")
        _egress_sink[occ] = tuple(q_main)
        _result_faces_sink[occ] = {P_factor.factor_id: p_face}
        _cr_cap = ContinuationResult(
            logical=Ten(t.p, Arrow(t.q, t.r)),
            tree=TensorResult(
                PlacedResult(occ, "egress", P_factor.factor_id, t.p),
                RetainedResult(f"retained:{cut}", Arrow(t.q, t.r), key),
                Ten(t.p, Arrow(t.q, t.r))))
        _cont_result_sink[occ] = _cr_cap
        if id(t) not in _destructured:
            _export_at_node(occ, _cr_cap, offset_, env_, "Capture (export)")
        if explain:
            log.append(f"Capture(P={t.p}, Q={t.q}, R={t.r}): retained "
                       f"{len(frag.cmds)} command(s); question on {q_main}, "
                       f"continuation handle {key}")

    # ---------------- the family on the common cut rule ----------------

    def _hole_ports(lam, arts, binder_lines, bundle_lines, where, frag=None):
        """For a retained `λh. body` whose parameter is an arrow: the hole's
        (question lines, answer lines, result lines, port targets) in the
        scratch register, read from the binder's recorded PORT LINEAGE.

        The body connects the hole once, linearly: a direct call `h p`
        delivers p's line into h.dom, and the answer arrives on h's own cod
        line; handing h to a context function (`g h`, or through further
        applications) swaps h's cells with g's domain slots, so h.dom then
        names the line g hands as ITS question and h.cod the line g reads
        the answer from -- a context port the consumer must deliver into.
        Nothing is inferred from the body's syntax."""
        wP = width(lam.dom.dom)
        wQ = width(lam.dom.cod)
        own_answer = tuple(binder_lines[wP:wP + wQ])
        if frag is None or lam.name not in frag.binder_ports:
            raise ProvenanceError(
                f"{where}: the retained computation's parameter {lam.name!r} "
                f"recorded no port table")
        cells, start, _w = frag.binder_ports[lam.name]
        lineage = frag.lineage
        ctx_of = {}
        for cname, _cty, clines in frag.context:
            for i, l in enumerate(clines):
                ctx_of[l] = (cname, i)
        question = []
        for i in range(wP):
            hist = [l for l in lineage.get((id(cells), start + i), ())
                    if l is not None]
            if not hist:
                raise UnsupportedFrame(
                    f"{where}: the retained computation never connects its "
                    f"parameter {lam.name!r}'s question port {i}; the hole "
                    f"has no recorded question")
            question.append(hist[-1])
        answer, targets = [], {}
        for j in range(wQ):
            hist = [l for l in lineage.get((id(cells), start + wP + j), ())
                    if l is not None]
            if hist and hist[-1] != own_answer[j] \
                    and hist[-1] not in frag.handle_lines:
                line = hist[-1]
                if line not in ctx_of:
                    raise ProvenanceError(
                        f"{where}: the hole's answer port {j} was rebound to "
                        f"line {line}, which is neither its own line nor a "
                        f"context port")
                answer.append(line)
                targets[line] = ctx_of[line]
            else:
                # the answer arrives on the hole's own line; an identification
                # with an outer handle's argument line is realized by the
                # fragment merge, not by a port delivery
                answer.append(own_answer[j])
        r_lines = tuple(bundle_lines[wP + wQ:])
        holes = [a for a in arts
                 if isinstance(a.term, Apply) and isinstance(a.term.f, Var)
                 and a.term.f.name == lam.name]
        hole = holes[0] if len(holes) == 1 else None
        return tuple(question), tuple(answer), r_lines, hole, targets

    def _bind_port_targets(targets, env_):
        """The context functions a retained computation delivers into are
        tracked heads of the enclosing table from now on."""
        for name, _idx in targets.values():
            if name in env_ and not _is_handle(env_[name]):
                _port_bind(name, env_[name])

    def _connect_in_line(fc, s_, m_, where):
        """Connect one input line of a retained value to main line m_: a
        scratch binding, or -- for a line the body delivered into a context
        port -- a delivery into that port of the enclosing table. Returns
        the line the port held before (the spent line), else None."""
        tgt = fc.port_targets.get(s_)
        if tgt is None:
            fc.frag.bind(s_, m_, where)
            return None
        name, idx = tgt
        if name not in ports:
            raise ProvenanceError(
                f"{where}{fc.label}: context function {name!r} is not a "
                f"tracked head, so its port cannot receive the answer")
        cells, start, _w = ports[name]
        spent = cells[start + idx]
        _side_of(name, idx).put(0, int(m_))
        return spent

    def _run_fragment_ifaces(fc, offset_, env_, where):
        """The enclosing handled interfaces a retained value calls: once
        the lines it delivers into the interface's argument port are live,
        the provider runs on them (its own context from the enclosing
        environment, its extra exported once) and its answer is bound to the
        value's result lines, in dependency order."""
        todo = list(fc.frag.iface_calls)
        while todo:
            fc.frag.flush(circ)
            # dependency order: a call whose argument lines are live runs
            # first (g (f (h x)) runs f, binds its answer, then g)
            ready = [c for c in todo if all(l in fc.frag.live for l in c[1])]
            if not ready:
                raise ProvenanceError(
                    f"{where}: the retained value calls interface "
                    f"{todo[0][0].index} on lines not yet connected")
            hi, dom_lines, cod_lines, b_plan = ready[0]
            todo.remove(ready[0])
            d_main = [fc.frag.live[l] for l in dom_lines]
            lam_u = _find_lam(hi.provider, term_env)
            if lam_u is not None:
                env_u = {**env_, lam_u.name: list(d_main)}
                _prev = _bind_ids(**{lam_u.name: 1})
                try:
                    fc_b = _emit_provider_body(lam_u, hi, env_u, offset_,
                                               f"{where} (interface)",
                                               call=(True if b_plan else None))
                finally:
                    _unbind_ids(_prev)
                if fc_b is not None:
                    # the answer tree: a callable leaf is connected to the
                    # question the computation delivered into its domain port
                    # and its own result bound to the leaf's answer lines;
                    # a data leaf is bound to its result lines
                    leaves_t = []

                    def _tleaves(node):
                        if node[0] == "ten":
                            _tleaves(node[1]); _tleaves(node[2])
                        else:
                            leaves_t.append(node)
                    _tleaves(fc_b)
                    if b_plan is None or len(leaves_t) != len(b_plan):
                        raise ProvenanceError(
                            f"{where}: the answer tree of interface {hi.index} "
                            f"does not follow its type leaves")
                    for node, (lty, q_lines, r_lines) in zip(leaves_t, b_plan):
                        if node[0] == "retained":
                            fc_ans = node[1]
                            if q_lines is None or len(fc_ans.in_lines) != len(q_lines):
                                raise ProvenanceError(
                                    f"{where}: the callable answer of interface "
                                    f"{hi.index} has no delivered question")
                            for s_, l_ in zip(fc_ans.in_lines, q_lines):
                                fc_ans.frag.bind(s_, fc.frag.live[l_], f"{where}: ")
                            _run_fragment_ifaces(fc_ans, offset_, env_, where)
                            fc_ans.frag.flush(circ)
                            if fc_ans.frag.pending():
                                raise UnsupportedFrame(
                                    f"{where}: the callable answer of interface "
                                    f"{hi.index} keeps commands on unconnected lines")
                            for l_, s_ in zip(r_lines, fc_ans.out_lines):
                                fc.frag.bind(l_, fc_ans.frag.live[s_], f"{where}: ")
                            if fc_ans in pending_fragments:
                                pending_fragments.remove(fc_ans)
                            fragments.pop(fc_ans.carrier, None)
                        else:
                            for l_, m_ in zip(r_lines, node[2]):
                                fc.frag.bind(l_, m_, f"{where}: ")
                    continue
            else:
                # the lines delivered are a tracked port's own (the question
                # of the enclosing lambda's binder): the call is the ordinary
                # application of the abstract provider to that port, so the
                # two ports pair by identity exactly as a direct call does
                src = next((nm for nm in ports if nm in env_
                            and not _is_handle(env_[nm])
                            and _port_lines(nm) == list(d_main)), None)
                if src is None:
                    # the question travelled through a port VIEW that this
                    # application consumed: the port whose lineage ends on
                    # these lines is re-opened on them, so the call pairs the
                    # two ports by identity exactly as a direct call does
                    for nm in ports:
                        if nm not in env_ or _is_handle(env_[nm]):
                            continue
                        cells, start, w_ = ports[nm]
                        if w_ != len(d_main) or any(cells[start + i] is not None
                                                    for i in range(w_)):
                            continue
                        hist = [port_lineage.get((id(cells), start + i), [])
                                for i in range(w_)]
                        if all(h and h[-1] == m for h, m in zip(hist, d_main)) \
                                or list(env_[nm]) == list(d_main):
                            for i, m in enumerate(d_main):
                                cells[start + i] = m
                            src = nm
                            break
                if src is not None:
                    go(Apply(hi.provider, Var(src, hi.a_ty)), offset_, env_)
                else:
                    tmp = _fresh_name("ifarg", set(env_))
                    env_t = {**env_, tmp: list(d_main)}
                    _prev = _bind_ids(**{tmp: 1})
                    try:
                        go(Apply(hi.provider, Var(tmp, hi.a_ty)), offset_, env_t)
                    finally:
                        _unbind_ids(_prev)
                wB_ = width(hi.b_ty)
                hi.export([p.new_to_old[offset_ + wB_ + j]
                           for j in range(width(hi.k_ty))], f"{where}: ")
            b_main = [p.new_to_old[offset_ + i] for i in range(width(hi.b_ty))]
            for l, m in zip(cod_lines, b_main):
                fc.frag.bind(l, m, f"{where}: ")
        if fc.frag.iface_calls:
            fc.frag.flush(circ)
        _settle_scope(fc, where)

    def _publish_realized_value(occ, fc, ctx_factors, layout, carrier_in, ty):
        """The cut of a retained value realized as a function carrier: its
        ingress is its captured context (typed, on its live lines) beside the
        carrier it was realized on, typed by the arrow; its egress the value
        on its [dom | cod] layout, typed by the arrow, beside every context
        or carrier line that is not part of the layout (spent, with its own
        codes)."""
        cut = _cut_ids[occ]
        reg = len(p.new_to_old)
        car = tuple(carrier_in if carrier_in is not None else fc.carrier)
        codes = tuple(canonical_frame(ty).codes)
        in_factors = [f for f, _pl in ctx_factors]
        in_places = [tuple(pl) for _f, pl in ctx_factors]
        if carrier_in is not None:
            # realized on an abstract head's own domain slot: those lines
            # enter too (the value's layout is built over them)
            in_factors.append(ChartFactor(
                factor_id=f"carrier-in:{cut}",
                source=FactorSource((SourcePortRef(
                    ref=f"carrier-in:{cut}", origin_cut=cut,
                    path=("export", "carrier", "ingress")),)),
                name=fc.label, owner=cut, n_qubits=len(car), codes=codes,
                role="operand", logical=ty))
            in_places.append(car)
        if not in_factors:
            # a closed value with no context: a dimension-1 factor on no wire
            in_factors.append(ChartFactor(
                factor_id=f"unit:{cut}",
                source=FactorSource((SourcePortRef(
                    ref=f"unit:{cut}", origin_cut=cut, path=("unit",)),)),
                name="I", owner=cut, n_qubits=0, codes=(0,), role="operand",
                logical=Unit()))
            in_places.append(())
        rep_i, pl_i = scatter_repart(tuple(in_places), reg)
        ing = par_then_repart(tuple(in_factors), rep_i, reg, "export^-",
                              placements=pl_i, kind="scatter")
        ing.validate_joint()
        fid = f"realized:{cut}"
        out_factors = [ChartFactor(
            factor_id=fid,
            source=FactorSource((SourcePortRef(
                ref=fid, origin_cut=cut, path=("export", "value")),)),
            name=fc.label, owner=cut, n_qubits=len(layout), codes=codes,
            role="residual", logical=ty)]
        out_places = [tuple(layout)]
        in_lines = [w for pl in in_places for w in pl]
        spent = list(remaining(in_lines, layout))
        if spent:
            bundles = [(f.name, f.logical, list(pl)) for f, pl in
                       zip(in_factors, in_places) if f.logical is not None]
            for f_, pl_ in _spent_factors(cut, bundles, spent, "export"):
                out_factors.append(f_)
                out_places.append(pl_)
        rep_e, pl_e = scatter_repart(tuple(out_places), reg)
        egr = par_then_repart(tuple(out_factors), rep_e, reg, "export^+",
                              placements=pl_e, kind="scatter")
        egr.validate_joint()
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin="value:realized", authority=DERIVED)
        face = CutFace(
            factor_ids=(fid,), polarity="egress", cut_id=cut, origin_cut=cut,
            codes=codes, placement=tuple(layout),
            labels=tuple(range(len(codes))), n_labels=len(codes),
            alphabet=codes, interface_wires=tuple(layout),
            fibre_sizes=tuple([1] * len(codes)), role="residual",
            logical=ty, whole_chart=False)
        _face_sink[occ] = (None, face)
        _letpair_face_sink[occ] = (None, face)
        _frame_override[occ] = canonical_frame(ty, label="export^+")
        _frame_in_override[occ] = canonical_frame(
            _ten_of_tys([f.logical for f in in_factors]), label="export^-")
        _placement_sink[occ] = tuple(in_lines)
        _egress_sink[occ] = tuple(layout)

    def _relevant_lines(fc):
        """The scratch lines of a retained value that still matter: lines of
        its pending commands, its open ports, and its result. A context line
        it has already consumed (a question that left as the capture's P) is
        not imported into another scope -- it is that scope's own data."""
        fr = fc.frag
        rel = {l for i in fr.pending() for l in fr.lines[i]}
        rel |= set(fc.in_lines) | set(fc.out_lines)
        rel |= set(fc.hole_question) | set(fc.hole_answer)
        rel |= set(fc.port_targets)
        return rel

    def _settle_scope(fc, where):
        """What the value's body changed in the scope state it imported --
        the cells of enclosing port tables it delivered into, the extras of
        enclosing providers it called -- takes effect now that its lines are
        connected to this scope's wires."""
        fr = fc.frag
        if not fr.port_views and not fr.proxy_exports:
            return
        fr.flush(circ)
        for g, (cells, init) in fr.port_views.items():
            if g not in ports:
                raise ProvenanceError(
                    f"{where}: the connected value delivered into {g!r}, which "
                    f"is no longer a tracked head")
            ocells, ostart, ow = ports[g]
            if ow != len(cells):
                raise ProvenanceError(
                    f"{where}: the port view of {g!r} has {len(cells)} cells, "
                    f"the table {ow}")
            for j, l in enumerate(cells):
                if l == init[j]:
                    continue                      # untouched by the value
                if l is None:
                    ocells[ostart + j] = None
                elif l in fr.live:
                    ocells[ostart + j] = int(fr.live[l])
                else:
                    raise ProvenanceError(
                        f"{where}: the port view of {g!r} holds line {l}, "
                        f"not yet connected")
        for hi_o, ex in fr.proxy_exports:
            if ex[0] == "lines":
                hi_o.export([int(fr.live[l]) for l in ex[1]], f"{where}: ")
            else:
                rec = fr.frozen_in[ex[1]]
                ctx_lines = [l for _n, _ty, ls in rec["context"] for l in ls]
                main = [int(fr.live[l]) for l in ctx_lines]
                hi_o.export_retained(
                    _rehost_frozen(ex[1], (fr.frozen_in,), main, hi_o.k_ty,
                                   f"extra K_{hi_o.index}", hosts=fr.iface_hosts),
                    f"{where}: ")
        fr.port_views = {}
        fr.proxy_exports = ()

    def _retain_value(lam, env_, *, where, label):
        """Retain a lambda VALUE as a handle: no carrier. Its upstream
        (context-only) commands are emitted now; if its parameter is an
        arrow applied directly inside, the hole's ports are recorded so a
        later application can connect them."""
        frag, binder_lines, bundle_lines, arts, _ctx = \
            _retain_lambda_fragment(lam, env_, where=where)
        frag.flush(circ)
        wDom = width(lam.dom)
        key = _new_handle(wDom + width(lam.cod))
        hq, ha = (), ()
        targets = {}
        if isinstance(lam.dom, Arrow):
            hq, ha, _r, _hole, targets = _hole_ports(
                lam, arts, binder_lines, bundle_lines, where, frag=frag)
        if targets:
            _bind_port_targets(targets, env_)
        fc = _FragCont(frag, binder_lines, bundle_lines[wDom:], lam.dom,
                       lam.cod, key, label, hole_question=hq, hole_answer=ha,
                       port_targets=targets)
        fragments[key] = fc
        pending_fragments.append(fc)
        return fc

    def _publish_retained_cut(occ, arg_art, ingress_factors, out, cod_ty,
                              label, retained=None, result=None):
        """The real cut of an application that consumed a retained value
        (appcut:beta model): ingress = the actual argument's boundary lifted
        from its recorded placement with lineage (or the given typed
        factors), egress = the computed result as one factor typed cod_ty on
        the result lines, with an issued result face."""
        reg = len(p.new_to_old)
        cut = _cut_ids[occ]
        in_face = None
        for _f, _pl in ingress_factors or ():
            scope_consumed.update(int(w) for w in _pl)
        if arg_art is not None:
            scope_consumed.update(int(w) for w in arg_art.ingress_wires)
        if arg_art is not None:
            _sb_a = arg_art.selected_boundary
            if _sb_a is None or isinstance(_sb_a, str):
                raise ProvenanceError(
                    f"{label}: the argument recorded no selected boundary")
            if _sb_a.ingress.space == "ambient":
                ing = _sb_a.ingress
                # the adopted chart keeps the argument's ingress face, recut
                # here: a consumer asking which root this occurrence's operand
                # serves reads the face, not an ambiguous multi-root record
                _src_face = (getattr(arg_art, "letpair_ingress_face", None)
                             or getattr(arg_art, "ingress_face", None))
                if _src_face is not None:
                    in_face = _src_face.recut(cut, "ingress")
            else:
                _cr = _child_root(arg_art, "ingress")
                ing = _lift_chart(
                    _sb_a.ingress, tuple(arg_art.ingress_wires), reg,
                    f"{label}^-",
                    port=SourcePortRef(ref=str(arg_art.cut_id),
                                       origin_cut=arg_art.cut_id,
                                       path=("retained", "ingress"),
                                       root=_link(_cr if _cr is not None
                                                  else arg_art.cut_id,
                                                  "ingress")))
            if ingress_factors:
                # the captured context beside the argument, by recorded
                # identity: the lifted argument's own factors joined with the
                # context factors -- a scatter schedule by par, a RELATIONAL
                # argument (a JoinRoute: a coherent block's correlated
                # states) by the relational product that keeps its rows
                rt = ing.route
                if rt is None:
                    raise UnsupportedFrame(
                        f"{label}: the argument's lifted ingress records no "
                        f"route, so captured context cannot be placed beside "
                        f"it")
                if rt.reconstructible:
                    factors = tuple(rt.parts) + tuple(f for f, _ in ingress_factors)
                    places = tuple(tuple(pl) for pl in rt.placements) + tuple(
                        tuple(pl) for _, pl in ingress_factors)
                    rep_i, pl_i = scatter_repart(places, reg)
                    ing = par_then_repart(factors, rep_i, reg, f"{label}^-",
                                          placements=pl_i, kind="scatter")
                    ing.validate_joint()
                else:
                    ing = _join_with_factors(rt, ingress_factors, reg,
                                             f"{label}^-")
        else:
            factors, places = zip(*ingress_factors) if ingress_factors else ((), ())
            rep_i, pl_i = scatter_repart(tuple(tuple(pl) for pl in places), reg)
            ing = par_then_repart(tuple(factors), rep_i, reg, f"{label}^-",
                                  placements=pl_i, kind="scatter")
            ing.validate_joint()
        # ---- the issued result -------------------------------------------
        # `result` describes the computed value as a tree mirroring its
        # tensor shape: ("placed", ty, lines) data on lines, ("retained", fc,
        # ty) a lambda value kept as a handle (no lines), ("ten", l, r, ty)
        # -- issued when a lambda component forces a tree. Without one: a
        # retained lambda (`retained`), or the whole placed value on `out`.
        r_codes = tuple(canonical_frame(cod_ty).codes)
        if result is None:
            if retained is not None:
                result = ("retained", retained, cod_ty)
            else:
                result = ("placed", cod_ty, tuple(out))

        def _res_factor(fid, name, ty, lines, path, codes=None):
            return ChartFactor(
                factor_id=fid,
                source=FactorSource((SourcePortRef(
                    ref=fid, origin_cut=cut, path=path),)),
                name=name, owner=cut, n_qubits=len(lines),
                codes=(tuple(canonical_frame(ty).codes) if codes is None
                       else codes),
                role="residual", logical=ty)

        def _res_face(f, lines, whole):
            codes = tuple(f.codes)
            return CutFace(
                factor_ids=(f.factor_id,), polarity="egress",
                cut_id=cut, origin_cut=cut, codes=codes,
                placement=tuple(lines), labels=tuple(range(len(codes))),
                n_labels=len(codes), alphabet=codes,
                interface_wires=tuple(lines),
                fibre_sizes=tuple([1] * len(codes)),
                role="residual", logical=f.logical, whole_chart=whole)

        factors_e, places_e, faces, placed_lines, placed_tys = [], [], {}, [], []
        has_retained = [False]

        def build(node, path):
            kind = node[0]
            if kind == "placed":
                _k, ty, lines = node
                fid = f"retained-result:{cut}" + ("" if not path else ":" + path)
                f = _res_factor(fid, "R" + ("" if not path else "." + path),
                                ty, tuple(lines), ("retained", "result") + tuple(path))
                factors_e.append(f)
                places_e.append(tuple(lines))
                faces[fid] = _res_face(f, lines, False)
                placed_lines.extend(lines)
                placed_tys.append(ty)
                return PlacedResult(occ, "egress", fid, ty)
            if kind == "retained":
                _k, fc, ty = node
                has_retained[0] = True
                fid = f"retained-result:{cut}" + ("" if not path else ":" + path)
                R0 = _res_factor(fid, fc.label, ty, (), ("retained", "result") + tuple(path),
                                 codes=(0,))
                factors_e.append(R0)
                places_e.append(())
                return RetainedResult(fid, ty, fc.carrier)
            _k, left, right, ty = node
            l_ = build(left, path + "l")
            r_ = build(right, path + "r")
            return TensorResult(l_, r_, ty)

        tree = build(result, "")
        rep_e, pl_e = scatter_repart(tuple(places_e), reg)
        egr = par_then_repart(tuple(factors_e), rep_e, reg, f"{label}^+",
                              placements=pl_e, kind="scatter")
        egr.validate_joint()
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin="appcut:retained",
            authority=DERIVED)
        if faces:
            _result_faces_sink[occ] = faces
        _cont_result_sink[occ] = ContinuationResult(logical=cod_ty, tree=tree)
        if not has_retained[0]:
            # all placed: one whole face over the issued factors
            r_face = CutFace(
                factor_ids=tuple(f.factor_id for f in factors_e),
                polarity="egress", cut_id=cut, origin_cut=cut, codes=r_codes,
                placement=tuple(placed_lines),
                labels=tuple(range(len(r_codes))), n_labels=len(r_codes),
                alphabet=r_codes, interface_wires=tuple(placed_lines),
                fibre_sizes=tuple([1] * len(r_codes)),
                role="residual", logical=cod_ty,
                whole_chart=len(factors_e) > 1)
            _letpair_face_sink[occ] = (in_face, r_face)
            _face_sink[occ] = (in_face, r_face)
            _frame_override[occ] = canonical_frame(cod_ty, label=f"{label}^+")
            _egress_sink[occ] = tuple(placed_lines)
        else:
            # a retained component has no lines: the occurrence's physical
            # egress is the placed part (none for a lambda value)
            if in_face is not None:
                _face_sink[occ] = (in_face, None)
            if placed_tys:
                phys_ty = placed_tys[0]
                for ty in placed_tys[1:]:
                    phys_ty = Ten(phys_ty, ty)
            else:
                phys_ty = Unit()
            r_face = None
            _frame_override[occ] = canonical_frame(phys_ty, label=f"{label}^+")
            _egress_sink[occ] = tuple(placed_lines)
        if arg_art is not None:
            fin_arg = arg_art.input_frame
            if fin_arg is not None and fin_arg.n_qubits == len(arg_art.ingress_wires) \
                    and width(fin_arg.logical) == fin_arg.n_qubits:
                _frame_in_override[occ] = fin_arg
                _placement_sink[occ] = tuple(arg_art.ingress_wires)
        else:
            lines_in = [w for _f, pl in ingress_factors for w in pl]
            tys = [f.logical for f, _pl in ingress_factors]
            if tys:
                lg = tys[0]
                for ty in tys[1:]:
                    lg = Ten(lg, ty)
                _frame_in_override[occ] = canonical_frame(lg, label=f"{label}^-")
                _placement_sink[occ] = tuple(lines_in)
        return r_face

    def _join_with_factors(jr, factors, n, label):
        """A relational argument ingress beside independent context factors:
        frames' relational product, as a chart."""
        new = relational_product(jr, [f for f, _ in factors],
                                 [pl for _, pl in factors], n, label)
        ch = BoundaryChart(n_qubits=n, codes=tuple(new.codes), route=new,
                           label=label, space="ambient",
                           support_wires=tuple(new.support))
        ch.validate_joint()
        return ch

    def _context_factor(fc, label, exclude=()):
        """The retained value's captured context as typed factors on its live
        main lines, for the cut records of its application. Lines named in
        `exclude` (the application's own argument, when the question was a
        context function's port) are not context: a bundle so reduced is
        carried on its remaining lines, typed as the qubit tensor of its
        width, since the recorded logical type no longer describes it."""
        out = []
        excl = set(exclude)
        for name, ty, lines in getattr(fc.frag, "context", ()):
            live = [fc.frag.live.get(s_) for s_ in lines]
            if any(w is None for w in live):
                continue
            # only lines still pending or flowing to the result are context
            # at this cut; consumed ones left with the question
            pend = {l for i in fc.frag.pending() for l in fc.frag.lines[i]}
            pend |= set(fc.out_lines)
            if not any(s_ in pend for s_ in lines):
                continue
            keep = [w for w in live if w not in excl]
            if not keep:
                continue
            cut = _cut_ids[_cur_occ[0]]
            f_ty = ty if len(keep) == len(live) else _qubits_ty(len(keep))
            out.append((ChartFactor(
                factor_id=f"retained-context:{cut}:{name}",
                source=FactorSource((SourcePortRef(
                    ref=f"ctx:{name}", origin_cut=cut,
                    path=("retained", "context", name)),)),
                name=name, owner=cut, n_qubits=len(keep),
                codes=tuple(canonical_frame(f_ty).codes),
                role="operand", logical=f_ty), tuple(keep)))
        return out

    def _apply_retained_hole(fc, arg_term, offset_, env_, label):
        """Apply a retained value whose parameter is an arrow (an open hole)
        to an interface or a function value: the hole's question feeds the
        argument, the argument's result feeds the hole's answer, then the
        dependent commands run and the result is read off."""
        occ = _cur_occ[0]
        fc.frag.flush(circ)
        q_main = []
        for s_ in fc.hole_question:
            if s_ not in fc.frag.live:
                raise ProvenanceError(
                    f"{label}: the retained value's question line {s_} is not "
                    f"connected")
            q_main.append(fc.frag.live[s_])
        wB_ = width(fc.dom.cod)
        hi = (term_env.get(arg_term.name) if isinstance(arg_term, Var)
              else None)
        q_ty = fc.dom.dom

        def _question_factor():
            return [(ChartFactor(
                factor_id=f"retained-question:{_cut_ids[occ]}",
                source=FactorSource((SourcePortRef(
                    ref=f"question:{_cut_ids[occ]}",
                    origin_cut=_cut_ids[occ],
                    path=("retained", "question")),)),
                name="Q", owner=_cut_ids[occ], n_qubits=len(q_main),
                codes=tuple(canonical_frame(q_ty).codes),
                role="operand", logical=q_ty), tuple(q_main))]

        def _into_abstract_head(head, lo, a_ty_, b_ty_):
            """the hole's question flows into the abstract head's domain
            port at slice `lo`; the head's answer port lines are the hole's
            answer -- typed port pairing, no gate"""
            _port_bind(head, env_[head])
            _deliver(a_ty_, _side_of(head, lo), _Side(lines=list(q_main)),
                     identify=False)
            ans = _port_lines(head, lo + width(a_ty_), width(b_ty_))
            if any(w is None for w in ans):
                raise ProvenanceError(
                    f"{label}: the head {head!r} has no answer port left")
            cells, start, _ = ports[head]
            for i in range(width(b_ty_)):
                cells[start + lo + width(a_ty_) + i] = None
            return list(ans)
        b_main = None
        if isinstance(hi, _HandledIface):
            lam_u = _find_lam(hi.provider, term_env)
            term_env.pop(arg_term.name, None)
            if lam_u is not None:
                env_u = {**env_, lam_u.name: list(q_main)}
                _prev = _bind_ids(**{lam_u.name: 1})
                try:
                    _emit_provider_body(lam_u, hi, env_u, offset_,
                                        f"{label} (interface)")
                finally:
                    _unbind_ids(_prev)
            elif isinstance(hi.provider, Var) and hi.provider.name in env_:
                # an abstract provider: its [A | B | K] bundle; the question
                # enters A, B answers the hole, K is the family's extra
                uname = hi.provider.name
                b_main = _into_abstract_head(uname, 0, hi.a_ty, hi.b_ty)
                wA_, wB2 = width(hi.a_ty), width(hi.b_ty)
                k_lines = _port_lines(uname, wA_ + wB2, width(hi.k_ty))
                hi.export([int(w) for w in k_lines], f"{label}: ")
                cells, start, _ = ports[uname]
                for i in range(width(hi.k_ty)):
                    cells[start + wA_ + wB2 + i] = None
            else:
                raise ProvenanceError(
                    f"{label}: the interface's provider is neither a lambda "
                    f"nor a context variable")
            in_factors = _question_factor()
        else:
            lam_a = _find_lam(arg_term, term_env)
            if lam_a is not None:
                env_a = {**env_, lam_a.name: list(q_main)}
                _prev = _bind_ids(**{lam_a.name: 1})
                try:
                    go(lam_a.body, offset_, env_a)
                finally:
                    _unbind_ids(_prev)
                in_factors = []
            elif isinstance(arg_term, Var) and arg_term.name in env_ \
                    and not _is_handle(env_[arg_term.name]):
                # an abstract function value: the hole pairs with its ports
                b_main = _into_abstract_head(arg_term.name, 0, fc.dom.dom,
                                             fc.dom.cod)
                in_factors = _question_factor()
            elif isinstance(arg_term, Var) and arg_term.name in env_ \
                    and tuple(env_[arg_term.name]) in fragments:
                # another retained value: its own input lines take the
                # question, its result answers the hole
                fc_a = fragments[tuple(env_[arg_term.name])]
                for s_, m_ in zip(fc_a.in_lines, q_main):
                    _connect_in_line(fc_a, s_, m_, f"{label}: ")
                _run_fragment_ifaces(fc_a, offset_, env_, label)
                fc_a.frag.flush(circ)
                if fc_a.frag.pending():
                    raise UnsupportedFrame(
                        f"{label}: the connected value keeps commands on "
                        f"unconnected lines")
                b_main = [fc_a.frag.live[s_] for s_ in fc_a.out_lines]
                pending_fragments.remove(fc_a)
                fragments.pop(fc_a.carrier, None)
                in_factors = _question_factor()
            else:
                raise ProvenanceError(
                    f"{label}: the retained value's hole is connected to "
                    f"{type(arg_term).__name__}, which names no function value")
        if b_main is None:
            b_main = [p.new_to_old[offset_ + i] for i in range(wB_)]
        for s_, m_ in zip(fc.hole_answer, b_main):
            _connect_in_line(fc, s_, m_, f"{label}: ")
        fc.frag.flush(circ)
        if fc.frag.pending():
            raise UnsupportedFrame(
                f"{label}: {len(fc.frag.pending())} command(s) of the retained "
                f"value act on lines connected to nothing")
        out = [fc.frag.live[s_] for s_ in fc.out_lines]
        _route_wires_to(out, offset_, label)
        in_factors += _context_factor(fc, label)
        _publish_retained_cut(occ, None, in_factors, out, fc.cod, label)
        pending_fragments.remove(fc)
        fragments.pop(fc.carrier, None)
        if explain:
            log.append(f"{label}: question {q_main} -> argument; answer "
                       f"{b_main}; result on {out}")

    def _emit_provider_body(lam_u, hi, env_u, offset_, where, call=None):
        """Run provider i's body with its binder bound: B_i lands at
        [offset_, offset_+wB) (or, a lambda-valued B_i, is RETAINED for the
        application that consumes `call`) and K_i is exported -- placed data
        lines, or a retained handle for a lambda-valued extra, found through
        the result pair under any let-shells."""
        return _emit_provider_result(lam_u.body, hi, env_u, offset_, where,
                                     call)

    def _emit_value_tree(term, ty, env_u, offset_, where, label):
        """A value of type `ty` as a result tree: a pair is its two
        components side by side (data placed at successive offsets), a
        lambda value is retained as a handle, anything else is compiled
        and placed. Returns (tree, placed lines in order)."""
        term_r = _resolve_term(term, term_env)
        if isinstance(ty, Ten) and isinstance(term_r, Pair):
            left, ll = _emit_value_tree(term_r.fst, ty.left, env_u, offset_,
                                        where, label + ".l")
            right, rl = _emit_value_tree(term_r.snd, ty.right, env_u,
                                         offset_ + len(ll), where, label + ".r")
            return ("ten", left, right, ty), ll + rl
        lam = _find_lam(term, term_env) if isinstance(ty, Arrow) else None
        if lam is not None:
            fc = _retain_value(lam, env_u, where=where, label=label)
            return ("retained", fc, ty), []
        go(term, offset_, env_u)
        lines = [p.new_to_old[offset_ + i] for i in range(width(ty))]
        return ("placed", ty, lines), lines

    def _emit_provider_result(body, hi, env_u, offset_, where, call):
        """Returns the issued answer TREE (see _emit_value_tree) when the
        provider's higher-order result is consumed by `call`, else None."""
        wB_ = width(hi.b_ty)
        if isinstance(body, LetPair) and not isinstance(
                body.pair, (Capture, HandleFamily)):
            go(body.pair, offset_, env_u)
            wx, wy = width(body.ty_x), width(body.ty_y)
            x_phys = [p.new_to_old[offset_ + i] for i in range(wx)]
            y_phys = [p.new_to_old[offset_ + wx + i] for i in range(wy)]
            env_b = {**env_u, body.x: x_phys, body.y: y_phys}
            pair_term = _resolve_term(body.pair, term_env)
            had = {nm: (nm in term_env, term_env.get(nm))
                   for nm in (body.x, body.y)}
            if isinstance(pair_term, Pair):
                term_env[body.x], term_env[body.y] = pair_term.fst, pair_term.snd
            _prev_ids = _bind_ids(**{body.x: 1, body.y: 1})
            try:
                return _emit_provider_result(body.body, hi, env_b, offset_,
                                             where, call)
            finally:
                _unbind_ids(_prev_ids)
                for nm, (was, prev) in had.items():
                    if was:
                        term_env[nm] = prev
                    else:
                        term_env.pop(nm, None)
            return
        if isinstance(body, Pair):
            b_phys_w = wB_
            fc_b = None
            if _contains_lolli(hi.b_ty) and call is not None:
                # the answer is (or contains) a lambda value: issue it as a
                # result tree -- data components placed, lambda components
                # retained -- so the client's elimination projects each by
                # its own face and a retained component stays β-applicable
                fc_b, b_lines = _emit_value_tree(
                    body.fst, hi.b_ty, env_u, offset_,
                    f"{where} result", f"result B_{hi.index}")
                b_phys_w = len(b_lines)
            else:
                go(body.fst, offset_, env_u)
            snd_lam = _find_lam(body.snd, term_env)
            if snd_lam is not None:
                fc_k = _retain_value(snd_lam, env_u, where=f"{where} extra",
                                     label=f"extra K_{hi.index}")
                hi.export_retained(fc_k, where)
            else:
                go(body.snd, offset_ + b_phys_w, env_u)
                hi.export([p.new_to_old[offset_ + b_phys_w + j]
                           for j in range(width(hi.k_ty))], where)
            return fc_b
        if _contains_lolli(hi.k_ty) and not (
                isinstance(body, Apply) and _spine_base(body) is not None
                and _spine_base(body).name in env_u
                and not _is_handle(env_u[_spine_base(body).name])
                and _find_lam(_spine_base(body), term_env) is None):
            raise UnsupportedFrame(
                f"{where}: a higher-order extra K_{hi.index} = {hi.k_ty} must "
                f"be a component of the provider's result pair (under "
                f"let-shells) or of an abstract function's result so it can "
                f"be retained or exported as that function's port; this "
                f"provider's result is a {type(body).__name__}")
        # the result is computed: B_i and K_i are its two tensor paths, on
        # the lines the computation leaves them (for an abstract function's
        # result, its own result ports)
        go(body, offset_, env_u)
        hi.export([p.new_to_old[offset_ + wB_ + j]
                   for j in range(width(hi.k_ty))], where)

    def _open_neutral_ports(term, offset_, env_):
        """Open a neutral value at its residual typed interface."""
        base = _spine_base(term)
        if base is None or base.name not in env_ or _is_handle(env_[base.name]):
            return None
        _port_bind(base.name, env_[base.name])
        if isinstance(term, Apply):
            # Prepare the actual prefix in the same port table. Merely
            # computing the residual type path would skip its commands.
            go(term, offset_, env_)
        return _spine_head(term)

    def _connect_interface_to_ports(hi, name, lo, f_ty, offset_, env_):
        """Interface i handed to the TRACKED head `name` at its slice `lo`
        (type f_ty = A -o B): a concrete provider runs on the head's question
        port lines and its result is delivered to the head's answer port; an
        abstract provider's bundle is delivered by typed pairing. K_i is
        exported either way."""
        wA_, wB_, wK_ = width(hi.a_ty), width(hi.b_ty), width(hi.k_ty)
        lam_u = _find_lam(hi.provider, term_env)
        if lam_u is not None:
            question = _port_lines(name, lo, wA_)
            if any(w is None for w in question):
                raise ProvenanceError(
                    "HandleFamily: the head's question port is already consumed")
            env_u = {**env_, lam_u.name: list(question)}
            _prev = _bind_ids(**{lam_u.name: 1})
            try:
                _emit_provider_body(lam_u, hi, env_u, offset_,
                                    "HandleFamily (interface to ports)")
            finally:
                _unbind_ids(_prev)
            cells, start, _ = ports[name]
            for i in range(wA_):
                cells[start + lo + i] = None
            b_main = [p.new_to_old[offset_ + i] for i in range(wB_)]
            _deliver(hi.b_ty, _side_of(name, lo + wA_), _Side(lines=b_main),
                     identify=False)
            return
        if isinstance(hi.provider, Var) and hi.provider.name in env_:
            _port_bind(hi.provider.name, env_[hi.provider.name])
            _keep_ports.add(hi.provider.name)
            try:
                go(hi.provider, offset_, env_)
            finally:
                _keep_ports.discard(hi.provider.name)
            hi.export([p.new_to_old[offset_ + wA_ + wB_ + j]
                       for j in range(wK_)], "HandleFamily (interface to ports): ")
            _deliver(f_ty, _side_of(name, lo), _side_of(hi.provider.name),
                     identify=True)
            return
        raise UnsupportedFrame(
            "HandleFamily: a provider must be a lambda or a context variable")

    def _materialize_iface(hi, offset_, env_):
        """An interface EXPORTED as a value (not applied, not handed to a
        head): the provider's own [A_i | B_i] carrier on free lines, K_i
        exported."""
        wA_, wB_, wK_ = width(hi.a_ty), width(hi.b_ty), width(hi.k_ty)
        lam_u = _find_lam(hi.provider, term_env)
        if lam_u is not None:
            a_slot = _fresh_main_wires(wA_, offset_, env_, where="HandleFamily")
            env_u = {**env_, lam_u.name: list(a_slot)}
            _prev = _bind_ids(**{lam_u.name: 1})
            try:
                _emit_provider_body(lam_u, hi, env_u, offset_,
                                    "HandleFamily (interface value)")
            finally:
                _unbind_ids(_prev)
            b_main = [p.new_to_old[offset_ + i] for i in range(wB_)]
            a_junk = _fresh_main_wires(wA_, offset_, env_,
                                       extra=set(b_main) | set(a_slot),
                                       where="HandleFamily")
            bundle = list(a_junk) + b_main
        else:
            go(hi.provider, offset_, env_)
            bundle = [p.new_to_old[offset_ + i] for i in range(wA_ + wB_)]
            hi.export([p.new_to_old[offset_ + wA_ + wB_ + j]
                       for j in range(wK_)], "HandleFamily (interface value): ")
        _route_wires_to(bundle, offset_, "HandleFamily interface")
        return bundle

    def _materialize_handled_tree(v, offset_, env_):
        if isinstance(v, _HandledIface):
            return _materialize_iface(v, offset_, env_)
        left = _materialize_handled_tree(v.fst, offset_, env_)
        right = _materialize_handled_tree(v.snd, offset_ + len(left), env_)
        bundle = list(left) + list(right)
        _route_wires_to(bundle, offset_, "HandleFamily interfaces")
        return bundle

    def _handled_call_retains_result(call):
        """Does the handled call `call` (f_i a, its head an interface) issue a
        RETAINED result -- the provider's result pair, under let-shells,
        holding a lambda in its answer position? A computed or abstract
        provider result is a placed port slice instead."""
        base = _spine_base(call)
        hi = term_env.get(base.name) if base is not None else None
        if not isinstance(hi, _HandledIface) or not _contains_lolli(hi.b_ty):
            return False
        lam_u = _find_lam(hi.provider, term_env)
        if lam_u is None:
            return False
        body = lam_u.body
        while isinstance(body, LetPair) and not isinstance(
                body.pair, (Capture, HandleFamily)):
            body = body.body
        return isinstance(body, Pair) and \
            _find_lam(body.fst, term_env) is not None

    def _apply_handled(t, hi, offset_, env_):
        """A call f_i a inside the client: provider i runs on a; the client
        continues with b_i (or, for a lambda-valued B_i, the retained result
        awaits the enclosing application); k_i is exported."""
        occ = _cur_occ[0]
        wA_, wB_, wK_ = width(hi.a_ty), width(hi.b_ty), width(hi.k_ty)
        lam_u = _find_lam(hi.provider, term_env)
        if lam_u is not None:
            _a_arg = go(t.arg, offset_, env_)
            x_phys = [p.new_to_old[offset_ + i] for i in range(wA_)]
            env_u = {**env_, lam_u.name: x_phys}
            _prev = _bind_ids(**{lam_u.name: 1})
            try:
                fc_b = _emit_provider_body(lam_u, hi, env_u, offset_,
                                           "HandleFamily (call)", call=t)
            finally:
                _unbind_ids(_prev)
            if fc_b is not None:
                # a (partly) lambda-valued B_i: the call issues the typed
                # result tree -- retained components as handles for the
                # enclosing application or elimination to consume
                def _placed_of(node):
                    if node[0] == "placed":
                        return list(node[2])
                    if node[0] == "ten":
                        return _placed_of(node[1]) + _placed_of(node[2])
                    return []
                _publish_retained_cut(occ, _a_arg, [], _placed_of(fc_b),
                                      hi.b_ty, "handled", result=fc_b)
                if explain:
                    log.append(f"Apply (handled interface {hi.index}): "
                               f"result tree issued")
                return
            b_main = [p.new_to_old[offset_ + i] for i in range(wB_)]
            _publish_retained_cut(occ, _a_arg, [], b_main, hi.b_ty, "handled")
        else:
            _a_in = go(Apply(hi.provider, t.arg), offset_, env_)
            hi.export([p.new_to_old[offset_ + wB_ + j] for j in range(wK_)],
                      "HandleFamily (call): ")
            b_main = [p.new_to_old[offset_ + i] for i in range(wB_)]
            # the real cut is the inner neutral AppCut's; the client keeps
            # B_i, and K_i has left as the family's extra
            _publish_retained_cut(occ, _a_in, [], b_main, hi.b_ty, "handled")
        if explain:
            log.append(f"Apply (handled interface {hi.index}): b on {b_main}")

    # ---------------- coherent cases on the same cuts ----------------
    def _seq_chain(term):
        """The stages of a Seq tree in left-to-right order, whichever way it
        is associated: the Python fixtures write the left comb
        ((ci; DistR); PlusMap); UndistL, Source.case emits the eta-applied
        pipeline value ci; (DistR; (PlusMap; UndistL)), which stays
        right-associated after the application reduces. Recognition only --
        the term is not rewritten and gate emission is unchanged."""
        if isinstance(term, Seq):
            return _seq_chain(term.f) + _seq_chain(term.g)
        return [term]

    def _pair_leaves(term):
        if isinstance(term, Pair):
            return _pair_leaves(term.fst) + _pair_leaves(term.snd)
        return [term]

    def _pair_of(terms):
        acc = terms[0]
        for x in terms[1:]:
            acc = Pair(acc, x)
        return acc

    def _ten_of(tys):
        acc = tys[0]
        for x in tys[1:]:
            acc = Ten(acc, x)
        return acc

    def _replace_subterm(term, target, replacement):
        if term == target:
            return replacement
        if isinstance(term, (Var, FunVar)) or not _is_term_node(term):
            return term
        updates = {}
        for fn, v in _term_fields(term):
            if _is_term_node(v):
                nv = _replace_subterm(v, target, replacement)
                if nv is not v:
                    updates[fn] = nv
            elif isinstance(v, tuple) and any(_is_term_node(i) for i in v):
                nv = tuple(_replace_subterm(i, target, replacement)
                           if _is_term_node(i) else i for i in v)
                if any(a is not b for a, b in zip(nv, v)):
                    updates[fn] = nv
        return _rebuild(term, updates) if updates else term

    def _interface_calls(term, names):
        out = []
        if isinstance(term, Apply) and isinstance(term.f, Var) \
                and term.f.name in names:
            out.append(term)
        for sub in _subterms(term):
            out.extend(_interface_calls(sub, names))
        return out

    def _coherent_case_with_interface(t):
        """Is `t` the Source.case lowering  Seq(Pair(ctx..., tag); DistR;
        PlusMap(L, R); ...)  whose shared context carries a handled interface?
        Returns (chain, ctx leaves, interface leaf positions) or None."""
        if not isinstance(t, Seq):
            return None
        chain = _seq_chain(t)
        if len(chain) < 3 or not isinstance(chain[1], DistR) \
                or not isinstance(chain[2], PlusMap):
            return None
        T = chain[0]
        if not isinstance(T, Pair):
            return None
        leaves = _pair_leaves(T.fst)
        pos = [i for i, lf in enumerate(leaves)
               if isinstance(lf, Var) and isinstance(term_env.get(lf.name),
                                                     _HandledIface)]
        if not pos:
            return None
        return chain, leaves, pos

    def _destructure(src, syms, body):
        """Bind the components `syms` (a left-nested tensor, in order) of the
        bound variable `src` inside `body`: typed projections of one port."""
        if len(syms) == 1:
            return _substitute(body, syms[0].name, src)
        left, right = syms[:-1], syms[-1]
        left_ty = _ten_of([sy.ty for sy in left])
        tmp = _fresh_name("ctxl", _all_names(body) | {sy.name for sy in syms}
                          | {src.name})
        return LetPair(tmp, right.name, left_ty, right.ty, src,
                       _destructure(Var(tmp, left_ty), left, body))

    def _open_coherent_arm(br, symtuple):
        """One alternative of the Source.case lowering, opened: its context
        projection replaced by the symbolic context tuple; returns (the arm,
        its arm marker, its body)."""
        if not (isinstance(br, LetPair) and isinstance(br.pair, Id)):
            raise UnsupportedFrame(
                "coherent case: an alternative does not project the "
                "shared context (not the Source.case lowering shape)")
        inner = _normalize(_substitute(br.body, br.x, symtuple))
        if not isinstance(inner, Pair):
            raise UnsupportedFrame(
                "coherent case: an alternative does not return (arm, body)")
        return br, inner.fst, inner.snd

    def _deferred_iface_names(term):
        """Deferred nodes of `term` that name an enclosing handled interface:
        a scope alias installed by an import (zero wires in the judgment)."""
        out = {}

        def walk(t_):
            if isinstance(t_, Deferred) and \
                    isinstance(term_env.get(t_.name), _HandledIface):
                out.setdefault(t_.name, t_.ty)
            for sub in _subterms(t_):
                walk(sub)
        walk(term)
        return out

    def _scope_ifaces(roots, env_, skip=()):
        """The enclosing handled interfaces the given terms name, followed
        transitively through the providers those interfaces run
        ({name: interface}, by the enclosing identity each name stands
        for), and the physical bindings those providers read
        ([(name, type)], each owner once). Interfaces in `skip` are the
        caller's own and are not imported."""
        aliases, phys, seen_phys = {}, [], set()
        todo = deque(roots)
        while todo:
            u = todo.popleft()
            names = list(_ordered_free_vars(u))
            names += [(nm, ty) for nm, ty in _deferred_iface_names(u).items()]
            for nm, ty in names:
                hi2 = term_env.get(nm)
                if isinstance(hi2, _HandledIface):
                    if nm in skip or nm in aliases:
                        continue
                    aliases[nm] = hi2
                    todo.append(hi2.provider)
                elif nm in env_ and not _is_handle(env_[nm]) \
                        and nm not in seen_phys:
                    seen_phys.add(nm)
                    phys.append((nm, ty))
        return aliases, phys

    def _reachable_ifaces(fc):
        """Every enclosing interface a retained value's discharge runs:
        its owed calls, and the interfaces their providers call."""
        out, seen = [], set()
        todo = deque(hi_ for hi_, _d, _c, _bp in fc.frag.iface_calls)
        while todo:
            hi_ = todo.popleft()
            if id(hi_) in seen:
                continue
            seen.add(id(hi_))
            out.append(hi_)
            for nm, _ty in _ordered_free_vars(hi_.provider):
                hi2 = term_env.get(nm)
                if isinstance(hi2, _HandledIface):
                    todo.append(hi2)
            for nm in _deferred_iface_names(hi_.provider):
                todo.append(term_env[nm])
        return out

    def _binding_factors(names_tys, env_, covered, cut, label):
        """Typed factors for physical bindings on the lines of theirs not
        already covered (a partly covered bundle is typed by its width)."""
        out = []
        for nm, ty in names_tys:
            if nm not in env_ or _is_handle(env_[nm]):
                continue
            lines = [int(w) for w in env_[nm]]
            keep = [w for w in lines if w not in covered]
            if not keep:
                continue
            f_ty = ty if len(keep) == len(lines) else _qubits_ty(len(keep))
            out.append((ChartFactor(
                factor_id=f"{label}:{cut}:{nm}",
                source=FactorSource((SourcePortRef(
                    ref=f"ctx:{nm}", origin_cut=cut,
                    path=(label, nm)),)),
                name=nm, owner=cut, n_qubits=len(keep),
                codes=tuple(canonical_frame(f_ty).codes),
                role="operand", logical=f_ty), tuple(keep)))
            covered |= set(keep)
        return out

    def _direct_use(term, name):
        """Does `name` occur in `term` outside every nested lambda body?"""
        if isinstance(term, Lam):
            return False
        if isinstance(term, (Var, FunVar)) and term.name == name:
            return True
        return any(_direct_use(sub, name) for sub in _subterms(term))

    def _freeze_record(fc, leaf, want, where):
        """Freeze a retained value: record its pending commands, ports, typed
        context and owed deliveries under `leaf`, remove it from this scope,
        and return its live context lines (the data the scope presents)."""
        # owed provider calls travel with the record under the enclosing
        # identity each proxy stands for; a call of an interface that is
        # not a scoped import here cannot leave this scope
        pid_of = {id(pr): pid for pid, pr in proxies.items()}
        owed = []
        for hi_, d_, c_, bp_ in fc.frag.iface_calls:
            if id(hi_) not in pid_of:
                raise UnsupportedFrame(
                    f"{where}: the retained value {fc.label} owes a call of "
                    f"interface {hi_.index}, which is not an imported "
                    f"interface of this scope, so the value cannot leave it "
                    f"deferred (named capability refusal)")
            owed.append((pid_of[id(hi_)], tuple(d_), tuple(c_),
                         None if bp_ is None else tuple(
                             (lt, None if q is None else tuple(q), tuple(r))
                             for lt, q, r in bp_)))
        wires = [fc.frag.live[l] for _n, _ty, ls in fc.frag.context
                 for l in ls if l in fc.frag.live]
        if len(wires) != want:
            raise ProvenanceError(
                f"{where}: the retained value {fc.label} holds {len(wires)} "
                f"live context lines for a {want}-wide context")
        if fc in pending_fragments:
            pending_fragments.remove(fc)
        fragments.pop(fc.carrier, None)
        frozen_out[leaf] = {
            "cmds": list(fc.frag.cmds), "lines": list(fc.frag.lines),
            "emitted": list(fc.frag.emitted), "phase": fc.frag.phase,
            "phase_done": fc.frag.phase_done, "n": fc.frag.n,
            "context": tuple((n_, ty_, tuple(ls))
                             for n_, ty_, ls in fc.frag.context
                             if all(l in fc.frag.live for l in ls)),
            "lineage": fc.frag.lineage, "binder_ports": fc.frag.binder_ports,
            "in": tuple(fc.in_lines), "out": tuple(fc.out_lines),
            "dom": fc.dom, "cod": fc.cod, "label": fc.label,
            "hq": tuple(fc.hole_question), "ha": tuple(fc.hole_answer),
            "targets": dict(fc.port_targets), "iface_calls": tuple(owed)}
        return wires

    def _extra_lam(hi):
        """The provider's extra as a lambda term, when it is one (under
        let-shells): the value a retained extra K_i is built from."""
        lam_u = _find_lam(hi.provider, term_env)
        if lam_u is None:
            return None
        body = lam_u.body
        while isinstance(body, LetPair) and not isinstance(
                body.pair, (Capture, HandleFamily)):
            body = body.body
        if not isinstance(body, Pair):
            return None
        return _find_lam(body.snd, term_env)

    def _rehost_frozen(leaf_id, frozen, lines, k_ty, label, hosts=None):
        """One retained value on the common boundary from the alternatives'
        frozen records: every alternative froze the SAME pending commands,
        ports and typed context (the extra is the provider's own value,
        prepared in each sector); its live context lines are the common
        lines the block returned for the leaf."""
        if not frozen or any(leaf_id not in fz for fz in frozen):
            raise ProvenanceError(
                f"coherent case: an alternative did not freeze the escaping "
                f"extra {leaf_id!r}")
        recs = [fz[leaf_id] for fz in frozen]
        sig = lambda r: (tuple(str(c.op) for c in r["cmds"]), tuple(r["lines"]),
                         tuple(r["emitted"]), r["phase"], r["phase_done"], r["n"],
                         tuple((n_, ty_, ls) for n_, ty_, ls in r["context"]),
                         r["in"], r["out"], r["dom"], r["cod"], r["hq"], r["ha"],
                         tuple(sorted(r["targets"].items())),
                         repr(r.get("iface_calls", ())))
        if any(sig(r) != sig(recs[0]) for r in recs[1:]):
            raise UnsupportedFrame(
                f"coherent case: the alternatives froze different values for "
                f"the escaping extra {leaf_id!r} (named capability refusal)")
        r = recs[0]
        frag = _RetainedFragment(r["cmds"], r["phase"], r["n"], r["label"])
        frag.lines = list(r["lines"])
        frag.emitted = list(r["emitted"])
        frag.phase_done = r["phase_done"]
        frag.context = tuple(r["context"])
        frag.lineage = r["lineage"]
        frag.binder_ports = r["binder_ports"]
        ctx_lines = [l for _n, _ty, ls in r["context"] for l in ls]
        if len(ctx_lines) != len(lines):
            raise ProvenanceError(
                f"coherent case: the escaping extra {leaf_id!r} froze "
                f"{len(ctx_lines)} context lines but the block returned "
                f"{len(lines)}")
        for l, w in zip(ctx_lines, lines):
            frag.live[l] = int(w)
        owed = r.get("iface_calls", ())
        if owed:
            # the obligations come back under the enclosing identities the
            # alternatives' proxies stood for; the lines are the record's own
            if hosts is None or any(pid not in hosts for pid, *_r in owed):
                raise ProvenanceError(
                    f"coherent case: the escaping extra {leaf_id!r} owes a "
                    f"call of a provider this scope did not import")
            frag.iface_calls = tuple(
                (hosts[pid], d_, c_,
                 None if bp_ is None else [(lt, None if q is None else list(q), list(r_))
                                           for lt, q, r_ in bp_])
                for pid, d_, c_, bp_ in owed)
        key = _new_handle(width(k_ty))
        fc = _FragCont(frag, r["in"], r["out"], r["dom"], r["cod"], key, label,
                       hole_question=r["hq"], hole_answer=r["ha"],
                       port_targets=dict(r["targets"]))
        fragments[key] = fc
        pending_fragments.append(fc)
        return fc

    def _emit_coherent_block_arms(t, offset_, env_, found):
        """The general coherent lowering: each alternative is prepared in
        its OWN dependency order and the alternatives are combined by the
        existing coherent block path, controlled by the original tag.

        The family commutes with the coherent case up to a structural
        reassociation: an alternative that uses handled interfaces becomes
        an alternative-local family over the SAME provider programs (their
        context is the case's shared context, used once per sector), whose
        result is C ⊗ Ktree. The case then returns tag ⊗ (C ⊗ Ktree), which
        is reassociated by typed projections to (tag ⊗ C) ⊗ Ktree: the public
        answer with the extras on the common typed output boundary, in
        provider order. Tag-controlled transport, per-sector phases and the
        one linear consumption per sector are the block planner's.

        An extra that is a retained value (the provider's own lambda, or a
        lambda inside its result) leaves EVERY alternative deferred: the
        alternative presents the value's live context, typed, on the common
        boundary and freezes its pending commands and ports (`Freeze`);
        after the block the enclosing scope re-hosts the one value from the
        alternatives' identical records. Its consumer -- an application
        after the case, a later case, a capture, a nested family, an export
        -- connects to it there, by the ordinary rules. An extra that is
        placed data (an abstract provider's) is data on the boundary."""
        chain, leaves, pos = found
        T, dist, pm = chain[0], chain[1], chain[2]
        occ = _cur_occ[0]
        avoid = _all_names(t)
        syms = [Var(_fresh_name(f"ctx{i}", avoid), type_of(lf)[1])
                for i, lf in enumerate(leaves)]
        avoid |= {sy.name for sy in syms}
        symtuple = _pair_of(syms)
        leaf_of = {sy.name: lf for sy, lf in zip(syms, leaves)}
        opened = [_open_coherent_arm(pm.left, symtuple),
                  _open_coherent_arm(pm.right, symtuple)]
        # the handled interfaces of the shared context, in provider order
        ifs = sorted(((syms[i], term_env[leaves[i].name]) for i in pos),
                     key=lambda x: x[1].index)
        a_tys = tuple(hi.a_ty for _sy, hi in ifs)
        b_tys = tuple(hi.b_ty for _sy, hi in ifs)
        k_tys = tuple(hi.k_ty for _sy, hi in ifs)
        providers = tuple(hi.provider for _sy, hi in ifs)
        f_syms = [sy for sy, _hi in ifs]
        ftree = left_tensor(Arrow(a, b) for a, b in zip(a_tys, b_tys))
        env_b = dict(env_)
        # Enclosing interfaces the providers name (transitively) are ONE
        # logical resource shared by the alternatives: each alternative gets
        # a proxy under the same identity (a zero-wire alias in its term, so
        # no alternative claims the interface's wires), and a provider's
        # returned lambda that still owes the call carries the obligation
        # through the join. A provider that is a variable standing for a
        # lambda is taken as that lambda so the alias reaches its body.
        own_ifs = {leaves[i].name for i in pos}
        alias_ifs, _all_phys = _scope_ifaces(providers, env_, skip=own_ifs)
        alias_pid = {nm: f"proxy:{id(hi2)}" for nm, hi2 in alias_ifs.items()}
        hosts_b = {alias_pid[nm]: hi2 for nm, hi2 in alias_ifs.items()}
        # An aliased interface called directly in a provider body (outside
        # the lambda it returns) is DISCHARGED inside the alternative: the
        # aliased provider's own resources then enter the alternative with
        # the call (its judgment names them, below) and its extra leaves on
        # the common boundary. A call owed only by the returned lambda stays
        # with the enclosing owner until that lambda is applied, so none of
        # its resources cross the block.
        direct_alias = {
            nm for nm in alias_ifs
            if any(_direct_use(_find_lam(u, term_env).body, nm)
                   for u in providers if _find_lam(u, term_env) is not None)}
        prov_phys = []
        for u in providers:
            for nm, ty in _ordered_free_vars(u):
                if nm in env_ and not _is_handle(env_[nm]) \
                        and not isinstance(term_env.get(nm), _HandledIface) \
                        and (nm, ty) not in prov_phys:
                    prov_phys.append((nm, ty))
        alias_ctx = {}
        for nm, hi2 in alias_ifs.items():
            if nm in direct_alias:
                _al2, phys2 = _scope_ifaces([hi2.provider], env_, skip=own_ifs)
                alias_ctx[nm] = tuple(phys2)
                for e_ in phys2:
                    if e_ not in prov_phys:
                        prov_phys.append(e_)
            else:
                alias_ctx[nm] = ()
        if alias_ifs:
            rewritten = []
            for u in providers:
                lam_u = _find_lam(u, term_env)
                u2 = lam_u if lam_u is not None else u
                for nm, hi2 in alias_ifs.items():
                    u2 = _substitute(u2, nm, Deferred(nm, Arrow(hi2.a_ty, hi2.b_ty),
                                                      alias_ctx[nm]))
                rewritten.append(u2)
            providers = tuple(rewritten)
        # an alias called directly in a provider body (outside its returned
        # lambda) discharges the enclosing call inside the alternative: its
        # extra leaves on the common boundary as an export leaf
        exports_b = []
        for nm, hi2 in alias_ifs.items():
            if nm not in direct_alias:
                continue
            snd_ = _extra_lam(hi2)
            if snd_ is None or not _contains_lolli(hi2.k_ty):
                exports_b.append(("extra", alias_pid[nm], hi2.k_ty, ""))
            else:
                fv_x = [(n_, ty_) for n_, ty_ in _ordered_free_vars(snd_)
                        if not (n_ in env_ and _is_handle(env_[n_]))
                        and not _is_handled_tree(term_env.get(n_))]
                cty_x = _ten_of([ty_ for _n, ty_ in fv_x]) if fv_x else Unit()
                leaf_x = _fresh_name(f"frozen{hi2.index}", avoid)
                avoid.add(leaf_x)
                exports_b.append(("extra", alias_pid[nm], cty_x, leaf_x))
        exp_tys_b = [e[2] for e in exports_b]
        exp_ty_b = _ten_of(exp_tys_b) if exp_tys_b else None
        # per interface: the extra's boundary presentation -- a frozen
        # deferred value (its context type, leaf id) or placed data
        frozen_leaf = []
        for _sy, hi in ifs:
            snd_lam = _extra_lam(hi)
            if snd_lam is None or not _contains_lolli(hi.k_ty):
                frozen_leaf.append(None)
                continue
            fv_e = [(n_, ty_) for n_, ty_ in _ordered_free_vars(snd_lam)
                    if not (n_ in env_b and _is_handle(env_b[n_]))
                    and not _is_handled_tree(term_env.get(n_))]
            ctx_ty = _ten_of([ty_ for _n, ty_ in fv_e]) if fv_e else Unit()
            leaf_id = _fresh_name(f"frozen{hi.index}", avoid)
            avoid.add(leaf_id)
            frozen_leaf.append((ctx_ty, leaf_id))
        leaf_tys = [fl[0] if fl is not None else k
                    for fl, k in zip(frozen_leaf, k_tys)]
        ktree_ty = left_tensor(leaf_tys)
        c_ty = type_of(opened[0][2])[1]
        if type_of(opened[1][2])[1] != c_ty:
            raise TypeCheckError(
                "coherent case: the alternatives have different result types")
        tag_ty = type_of(T.snd)[1]
        inner_res_ty = Ten(c_ty, ktree_ty)
        res_ty = (Ten(inner_res_ty, exp_ty_b) if exp_ty_b is not None
                  else inner_res_ty)
        # the shared context the alternatives still read directly, plus the
        # providers' own context (used once per sector, as the case rule
        # requires of every shared resource)
        comp = [sy for sy in syms if sy.name not in {f.name for f in f_syms}]
        pfv = []
        seen = {sy.name for sy in comp}
        for nm, ty in prov_phys:          # the providers' resources, transitively
            if nm not in seen:
                seen.add(nm)
                pfv.append(Var(nm, ty))
        ctx_syms = comp + pfv
        if not ctx_syms:
            # no data component beside the interfaces: a unit component
            # carries the case's shared context
            ctx_syms = [Var(_fresh_name("unit", avoid), Unit())]
            avoid.add(ctx_syms[0].name)
        ctx_terms = [leaf_of[sy.name] if sy.name in leaf_of
                     else (Id(Unit()) if isinstance(sy.ty, Unit) and sy.name not in env_
                           else sy) for sy in ctx_syms]
        ctx_ty = _ten_of([sy.ty for sy in ctx_syms])

        def present(kv, i, lo):
            """the alternative's presentation of its extras tree: leaf i
            frozen or kept, by typed projections of kv"""
            if i == 0 and lo == 0 and len(ifs) == 1:
                fl = frozen_leaf[0]
                return Freeze(kv.name, fl[0], fl[1]) if fl else kv
            raise AssertionError("unreached")

        def build(kv, k0, lo, hi_):
            # kv : left_tensor(k_tys[lo:hi_]) -- a left comb
            if hi_ - lo == 1:
                fl = frozen_leaf[lo]
                return Freeze(kv.name, fl[0], fl[1]) if fl else kv
            left_ty = left_tensor(k_tys[lo:hi_ - 1])
            l_, r_ = _fresh_name("kl", avoid), _fresh_name("kr", avoid)
            avoid.update({l_, r_})
            return LetPair(l_, r_, left_ty, k_tys[hi_ - 1], kv,
                           Pair(build(Var(l_, left_ty), k0, lo, hi_ - 1),
                                build(Var(r_, k_tys[hi_ - 1]), k0, hi_ - 1, hi_)))

        def arm_term(o):
            br, _marker, body = o
            fs = Var(_fresh_name("fs", avoid), ftree)
            client = Lam(fs.name, ftree, c_ty, _destructure(fs, f_syms, body))
            fam = HandleFamily(a_tys, b_tys, k_tys, c_ty, providers, client)
            if any(fl is not None for fl in frozen_leaf):
                k0 = left_tensor(k_tys)
                ans = Var(_fresh_name("ans", avoid), c_ty)
                kv = Var(_fresh_name("kv", avoid), k0)
                avoid.update({ans.name, kv.name})
                fam = LetPair(ans.name, kv.name, c_ty, k0, fam,
                              Pair(ans, build(kv, k0, 0, len(ifs))))
            if exports_b:
                fam = Pair(fam, _pair_of([Export(nm_, ty_, kind_, leaf_)
                                          for kind_, nm_, ty_, leaf_ in exports_b]))
            inner = _destructure(Var(br.x, ctx_ty), ctx_syms,
                                 Pair(Var(br.y, br.ty_y), fam))
            return LetPair(br.x, br.y, ctx_ty, br.ty_y,
                           Id(Ten(ctx_ty, br.ty_y)), inner)
        if len(chain) != 4 or not isinstance(chain[3], UndistL):
            raise UnsupportedFrame(
                "coherent case: the pipeline is not the four-stage "
                "Source.case lowering (context; DistR; PlusMap; UndistL)")
        # right-nested, the shape the coherent-sharing recognizer takes: the
        # alternatives are prepared and joined by the existing block planner
        case = Seq(Pair(_pair_of(ctx_terms), T.snd),
                   Seq(DistR(ctx_ty, dist.b, dist.c),
                       Seq(PlusMap(Ten(ctx_ty, pm.ty_left.right),
                                   Ten(ctx_ty, pm.ty_right.right),
                                   arm_term(opened[0]), arm_term(opened[1])),
                           UndistL(dist.b, dist.c, res_ty))))
        saved_in = _cs_fragments_in[0]
        if alias_ifs:
            _cs_fragments_in[0] = {
                "aliases": dict(alias_pid),
                "ifaces": {alias_pid[nm]: (hi2.provider, hi2.a_ty, hi2.b_ty,
                                           hi2.k_ty, hi2.index)
                           for nm, hi2 in alias_ifs.items()}}
        try:
            _a_case = go(case, offset_, env_b)
        finally:
            _cs_fragments_in[0] = saved_in
        # reassociate tag ⊗ (C ⊗ Ktree) to (tag ⊗ C) ⊗ Ktree by typed
        # projections (pure wiring)
        full_ty = Ten(tag_ty, res_ty)
        r_name = _fresh_name("coherent_result", avoid)
        env_h = dict(env_b)
        env_h[r_name] = [p.new_to_old[offset_ + i] for i in range(width(full_ty))]
        _bind_ids(**{r_name: 1})
        tv, ck, cv, ks, ev = (_fresh_name(n_, avoid)
                              for n_ in ("tag", "ck", "c", "ks", "exp"))
        public = LetPair(cv, ks, c_ty, ktree_ty, Var(ck, inner_res_ty),
                         Pair(Pair(Var(tv, tag_ty), Var(cv, c_ty)),
                              Var(ks, ktree_ty)))
        if exp_ty_b is not None:
            rest_ = _fresh_name("rest", avoid)
            reassoc = LetPair(tv, rest_, tag_ty, res_ty, Var(r_name, full_ty),
                              LetPair(ck, ev, inner_res_ty, exp_ty_b,
                                      Var(rest_, res_ty), public))
        else:
            reassoc = LetPair(tv, ck, tag_ty, res_ty, Var(r_name, full_ty), public)
        _a_out = go(reassoc, offset_, env_h)
        # the extras, on the common output boundary in provider order: a
        # frozen extra re-hosted as one retained value on its context lines,
        # placed data as data
        base = offset_ + width(tag_ty) + width(c_ty)
        frozen = _cs_frozen_out[0]
        for (_sy, hi), lty, fl in zip(ifs, leaf_tys, frozen_leaf):
            w_k = width(lty)
            lines_k = [p.new_to_old[base + j] for j in range(w_k)]
            if fl is not None:
                hi.export_retained(
                    _rehost_frozen(fl[1], frozen, lines_k, hi.k_ty,
                                   f"extra K_{hi.index}", hosts=hosts_b),
                    "coherent case (block): ")
            else:
                hi.export(lines_k, "coherent case (block): ")
            base += w_k
        for kind_, pid_, ty_, leaf_ in exports_b:
            # an enclosing provider's extra discharged inside the
            # alternatives leaves once, on the common lines
            w_e = width(ty_)
            lines_e = [p.new_to_old[base + j] for j in range(w_e)]
            base += w_e
            hi2 = hosts_b[pid_]
            if leaf_:
                hi2.export_retained(
                    _rehost_frozen(leaf_, frozen, lines_e, hi2.k_ty,
                                   f"extra K_{hi2.index}", hosts=hosts_b),
                    "coherent case (block): ")
            else:
                hi2.export(lines_e, "coherent case (block): ")
        _elimination_cut(occ, _chart_factors(_a_case, "ingress", "coherent"),
                         _free_names(case), t, _a_out, env_,
                         "seq:coherent-block")
        if explain:
            log.append(f"coherent case: {len(ifs)} interface(s) lowered per "
                       f"alternative and joined by the block path")

    def _coherent_case_with_handles(t, env_):
        """Is `t` the Source.case lowering whose shared context names a
        RETAINED value (a continuation, a higher-order extra)? Returns
        (chain, ctx leaves, handle leaf positions) or None."""
        if not isinstance(t, Seq):
            return None
        chain = _seq_chain(t)
        if len(chain) != 4 or not isinstance(chain[1], DistR) \
                or not isinstance(chain[2], PlusMap) \
                or not isinstance(chain[3], UndistL):
            return None
        T = chain[0]
        if not isinstance(T, Pair):
            return None
        leaves = _pair_leaves(T.fst)
        pos = [i for i, lf in enumerate(leaves)
               if isinstance(lf, Var) and lf.name in env_
               and _is_handle(env_[lf.name])
               and tuple(env_[lf.name]) in fragments]
        return (chain, leaves, pos) if pos else None

    def _emit_case_with_handles(t, offset_, env_, found):
        """A coherent case whose shared context carries retained values: a
        value has no wires, so it is not packed with the context; its live
        context lines are, as typed components. Each alternative receives
        its own instance of the value (the same record: ports, owed
        deliveries, owed provider calls) with the port tables it delivers
        into as views and branch-local proxies of the providers it calls,
        and applies it where its derivation does, under its own tag. What
        the alternative changed in the imported state -- the cells of a port
        view, a proxied provider's extra -- it exports beside its result, so
        the block joins it on the common boundary and this scope reads it
        back: the value is consumed once on every path, the enclosing head's
        port holds the common line, the enclosing family's extra leaves once."""
        chain, leaves, pos = found
        T, dist, pm, und = chain
        occ = _cur_occ[0]
        avoid = _all_names(t)
        syms = [Var(_fresh_name(f"ctx{i}", avoid), type_of(lf)[1])
                for i, lf in enumerate(leaves)]
        avoid |= {sy.name for sy in syms}
        symtuple = _pair_of(syms)
        leaf_of = {sy.name: lf for sy, lf in zip(syms, leaves)}
        opened = [_open_coherent_arm(pm.left, symtuple),
                  _open_coherent_arm(pm.right, symtuple)]
        env_b = dict(env_)
        records, hsyms, taken = {}, {}, []
        ports_spec, ifaces_spec, exports = {}, {}, []
        aliases_h = {}            # enclosing interface name -> proxy identity
        ports_open = {}           # port table -> open cells in its view
        new_syms = [sy for i, sy in enumerate(syms) if i not in pos]
        wire_leaf = {}
        for sy in new_syms:
            lf_ = leaf_of.get(sy.name)
            if isinstance(lf_, Var) and lf_.name in env_ and not _is_handle(env_[lf_.name]):
                for j, w in enumerate(env_[lf_.name]):
                    wire_leaf.setdefault(w, (sy.name, j))

        def leaf_for(wire, ty_hint=None):
            """the alternative's binding holding this wire (a fresh typed
            component of the context when none does yet)"""
            if wire in wire_leaf:
                return wire_leaf[wire]
            nm = _fresh_name("kctx", avoid)
            avoid.add(nm)
            env_b[nm] = [wire]
            _bind_ids(**{nm: 1})
            new_syms.append(Var(nm, ty_hint or _qubits_ty(1)))
            wire_leaf[wire] = (nm, 0)
            return wire_leaf[wire]

        for i in pos:
            sy, k_name = syms[i], leaves[i].name
            fc = fragments[tuple(env_[k_name])]
            hname = _fresh_name("kval", avoid)
            avoid.add(hname)
            ctx_names = {}
            rel = _relevant_lines(fc)
            for cname, cty, lines in fc.frag.context:
                live = [l for l in lines if l in fc.frag.live and l in rel]
                if not live:
                    continue
                if len(live) == len(lines) and not any(
                        fc.frag.live[l] in wire_leaf for l in lines):
                    nm = _fresh_name("kctx", avoid)
                    avoid.add(nm)
                    env_b[nm] = [fc.frag.live[l] for l in lines]
                    _bind_ids(**{nm: 1})
                    new_syms.append(Var(nm, cty))
                    for j, l in enumerate(lines):
                        wire_leaf[fc.frag.live[l]] = (nm, j)
                        ctx_names[l] = (nm, j)
                else:
                    for l in live:
                        ctx_names[l] = leaf_for(fc.frag.live[l])
            # owed deliveries: the target heads' port tables, as views of
            # their open cells, exported back after the block
            targets = {}
            for sl, (g, idx) in fc.port_targets.items():
                if g not in ports:
                    raise ProvenanceError(
                        f"coherent case: the retained value {fc.label} delivers "
                        f"into {g!r}, which is not a tracked head here")
                targets[sl] = (g, idx)
                if g not in ports_spec:
                    cells, start, w_ = ports[g]
                    # a cell whose line the value returns as its result is
                    # spent by the application inside the alternative: it is
                    # not part of the view that leaves the block
                    spent_by_value = {fc.frag.live[l] for l in fc.out_lines
                                      if l in fc.frag.live}
                    spec = []
                    for j in range(w_):
                        c = cells[start + j]
                        spec.append(None if c is None or c in spent_by_value
                                    else leaf_for(c))
                    ports_spec[g] = spec
                    n_open = sum(1 for c in spec if c is not None)
                    # each delivery into a cell that is open now displaces
                    # that cell's line, which leaves with the view as spent
                    n_disp = sum(1 for (g2, j2) in fc.port_targets.values()
                                 if g2 == g and cells[start + j2] is not None
                                 and cells[start + j2] not in spent_by_value)
                    ports_open[g] = n_open
                    exports.append(("port", g, _qubits_ty(n_open + n_disp), ""))
            # owed provider calls: branch-local proxies; the providers'
            # context joins the alternatives' context, the extra is exported
            calls = []
            prov_phys = []           # the providers' physical resources
            for hi_o, d, c, bp in fc.frag.iface_calls:
                pid = f"proxy:{id(hi_o)}"
                # the provider's lexical resources, transitively: physical
                # bindings become owned context components of every
                # alternative (each owner once); enclosing interfaces it
                # names become aliases of proxies keyed by identity
                al_, phys_ = _scope_ifaces([hi_o.provider], env_)
                for nm, ty in phys_:
                    if nm not in {s_.name for s_ in new_syms}:
                        new_syms.append(Var(nm, ty))
                        for j, w in enumerate(env_[nm]):
                            wire_leaf.setdefault(w, (nm, j))
                    if (nm, ty) not in prov_phys:
                        prov_phys.append((nm, ty))
                for nm, hi2 in al_.items():
                    pid2 = f"proxy:{id(hi2)}"
                    aliases_h[nm] = pid2
                    if pid2 not in ifaces_spec:
                        ifaces_spec[pid2] = (hi2.provider, hi2.a_ty, hi2.b_ty,
                                             hi2.k_ty, hi2.index, hi2)
                if pid not in ifaces_spec:
                    ifaces_spec[pid] = (hi_o.provider, hi_o.a_ty, hi_o.b_ty,
                                        hi_o.k_ty, hi_o.index, hi_o)
                    snd = _extra_lam(hi_o)
                    if snd is None or not _contains_lolli(hi_o.k_ty):
                        exports.append(("extra", pid, hi_o.k_ty, ""))
                    else:
                        fv_e = [(n_, ty_) for n_, ty_ in _ordered_free_vars(snd)
                                if not (n_ in env_ and _is_handle(env_[n_]))
                                and not _is_handled_tree(term_env.get(n_))]
                        cty = _ten_of([ty_ for _n, ty_ in fv_e]) if fv_e else Unit()
                        leaf_id = _fresh_name(f"frozen{hi_o.index}", avoid)
                        avoid.add(leaf_id)
                        exports.append(("extra", pid, cty, leaf_id))
                calls.append((pid, d, c, bp))
            # the value's judgment names every owned physical resource its
            # discharge acts on: its own live context and the resources of
            # the providers it calls -- the same set the import plan installs
            ctx_leaves = []
            seen_l = set()
            for (nm_, _j) in ctx_names.values():
                if nm_ not in seen_l:
                    seen_l.add(nm_)
                    ctx_leaves.append((nm_, next(s_.ty for s_ in new_syms if s_.name == nm_)))
            for nm_, ty_ in prov_phys:
                if nm_ not in seen_l:
                    seen_l.add(nm_)
                    ctx_leaves.append((nm_, ty_))
            hsyms[sy.name] = Deferred(hname, sy.ty, tuple(ctx_leaves))
            records[hname] = (fc, ctx_names, targets, calls)
            taken.append(fc)
        if not new_syms:
            new_syms.append(Var(_fresh_name("unit", avoid), Unit()))
        ctx_terms = [leaf_of[sy.name] if sy.name in leaf_of
                     else (Id(Unit()) if isinstance(sy.ty, Unit) and sy.name not in env_b
                           else sy) for sy in new_syms]
        ctx_ty = _ten_of([sy.ty for sy in new_syms])
        exp_tys = [e[2] for e in exports]
        exp_ty = _ten_of(exp_tys) if exp_tys else None
        res_ty = und.c                       # UndistL(b, c, res)
        res_full = Ten(res_ty, exp_ty) if exp_ty is not None else res_ty

        def arm_term(o):
            br, _marker, body = o
            for sname, hv in hsyms.items():
                body = _substitute(body, sname, hv)
            if exports:
                body = Pair(body, _pair_of([Export(nm, ty, kind, leaf)
                                            for kind, nm, ty, leaf in exports]))
            inner = _destructure(Var(br.x, ctx_ty), new_syms,
                                 Pair(Var(br.y, br.ty_y), body))
            return LetPair(br.x, br.y, ctx_ty, br.ty_y,
                           Id(Ten(ctx_ty, br.ty_y)), inner)
        case = Seq(Pair(_pair_of(ctx_terms), T.snd),
                   Seq(DistR(ctx_ty, dist.b, dist.c),
                       Seq(PlusMap(Ten(ctx_ty, pm.ty_left.right),
                                   Ten(ctx_ty, pm.ty_right.right),
                                   arm_term(opened[0]), arm_term(opened[1])),
                           UndistL(dist.b, dist.c, res_full))))
        _cs_fragments_in[0] = {
            "records": records, "ports": ports_spec,
            "ifaces": {pid: v[:5] for pid, v in ifaces_spec.items()},
            "aliases": dict(aliases_h)}
        hosts_h = {pid: v[5] for pid, v in ifaces_spec.items()}
        try:
            _a_case = go(case, offset_, env_b)
        finally:
            _cs_fragments_in[0] = None
        for fc in taken:
            if fc in pending_fragments:
                pending_fragments.remove(fc)
            fragments.pop(fc.carrier, None)
        tag_ty = type_of(T.snd)[1]
        if exports:
            # read the joined exports back, then present (tag, result)
            base = offset_ + width(tag_ty) + width(res_ty)
            frozen = _cs_frozen_out[0]
            for kind, nm, ty, leaf in exports:
                w_ = width(ty)
                lines = [p.new_to_old[base + j] for j in range(w_)]
                base += w_
                if kind == "port":
                    # the view's first lines are the open cells' common
                    # contents; the rest are displaced lines, spent here
                    cells, start, wp = ports[nm]
                    it = iter(lines[:ports_open[nm]])
                    spec_ = ports_spec[nm]
                    for j in range(wp):
                        if cells[start + j] is None:
                            continue
                        if spec_[j] is None:
                            # spent inside the alternatives (the value
                            # returned this cell's line as its result)
                            cells[start + j] = None
                        else:
                            cells[start + j] = next(it)
                else:
                    hi_o = ifaces_spec[nm][5]
                    if leaf:
                        hi_o.export_retained(
                            _rehost_frozen(leaf, frozen, lines, hi_o.k_ty,
                                           f"extra K_{hi_o.index}", hosts=hosts_h),
                            "coherent case (handles): ")
                    else:
                        hi_o.export(lines, "coherent case (handles): ")
            full_ty = Ten(tag_ty, res_full)
            r_name = _fresh_name("handles_result", avoid)
            env_h = dict(env_b)
            env_h[r_name] = [p.new_to_old[offset_ + i] for i in range(width(full_ty))]
            _bind_ids(**{r_name: 1})
            tv, rest, bv, ev = (_fresh_name(n_, avoid) for n_ in ("tag", "rest", "res", "exp"))
            reassoc = LetPair(tv, rest, tag_ty, res_full, Var(r_name, full_ty),
                              LetPair(bv, ev, res_ty, exp_ty, Var(rest, res_full),
                                      Pair(Var(tv, tag_ty), Var(bv, res_ty))))
            _a_out = go(reassoc, offset_, env_h)
        else:
            _a_out = _a_case
        _elimination_cut(occ, _chart_factors(_a_case, "ingress", "coherent"),
                         _free_names(case), t, _a_out, env_b,
                         "seq:coherent-handles")
        if explain:
            log.append(f"coherent case: {len(pos)} retained value(s) handed "
                       f"into the alternatives ({len(exports)} export(s))")

    def _emit_coherent_shared_call(t, offset_, env_, found):
        """Both alternatives of the case project the SAME interface from the
        shared context. The common call runs once, HERE -- where its argument
        is bound -- and the alternatives continue coherently from its answer
        under their own tags, with every other live context component carried
        through both; the extra leaves the case once. The join is by bound
        port identity: the two calls name the same context component. When
        they prepare the argument differently, the tag-controlled
        preparations run first (a coherent case producing the argument), then
        the common provider, then the post-call work under the same tags.
        Other joins are refused by name. The occurrence publishes the real
        elimination cut: the first stage's ingress beside the live context,
        and the post-call case's egress."""
        chain, leaves, pos = found
        T, dist, pm = chain[0], chain[1], chain[2]
        occ = _cur_occ[0]
        if len(pos) != 1:
            raise UnsupportedFrame(
                "coherent case: several handled interfaces in one shared "
                "context; joining more than one provider cut under a case is "
                "not supported (named capability refusal)")
        avoid = _all_names(t)
        syms = [Var(_fresh_name(f"ctx{i}", avoid), type_of(lf)[1])
                for i, lf in enumerate(leaves)]
        symtuple = _pair_of(syms)
        fsym = syms[pos[0]]
        leaf_of = {sy.name: lf for sy, lf in zip(syms, leaves)}

        opened = [_open_coherent_arm(pm.left, symtuple),
                  _open_coherent_arm(pm.right, symtuple)]
        calls = [_interface_calls(o[2], {fsym.name}) for o in opened]
        if any(len(c) != 1 for c in calls):
            raise UnsupportedFrame(
                "coherent case: each alternative must call the shared "
                "interface exactly once; a different join needs the coherent "
                "block authority (named capability refusal)")
        call_L, call_R = calls[0][0], calls[1][0]
        for o, c in zip(opened, calls):
            rest = _replace_subterm(o[2], c[0], Var("%hole", type_of(c[0])[1]))
            if fsym.name in _free_names(rest):
                raise UnsupportedFrame(
                    "coherent case: the shared interface is used beyond its "
                    "one call in an alternative")
        comp = [sy for sy in syms if sy is not fsym]

        def used_by(arg):
            fn = _free_names(arg)
            return [sy for sy in comp if sy.name in fn]
        used_L, used_R = used_by(call_L.arg), used_by(call_R.arg)
        if [sy.name for sy in used_L] != [sy.name for sy in used_R]:
            raise UnsupportedFrame(
                "coherent case: the alternatives build the shared argument "
                "from different context components; that join needs the "
                "coherent block authority (named capability refusal)")
        if not used_L:
            raise UnsupportedFrame(
                "coherent case: the shared argument reads no context "
                "component (named capability refusal)")
        carried = [sy for sy in comp if sy not in used_L]
        tag_ty = type_of(T.snd)[1]
        b_ty = type_of(call_L)[1]
        f_leaf = leaves[pos[0]]
        # the join is by bound port identity: both calls name one component
        same_port = (isinstance(call_L.arg, Var) and isinstance(call_R.arg, Var)
                     and call_L.arg.name == call_R.arg.name)
        r_name = _fresh_name("shared_call", avoid)
        env_h = dict(env_)
        if same_port:
            first = Apply(f_leaf, leaf_of[call_L.arg.name])
            _a_first = go(first, offset_, env_h)
            tag_var = T.snd
        else:
            x_name = _fresh_name("prepared", avoid)
            tag_name = _fresh_name("tag", avoid)
            used_ty = _ten_of([sy.ty for sy in used_L])
            arg_ty = type_of(call_L.arg)[1]

            def prep_branch(o, c):
                br = o[0]
                e = _destructure(Var(br.x, used_ty), used_L, c[0].arg)
                return LetPair(br.x, br.y, used_ty, br.ty_y,
                               Id(Ten(used_ty, br.ty_y)),
                               Pair(Var(br.y, br.ty_y), e))
            first = _seq_of_terms([
                Pair(_pair_of([leaf_of[sy.name] for sy in used_L]), T.snd),
                DistR(used_ty, dist.b, dist.c),
                PlusMap(Ten(used_ty, pm.ty_left.right),
                        Ten(used_ty, pm.ty_right.right),
                        prep_branch(opened[0], calls[0]),
                        prep_branch(opened[1], calls[1])),
                UndistL(dist.b, dist.c, arg_ty)])
            _a_first = go(first, offset_, env_h)
            w_tag, w_arg = width(tag_ty), width(arg_ty)
            env_h[tag_name] = [p.new_to_old[offset_ + i] for i in range(w_tag)]
            env_h[x_name] = [p.new_to_old[offset_ + w_tag + i]
                             for i in range(w_arg)]
            _bind_ids(**{tag_name: 1, x_name: 1})
            go(Apply(f_leaf, Var(x_name, arg_ty)), offset_, env_h)
            tag_var = Var(tag_name, tag_ty)
        env_h[r_name] = [p.new_to_old[offset_ + i] for i in range(width(b_ty))]
        _bind_ids(**{r_name: 1})
        # the post-call case: its context is the answer beside every carried
        # component, projected in each alternative by typed port
        r_sym = Var(_fresh_name("answer", avoid), b_ty)
        post_syms = [r_sym] + carried
        post_ty = _ten_of([sy.ty for sy in post_syms])
        post_ctx = _pair_of([Var(r_name, b_ty)]
                            + [leaf_of[sy.name] for sy in carried])

        def post_branch(o, c):
            br = o[0]
            body = _replace_subterm(o[2], c[0], r_sym)
            inner = _destructure(Var(br.x, post_ty), post_syms, body)
            return LetPair(br.x, br.y, post_ty, br.ty_y,
                           Id(Ten(post_ty, br.ty_y)),
                           Pair(Var(br.y, br.ty_y), inner))
        post = _seq_of_terms([
            Pair(post_ctx, tag_var),
            DistR(post_ty, dist.b, dist.c),
            PlusMap(Ten(post_ty, pm.ty_left.right),
                    Ten(post_ty, pm.ty_right.right),
                    post_branch(opened[0], calls[0]),
                    post_branch(opened[1], calls[1]))] + chain[3:])
        _a_post = go(post, offset_, env_h)
        _elimination_cut(occ, _chart_factors(_a_first, "ingress", "coherent"),
                         _free_names(first), t, _a_post, env_,
                         "seq:coherent-shared-call")
        if explain:
            log.append(f"coherent case: shared call {f_leaf.name} joined at the "
                       f"case ({'same port' if same_port else 'prepared'} "
                       f"argument), carried {[sy.name for sy in carried]}")

    def _seq_of_terms(chain):
        acc = chain[0]
        for g in chain[1:]:
            acc = Seq(acc, g)
        return acc

    def _emit_handle_family(t, offset_, env_):
        occ = _cur_occ[0]
        cut = _cut_ids[occ]
        n_ = len(t.providers)
        exports = [None] * n_
        ifaces = [_HandledIface(i, t.providers[i], t.a_tys[i], t.b_tys[i],
                                t.k_tys[i], exports) for i in range(n_)]
        f_tys = [Arrow(a, b) for a, b in zip(t.a_tys, t.b_tys)]
        lam_c = _find_lam(t.client, term_env)
        wC = width(t.c_ty)

        def _marker_in_shape(ty, rest):
            # the client's virtual interface tuple, in the association of
            # its own (checked) domain: each tensor node of the domain is a
            # Pair of markers, each leaf the next interface in order
            if isinstance(ty, Ten):
                left = _marker_in_shape(ty.left, rest)
                return Pair(left, _marker_in_shape(ty.right, rest))
            return rest.popleft()
        if lam_c is not None:
            marker = _marker_in_shape(lam_c.dom, deque(ifaces))
        else:
            marker = ifaces[0]
            for hi in ifaces[1:]:
                marker = Pair(marker, hi)
        if lam_c is not None:
            fs = lam_c.name
            env_c = {**env_, fs: list(_new_handle(sum(width(f) for f in f_tys)))}
            had, prev = fs in term_env, term_env.get(fs)
            term_env[fs] = marker
            _prev_ids = _bind_ids(**{fs: 1})
            try:
                go(lam_c.body, offset_, env_c)
            finally:
                _unbind_ids(_prev_ids)
                if had:
                    term_env[fs] = prev
                else:
                    term_env.pop(fs, None)
            c_ty_eff = t.c_ty
            c_main = [p.new_to_old[offset_ + i] for i in range(wC)]
        else:
            c_ty_eff = t.c_ty
            client_ports = _open_neutral_ports(t.client, offset_, env_)
            if client_ports is None:
                raise UnsupportedFrame(
                    "HandleFamily: the client must be a lambda or a neutral "
                    "application with typed ports")
            # Deliver into the abstract client's residual interface.
            cn, lo_i, _ = client_ports
            for i, hi in enumerate(ifaces):
                _connect_interface_to_ports(hi, cn, lo_i, f_tys[i], offset_, env_)
                lo_i += width(f_tys[i])
            c_lines = _port_lines(cn, lo_i, wC)
            if any(w is None for w in c_lines):
                raise ProvenanceError(
                    "HandleFamily: the abstract client's result port is "
                    "already consumed")
            cells, start, _ = ports[cn]
            for i in range(wC):
                cells[start + lo_i + i] = None
            _route_wires_to(c_lines, offset_, "HandleFamily (abstract client)")
            c_main = list(c_lines)
        for i in range(n_):
            if exports[i] is None:
                raise UnsupportedFrame(
                    f"HandleFamily: interface {i} was neither called nor used "
                    f"as a value by the client, so its extra K_{i} has no "
                    f"source")
        # ---- the family's typed result tree and its issued faces --------
        reg = len(p.new_to_old)
        factors, places, faces = [], [], {}

        def _issue(fid, name, ty, lines, role):
            codes = tuple(canonical_frame(ty).codes)
            f = ChartFactor(
                factor_id=fid,
                source=FactorSource((SourcePortRef(
                    ref=fid, origin_cut=cut, path=("family", name)),)),
                name=name, owner=cut, n_qubits=len(lines), codes=codes,
                role=role, logical=ty)
            factors.append(f)
            places.append(tuple(lines))
            faces[fid] = CutFace(
                factor_ids=(fid,), polarity="egress", cut_id=cut,
                origin_cut=cut, codes=codes, placement=tuple(lines),
                labels=tuple(range(len(codes))), n_labels=len(codes),
                alphabet=codes, interface_wires=tuple(lines),
                fibre_sizes=tuple([1] * len(codes)), role=role, logical=ty,
                whole_chart=False)
            return f

        c_f = _issue(f"family-result:{cut}", "C", c_ty_eff, c_main, "residual")
        children = []
        k_tys_out = list(t.k_tys)
        for i in range(n_):
            ex = exports[i]
            if isinstance(ex, _FragCont):
                children.append(RetainedResult(f"extra:{cut}:{i}", k_tys_out[i],
                                               ex.carrier))
            else:
                kf = _issue(f"family-extra:{cut}:{i}", f"K{i}", k_tys_out[i],
                            list(ex), "residual")
                children.append(PlacedResult(occ, "egress", kf.factor_id,
                                             k_tys_out[i]))
        ktree = children[0]
        for i in range(1, n_):
            ktree = TensorResult(ktree, children[i],
                                 Ten(ktree.type, children[i].type))
        tree = TensorResult(PlacedResult(occ, "egress", c_f.factor_id, c_ty_eff),
                            ktree, Ten(c_ty_eff, ktree.type))
        fv = _ordered_free_vars(t)
        ctx_lines, ctx_tys = [], []
        for name, ty in fv:
            if name in env_ and not _is_handle(env_[name]):
                ctx_lines.extend(env_[name])
                ctx_tys.append(ty)
        # Lines the family consumed and still owns -- the slots of an
        # abstract provider or head the client applied, the displaced
        # operands -- leave as one residual factor, so the boundary lists
        # every line it took and balances (the ordinary application cut
        # keeps its displaced operand the same way). Typed as the qubit
        # tensor of its width: an abstract bundle spans the full product.
        _held = set(w for pl in places for w in pl)
        for ex in exports:
            if isinstance(ex, _FragCont):
                _held |= set(ex.frag.live.values())
        spent = [w for w in ctx_lines if w not in _held]
        if spent:
            bundles = [(name, ty, list(env_[name])) for name, ty in fv
                       if name in env_ and not _is_handle(env_[name])]
            for f_, pl_ in _spent_factors(cut, bundles, spent, "family"):
                factors.append(f_)
                places.append(pl_)
        rep_e, pl_e = scatter_repart(tuple(places), reg)
        egr = par_then_repart(tuple(factors), rep_e, reg, "family^+",
                              placements=pl_e, kind="scatter")
        egr.validate_joint()
        if ctx_tys:
            gamma_ty = ctx_tys[0]
            for ty in ctx_tys[1:]:
                gamma_ty = Ten(gamma_ty, ty)
        else:
            gamma_ty = Unit()
        G_factor = ChartFactor(
            factor_id=f"family-context:{cut}",
            source=FactorSource((SourcePortRef(
                ref=f"family-context:{cut}", origin_cut=cut,
                path=("family", "context")),)),
            name="Gamma", owner=cut, n_qubits=len(ctx_lines),
            codes=tuple(canonical_frame(gamma_ty).codes),
            role="operand", logical=gamma_ty)
        rep_i, pl_i = scatter_repart((tuple(ctx_lines),), reg)
        ing = par_then_repart((G_factor,), rep_i, reg, "family^-",
                              placements=pl_i, kind="scatter")
        ing.validate_joint()
        _boundary_sink[occ] = SelectedBoundary(
            ingress=ing, egress=egr, origin="family:result",
            authority=DERIVED)
        _result_faces_sink[occ] = faces
        _letpair_face_sink[occ] = (None, faces[c_f.factor_id])
        _face_sink[occ] = (None, faces[c_f.factor_id])
        _res_pairs = [(f, pl) for f, pl in zip(factors, places)
                      if not f.factor_id.startswith("family-spent:")]
        phys_lines = [w for _f, pl in _res_pairs for w in pl]
        phys_ty = _res_pairs[0][0].logical
        for f, _pl in _res_pairs[1:]:
            phys_ty = Ten(phys_ty, f.logical)
        _frame_in_override[occ] = canonical_frame(gamma_ty, label="family^-")
        _placement_sink[occ] = tuple(ctx_lines)
        _frame_override[occ] = canonical_frame(phys_ty, label="family^+")
        _egress_sink[occ] = tuple(phys_lines)
        _route_wires_to(phys_lines, offset_, "HandleFamily")
        _cr_fam = ContinuationResult(logical=Ten(c_ty_eff, ktree.type), tree=tree)
        _cont_result_sink[occ] = _cr_fam
        if id(t) not in _destructured:
            _export_at_node(occ, _cr_fam, offset_, env_, "HandleFamily (export)")
        if explain:
            log.append(f"HandleFamily(n={n_}): result C on {c_main}, extras "
                       f"{[(e if not isinstance(e, _FragCont) else e.label) for e in exports]}")

    def emit_H(i: int, offset: int = 0) -> None:
        global_idx = i + offset
        phys = p.apply_new_to_old(global_idx)
        exchanges.native(circ, OpType.H, (phys,))
        if explain:
            log.append(f"H local {i} + offset {offset} = global {global_idx} -> physical {phys}")

    def emit_S(i: int, offset: int = 0) -> None:
        global_idx = i + offset
        phys = p.apply_new_to_old(global_idx)
        exchanges.native(circ, OpType.S, (phys,))
        if explain:
            log.append(f"S local {i} + offset {offset} = global {global_idx} -> physical {phys}")

    def emit_CX(i: int, j: int, offset: int = 0) -> None:
        global_i = i + offset
        global_j = j + offset
        phys_i = p.apply_new_to_old(global_i)
        phys_j = p.apply_new_to_old(global_j)
        exchanges.native(circ, OpType.CX, (phys_i, phys_j))
        if explain:
            log.append(f"CX local ({i},{j}) + offset {offset} = global ({global_i},{global_j}) -> physical ({phys_i},{phys_j})")

    # Phase 4C: Additional fixed gate emitters
    def emit_X(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.X, (phys,))

    def emit_Y(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Y, (phys,))

    def emit_Z(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Z, (phys,))

    def emit_T(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.T, (phys,))

    def emit_Tdg(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Tdg, (phys,))

    def emit_Sdg(i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Sdg, (phys,))

    def emit_CZ(i: int, j: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.native(circ, OpType.CZ, (phys_i, phys_j))

    def emit_CCX(i: int, j: int, k: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        phys_k = p.apply_new_to_old(k + offset)
        exchanges.native(circ, OpType.CCX, (phys_i, phys_j, phys_k))

    def emit_CSWAP(c: int, i: int, j: int, offset: int = 0) -> None:
        """Emit CSWAP (Fredkin) gate: swap i,j when c is |1⟩."""
        phys_c = p.apply_new_to_old(c + offset)
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.emit(circ, phys_c, phys_i, phys_j)

    # Phase 4C: Parameterized gate emitters
    def emit_Rz(theta: float, i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Rz, (phys,), theta)

    def emit_Rx(theta: float, i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Rx, (phys,), theta)

    def emit_Ry(theta: float, i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        exchanges.native(circ, OpType.Ry, (phys,), theta)

    def emit_Phase(phi: float, i: int, offset: int = 0) -> None:
        phys = p.apply_new_to_old(i + offset)
        # pytket uses U1 for phase gate: U1(phi) = diag(1, e^{i*phi})
        exchanges.native(circ, OpType.U1, (phys,), phi)

    def emit_CRz(theta: float, i: int, j: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.native(circ, OpType.CRz, (phys_i, phys_j), theta)

    # Controlled single-qubit gate emitters (for quantum case expressions)
    def emit_CH(i: int, j: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.native(circ, OpType.CH, (phys_i, phys_j))

    def emit_CS(i: int, j: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.native(circ, OpType.CS, (phys_i, phys_j))

    def emit_CSdg(i: int, j: int, offset: int = 0) -> None:
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)
        exchanges.native(circ, OpType.CSdg, (phys_i, phys_j))

    def emit_ExpSwap(theta: float, i: int, j: int, offset: int = 0) -> None:
        """Emit exp(iθ · SWAP) on wires i and j.

        exp(iθ · SWAP) = cos(θ)I + i·sin(θ)·SWAP

        Decomposition uses XXPhase, YYPhase, ZZPhase:
        SWAP = (I + XX + YY + ZZ) / 2
        exp(iθ · SWAP) = e^{iθ/2} · exp(iθ·XX/2) · exp(iθ·YY/2) · exp(iθ·ZZ/2)

        In pytket: XXPhase(α) = exp(-iαπ·XX/2)
        So we use α = -θ/π to get exp(iθ·XX/2), etc.
        """
        import math
        phys_i = p.apply_new_to_old(i + offset)
        phys_j = p.apply_new_to_old(j + offset)

        # Parameter for pytket's XXPhase/YYPhase/ZZPhase
        # pytket uses α where XXPhase(α) = exp(-iαπ·XX/2)
        # We want exp(iθ·XX/2), so α = -θ/π
        alpha = -theta / math.pi

        # Global phase e^{iθ/2} - pytket doesn't have global phase directly
        # but we can add it via GPhase if needed, or just accept it as implicit
        # For now, emit the 3 rotation gates
        exchanges.native(circ, OpType.XXPhase, (phys_i, phys_j), alpha)
        exchanges.native(circ, OpType.YYPhase, (phys_i, phys_j), alpha)
        exchanges.native(circ, OpType.ZZPhase, (phys_i, phys_j), alpha)

        if explain:
            log.append(f"ExpSwap theta={theta} local ({i},{j}) + offset {offset} -> physical ({phys_i},{phys_j})")

    def embed_local_perm(local_perm: WirePerm, offset: int) -> WirePerm:
        """Embed a local permutation into the global n-wire space.

        For a local permutation acting on wires [0..local_width-1],
        create a global permutation where:
        - Wires [0..offset-1] are identity
        - Wires [offset..offset+local_width-1] get the local perm (shifted)
        - Wires [offset+local_width..n-1] are identity
        """
        local_width = local_perm.n
        global_perm = list(range(n))  # Start with identity
        for i in range(local_width):
            # Map global wire (offset + i) to global wire (offset + local_perm[i])
            global_perm[offset + i] = offset + local_perm.new_to_old[i]
        return WirePerm(n, global_perm)

    def _var_route_perm(curr_positions: list, offset: int) -> WirePerm:
        """Permutation that moves wires from curr_positions to [offset..offset+w).

        curr_positions[i] is the current logical position of the variable's i-th wire.
        After applying this perm, logical position offset+i holds wire curr_positions[i].
        Remaining positions are filled in order (preserving relative order of other wires).

        Used by Var to route a variable's wires to the expected offset.
        """
        w = len(curr_positions)
        perm_list = [None] * n
        used_src = set(curr_positions)
        used_dst = set(range(offset, offset + w))

        # Place variable wires
        for i in range(w):
            perm_list[offset + i] = curr_positions[i]

        # Fill remaining: free dst positions get free src positions in order
        free_src = [j for j in range(n) if j not in used_src]
        free_dst = [j for j in range(n) if j not in used_dst]
        for d, s in zip(free_dst, free_src):
            perm_list[d] = s

        return WirePerm(n, perm_list)

    def apply_tagged_perm(tagged: TaggedPerm, offset: int) -> None:
        """Apply a TaggedPerm: update global perm and emit X gates for tag flips.

        Also handles general tag_perm (summand index permutation) for nested
        sums where a simple X flip is insufficient.
        """
        nonlocal p
        # Embed the wire permutation
        step = embed_local_perm(tagged.perm, offset)
        p = compose(step, p)

        # For each tag flip position, emit an X gate
        # The flip positions are in local coordinates, need to add offset
        for local_pos in tagged.tag_flips:
            global_pos = local_pos + offset
            # Map through current permutation to get physical wire
            phys = p.apply_new_to_old(global_pos)
            circ.X(phys)
            if explain:
                log.append(f"Tag flip at local {local_pos} + offset {offset} = global {global_pos} -> physical {phys}")

        # Handle general tag_perm for nested sums (n > 2 summands).
        # tag_flips handles the binary case (n=2); for n>2, tag_perm encodes
        # a general permutation on summand indices that must be synthesized
        # as a unitary on the log-encoded tag register.
        if tagged.tag_perm is not None and not tagged.tag_flips:
            import math
            tp = tagged.tag_perm
            n_summands = len(tp)
            k = math.ceil(math.log2(n_summands)) if n_summands > 1 else 0
            # Only emit if non-identity
            if k > 0 and tp != tuple(range(n_summands)):
                _emit_tag_perm_unitary(circ, p, tp, k, offset, explain, log)

    def _link(owner, side):
        """Map a recorded occurrence onto the root it serves HERE.

        The enclosing derivation handed down which occurrences it captured.
        A binder among them is context this branch carries; a binder that is
        not was introduced inside the branch and is part of what the branch
        computes. Both readings come from the handed-down record, never from
        inspecting a finished factor -- and outside a branch there is no such
        record, so the link stays absent rather than being invented.

        An occurrence that IS already one of the issued roots is returned
        unchanged: it has arrived, and re-mapping it would move it.
        """
        if owner is None:
            return None
        if owner in _roots.values():
            return owner
        if ("fibre", owner) in _roots:
            return _roots[("fibre", owner)]
        if not _roots:
            return None
        return _roots.get(("payload", side))

    def _branch_scope():
        """A child of THIS compilation's scope for one branch preparation.

        Without it, `compile()` would mint a second ProvenanceScope root and
        the branch's identities would live in an unrelated universe.
        """
        return _prov.fork()

    def _typed_bindings(names, scope, env_):
        """Wrap external env entries ONCE, at this occurrence's boundary.

        `compile(..., env={"z": [wire]})` stays supported; it is validated and
        given provenance here rather than being rediscovered independently
        inside every branch. The name is a lookup key, not identity.
        """
        out = []
        for nm, ty_fv in names:
            if not env_ or nm not in env_:
                continue
            wires = tuple(env_[nm])
            key = (nm, wires, _binder_ids.get(nm), _binder_intro.get(nm))
            if nm not in _binder_ids or nm not in _binder_intro:
                raise ProvenanceError(
                    f"binding {nm!r} is in the wire environment but has no "
                    f"lexical owner/introduction authority")
            if key not in _binding_cache:
                _binding_cache[key] = TypedBinding(
                    name=nm, logical=ty_fv, wires=wires,
                    owner_id=_binder_ids[nm],
                    intro_cut=_binder_intro[nm])
            binding = _binding_cache[key]
            if (binding.logical != ty_fv
                    or binding.owner_id != _binder_ids[nm]
                    or binding.intro_cut != _binder_intro[nm]):
                raise ProvenanceError(
                    f"binding {nm!r} disagrees with its lexical type, owner, "
                    f"or introduction lineage")
            out.append(binding)
        return tuple(out)

    def _letpair_splice(pair_art, body_art, sched, offset, pw,
                        tensor_ty):
        """Splice_{A(x)B}( pair_art , TenPack_N(body_art) ).

        TenPack is GATE-FREE: it repackages the body's two binder resources
        as the single pair coordinate p, per polarity,

            p^e |-> p^e theta^e,   r_p^e = r_x^e followed by r_y^e,

        leaving the body's selected chart -- its cardinality, its sparse
        order, its factor identities and its complementary ranges --
        untouched. The Splice then matches the producer's A(x)B port against
        that schedule and consumes it, so the pair producer is not ignored:
        a Var that ROUTED its wires is honoured through its own recorded
        egress placement rather than through slot indices.

        The two polarities are built independently and each is checked
        against ITS OWN defining slot read, so using one polarity's schedule
        on the other side is refused rather than silently accepted.
        """
        reg = len(p.new_to_old)
        body_sb = body_art.selected_boundary
        if body_sb is None:
            raise TypeCheckError(
                f"LetPair: the body occurrence {body_art.occurrence} "
                f"({type(body_art.term).__name__}) records no selected "
                f"boundary, so there is nothing to TenPack")
        if pair_art.selected_boundary is None:
            raise TypeCheckError(
                "LetPair: the pair producer records no selected boundary")

        for side in ("ingress", "egress"):
            r_p = sched.check(side, reg)
            if len(r_p) != pw:
                raise TypeCheckError(
                    f"LetPair: the {side} binder schedule names {len(r_p)} "
                    f"wires for a {pw}-wide pair")
            placed = set(r_p) | set(sched.complement(side))
            if placed != set(range(reg)):
                raise TypeCheckError(
                    f"LetPair: the {side} schedule and its complement cover "
                    f"{sorted(placed)}, not the whole {reg}-wire register; a "
                    f"complementary range was dropped")

        # The matched A(x)B port: what the producer actually hands over, from
        # the producer's OWN recorded egress placement. theta is DERIVED from
        # the two orders rather than assumed to be the identity, so a
        # producer that delivers the port in a different order is packed
        # through a real re-addressing instead of being rejected or ignored.
        # The A(x)B port is the producer's MATCHED FACTOR, not its whole
        # selected boundary: a neutral application `f a` producing A(x)B has
        # boundary S_a (x) Y_{A(x)B}, and only Y is consumed. The factor is
        # located by recorded role and logical type, and its own recorded
        # placement is the port.
        # Each premise resolves through ITS OWN recorded link map, by the
        # same rule Par children use: transported record first, else the
        # premise's own minted occurrence read through the handed-down
        # record. Nothing is classified payload merely for being here. An
        # AMBIENT chart's factors already carry their own per-factor links
        # -- possibly to several roots, which is not one root to resolve --
        # and `_ambient_chart` returns it untouched, so no root is read.
        def _premise_root(art, chart, side):
            if chart.space == "ambient":
                return None
            _cr = _child_root(art, side)
            return _link(_cr if _cr is not None else art.cut_id, side)

        prod_in = _ambient_chart(pair_art.selected_boundary.ingress,
                                 pair_art.ingress_wires, reg,
                                 logical=pair_art.input_frame.logical,
                                 root=_premise_root(
                                     pair_art,
                                     pair_art.selected_boundary.ingress,
                                     "ingress"))
        prod_out = _ambient_chart(pair_art.selected_boundary.egress,
                                  pair_art.egress_wires, reg,
                                  logical=pair_art.output_frame.logical,
                                  root=_premise_root(
                                      pair_art,
                                      pair_art.selected_boundary.egress,
                                      "egress"))
        # TenE / PortCut: the port is what the producer's derivation
        # ISSUED as its result-port authority, not something LetPair
        # infers. The producer's recorded result type must be A(x)B, and
        # each polarity's ordered factors are resolved ONLY by the issued
        # face's factor_ids (faces_to_indices). A missing face is an
        # internal missing-authority error; no valid PAX fixture reaches
        # it.
        if pair_art.output_frame.logical != tensor_ty:
            raise TypeCheckError(
                f"LetPair: the producer's recorded result type is "
                f"{_pretty_ty(pair_art.output_frame.logical)}, not the "
                f"{_pretty_ty(tensor_ty)} this elimination consumes")
        # DERIVATION-DIRECTED resolution, by recorded identity only:
        #   1. the producer's DEDICATED LetPair-facing face (beta-splice
        #      ingress, Apply/spine terminal residual), by factor_ids;
        #   2. else a stored whole-result face (beta egress lift,
        #      Var/frame-default whole-chart);
        #   3. else the EXHAUSTIVE InterfaceEmbedding -- accepted only
        #      when it presents the producer's entire result (a nested
        #      LetPair inheriting its body; a routed premise) -- from
        #      which the face is built deterministically.
        # No type/dimension/width/containment/first-solution search; a
        # producer satisfying none fails closed before mutation.
        _res_dim = canonical_frame(tensor_ty).dim

        def _port_indices(chart, pol):
            # 1. the producer's DEDICATED LetPair-facing face (beta-splice
            #    ingress, Apply/spine terminal residual), by factor_ids.
            lpf = getattr(pair_art, f"letpair_{pol}_face", None)
            if lpf is not None:
                return faces_to_indices(chart, lpf, f"LetPair {pol}")
            # 2. a stored WHOLE-RESULT face (Var / frame-default
            #    whole-chart, beta egress lift) -- consumed only when it
            #    presents the entire tensor result.
            f = getattr(pair_art, f"{pol}_face", None)
            if f is not None:
                return faces_to_indices(chart, f, f"LetPair {pol}")
            # 3. the EXHAUSTIVE result: the producer records no proper
            #    result face, so its ENTIRE boundary must BE the result
            #    (a Pair / nested LetPair). Every route factor, in
            #    recorded order, INCLUDING empty-placement / dimension-one
            #    factors -- accepted only when the boundary dimension
            #    equals the result's canonical dimension (no surviving
            #    prefix). A producer with a prefix and no dedicated face
            #    has no authority and fails closed.
            if chart.route is not None and chart.dim == _res_dim:
                return tuple(range(len(chart.route.parts)))
            raise TypeCheckError(
                f"LetPair: the pair producer "
                f"({type(pair_art.term).__name__}) issues no result-port "
                f"authority on {pol}: no dedicated LetPair face, no stored "
                f"whole-result face, and its boundary "
                f"({None if chart.route is None else chart.dim} states) is "
                f"not an exhaustive presentation of the {_res_dim}-state "
                f"result")
        _ms = _port_indices(prod_out, "egress")
        _ms_in = _port_indices(prod_in, "ingress")
        matched = tuple(w for _mi in _ms
                        for w in prod_out.route.placements[_mi])
        r_p_in = sched.r_p("ingress")
        if set(matched) != set(r_p_in) or len(matched) != len(r_p_in):
            raise TypeCheckError(
                f"LetPair: the producer's matched {_pretty_ty(tensor_ty)} factor "
                f"sits on {matched} but the binder schedule is {r_p_in}; the "
                f"A(x)B port and the pair coordinate must be the same "
                f"resource")
        theta_in = locate(r_p_in, matched)
        theta_out = tuple(range(len(sched.r_p("egress"))))

        # The body's charts as they sit in the register. A body that
        # defaulted to its Frame records premise-local codes, so it is lifted
        # through the body artifact's OWN recorded placement for each
        # polarity -- not through the other polarity's, and not through a
        # width guess.
        body_in = _ambient_chart(
            body_sb.ingress, body_art.ingress_wires, reg,
            root=_premise_root(body_art, body_sb.ingress, "ingress"))
        body_out = _ambient_chart(
            body_sb.egress, body_art.egress_wires, reg,
            root=_premise_root(body_art, body_sb.egress, "egress"))

        # TenPack: re-address each polarity through its OWN theta. Gate-free.
        packed_in = tenpack(body_in, r_p_in, theta_in)
        packed_out = tenpack(body_out, sched.r_p("egress"), theta_out)

        # Splice: join the producer's selected output cut with the packed
        # body input cut on the matched port, so the external negative
        # boundary is the producer's selected ingress and every unmatched
        # producer factor survives.
        ing, egr = tensor_splice(prod_in, prod_out, packed_in, packed_out,
                                 tensor_ty, ms=_ms, ms_in=_ms_in)

        # A nested elimination preserves both the result seen by a split
        # and the ordered faces seen by the next composition.  They are
        # not interchangeable: a Seq can present a proper projection of
        # its boundary, in a different order from its chart factors.
        _cut = _cut_ids[_cur_occ[0]]

        def _inherit(pol, chart, binder, theta):
            ch = getattr(body_sb, pol)
            issued = getattr(body_art, f"{pol}_face", None)
            dedicated = getattr(body_art, f"letpair_{pol}_face", None)
            if ch is None or ch.route is None:
                return None, None
            move = {w: binder[j] for w, j in zip(binder, theta)}

            def transport(face):
                if face is None or face.whole_chart:
                    return None
                return _dc_replace(
                    face.recut(_cut, pol),
                    placement=tuple(move.get(w, w) for w in face.placement),
                    interface_wires=tuple(move.get(w, w) for w in face.interface_wires))

            seq = transport(issued)
            split = transport(dedicated) or seq
            if split is None:
                split = _face_over_factor_ids(
                    chart, tuple(f.factor_id for f in ch.route.parts),
                    _cut, pol, f"nested LetPair {pol}: ")
            return seq, split

        seq_in, split_in = _inherit("ingress", ing, r_p_in, theta_in)
        seq_out, split_out = _inherit("egress", egr, sched.r_p("egress"), theta_out)
        if seq_in is not None or seq_out is not None:
            _face_sink[_cur_occ[0]] = (seq_in, seq_out)
        if split_in is not None or split_out is not None:
            _letpair_face_sink[_cur_occ[0]] = (split_in, split_out)
        return SelectedBoundary(ingress=ing, egress=egr,
                                origin="letpair:splice", packing=sched,
                                authority=DERIVED)

    def _branch_projections(art, roots, root_in, root_out, captured, index):
        """This branch's ingress and egress row projections, INDEPENDENTLY.

        Each polarity gets its own role context -- the payload root issued
        for that side, and every captured binding as fibre -- and its own
        projection over the branch's own selected rows. The two are never one
        object: ctrl_ho's branch presents eight symbols on the way in and two
        on the way out, and a shared context would have to lie about one.
        """
        sb = art.selected_boundary
        if sb is None or isinstance(sb, str):
            return None
        out = {}
        for pol, root in (("ingress", root_in), ("egress", root_out)):
            ch = sb.ingress if pol == "ingress" else sb.egress
            port = SourcePortRef(ref=str(art.cut_id),
                                 origin_cut=art.cut_id,
                                 path=("branch", str(index), pol),
                                 root=root)
            roles = BranchRoleContext(
                polarity=pol, payload=(root,), fibre=tuple(captured),
                branch_index=index, cut_id=art.cut_id)
            if ch.route is None:
                # A ROUTE-LESS branch root -- a frame-default boundary -- is
                # ONE atomic presentation of the branch's payload, and this
                # preparation is what put that payload in its slot, so it is
                # what issues the projection: the chart's own ordered codes
                # as the alphabet, every coordinate a label coordinate, an
                # empty fibre, linked to the payload root this adapter
                # minted. A captured binding NEVER sits in a route-less
                # chart -- context enters a boundary only through a routed
                # factor -- so the atomic presentation is pure payload even
                # for a branch that captured context (a substituted branch
                # whose binding stays on its own wires, outside this chart).
                n = ch.n_qubits
                proj = RowProjection(
                    port=port, polarity=pol, alphabet=tuple(ch.codes),
                    labels=tuple(range(ch.dim)),
                    fibre_keys=(0,) * ch.dim,
                    presenters=(str(art.cut_id),),
                    support=tuple(range(n)), rows=tuple(ch.codes),
                    padding=(), label_wires=tuple(range(n)),
                    fibre_wires=(), row_width=n)
                proj.check_rows(ch, f"branch {index} {pol}: ")
                out[pol] = BranchMainProjection(
                    branch_index=index, polarity=pol, projection=proj,
                    roles=roles)
                continue
            if len(ch.route.parts) == 1 and ch.route.parts[0].role == "block":
                # A branch ROOTED AT A BLOCK: one merged factor whose states
                # combine the inner sum's main occurrence with the context it
                # carries. A merged factor is never classified after the
                # fact; its constructor owes a row projection, and the inner
                # occurrence ISSUED one -- its recorded cut face, relayed to
                # this root. Labels and alphabet are that face's own; the
                # factor's remaining coordinates are the carried fibre.
                f0 = ch.route.parts[0]
                r0 = f0.source.sole.reaches(f"branch {index} {pol}: ")
                if roles.role_of(r0, f"branch {index} {pol}: ") != "payload":
                    raise ProvenanceError(
                        f"branch {index} {pol}: the Block factor descends "
                        f"from {r0!r}, which is not this branch's payload "
                        f"root")
                face = (art.ingress_face if pol == "ingress"
                        else art.egress_face)
                if face is None:
                    return None      # no issued projection: fail closed later
                pl0 = tuple(ch.route.placements[0])
                iw = tuple(face.interface_wires)
                fib = remaining(pl0, iw)
                n = ch.n_qubits
                proj = RowProjection(
                    port=port, polarity=pol,
                    alphabet=tuple(face.alphabet),
                    labels=tuple(face.labels),
                    fibre_keys=tuple(gather_code(r, fib, n)
                                     for r in ch.codes),
                    presenters=(f0.factor_id,),
                    support=tuple(sorted(set(iw) | set(fib))),
                    rows=tuple(ch.codes), padding=(),
                    label_wires=iw, fibre_wires=fib, row_width=n)
                proj.check_rows(ch, f"branch {index} {pol}: ")
                out[pol] = BranchMainProjection(
                    branch_index=index, polarity=pol, projection=proj,
                    roles=roles)
                continue
            out[pol] = project_branch_root(
                ch, roles, branch_index=index, polarity=pol, port=port,
                where=f"branch {index} {pol}: ")
        return out

    def _plan_use_block_from(bins, bindings, layout, label="u"):
        """Complete each PREPARED alternative, then take their tagged Block.

        PURE and RECORD-DRIVEN. Every input was recorded during the single
        branch-preparation pass: the exact BranchArtifact objects by identity,
        each branch's own TypedBindings and owner ids, and its branch-local to
        register map. Nothing here re-selects the parent frames, re-scans a
        branch's syntax, or re-derives a layout.
        """
        if not bins:
            return None
        if not bindings:
            return None          # closed occurrence: Complete/Block is trivial
        check_binding_consistency(bindings, "use-block: ")
        for bi in bins:
            check_binding_consistency(bi.bindings,
                                      f"use-block branch {bi.index}: ")
        completed = []
        for bi in bins:
            used_ids = tuple(bi.uses)
            inactive = tuple(b for b in bindings
                             if b.owner_id not in used_ids)
            completed.append(complete_branch(
                index=bi.index, artifact=bi.artifact, uses=used_ids,
                inactive=inactive, used_bindings=tuple(bi.bindings),
                binding_transport=tuple(bi.transport),
                local_to_ambient=bi.local_to_ambient,
                tag_value=bi.index, ambient_width=layout.ambient_width,
                label=label, projections=bi.projections))
        return plan_use_block(completed, layout)

    def _cs_capture_authority(shape, env):
        """Capture Gamma1,Gamma2,delta,Omega before any q_i normalization."""
        occ = _cur_occ[0]
        cut = _cut_ids[occ]

        def grab(term, label):
            # a retained value handed into the alternatives is a deferred
            # computation on no wire: not a context binding of the judgment
            _fin_ = _cs_fragments_in[0] or {}
            pairs = tuple(e for e in _ordered_free_vars(term)
                          if e[0] not in _fin_)
            bindings = _typed_bindings(pairs, _prov.fork(), env)
            got = tuple((b.name, b.logical) for b in bindings)
            if got != pairs:
                missing = tuple(pair for pair in pairs if pair not in got)
                raise CSUnsupported(
                    f"Emit-CS {label}: original judgment has no handed-down "
                    f"TypedBinding for {missing}")
            return bindings

        gamma = (grab(shape.branch_terms[0], "Gamma1"),
                 grab(shape.branch_terms[1], "Gamma2"))
        delta = grab(shape.shared_term, "delta")
        omega = grab(shape.scrutinee, "Omega")
        occurrence = grab(shape.occurrence, "occurrence")

        owners = {}
        for label, bindings in (
                ("Gamma1", gamma[0]), ("Gamma2", gamma[1]),
                ("delta", delta), ("Omega", omega)):
            for binding in bindings:
                if binding.owner_id in owners:
                    raise CSUnsupported(
                        f"Emit-CS owner {binding.owner_id!r} is in both "
                        f"{owners[binding.owner_id]} and {label}")
                owners[binding.owner_id] = label
        occurrence_owners = tuple(b.owner_id for b in occurrence)
        if set(occurrence_owners) != set(owners):
            raise CSUnsupported(
                "Emit-CS partitions do not exhaust the original occurrence")
        labels = tuple(owners[owner] for owner in occurrence_owners)
        delta_dom, delta_cod = type_of(shape.original_delta)
        authority = CSContextAuthority(
            occurrence=shape.occurrence, occurrence_id=occ,
            occurrence_cut=cut, delta=shape.original_delta,
            orientation=shape.orientation, delta_domain=delta_dom,
            delta_codomain=delta_cod, gamma_bindings=gamma,
            delta_bindings=delta, omega_bindings=omega,
            occurrence_bindings=occurrence, partition_labels=labels,
            branch_terms=shape.branch_terms,
            shared_term=shape.shared_term, scrutinee=shape.scrutinee,
            deferred_names=tuple(_cs_fragments_in[0] or ()),
            alpha=shape.alpha, beta=shape.beta)
        authority.validate(complete=False)
        return authority

    def _cs_count_uses(term, name, bound=frozenset()):
        if isinstance(term, Deferred):
            # a deferred value's commands use the context it names
            return int(any(n_ == name for n_, _t in term.ctx) and name not in bound)
        if isinstance(term, (Var, FunVar)):
            return int(term.name == name and name not in bound)
        if isinstance(term, (Case, PlusMap, PhasedPlusMap)):
            return max(_cs_count_uses(term.left, name, bound),
                       _cs_count_uses(term.right, name, bound))
        if isinstance(term, NPlusMap):
            return max((_cs_count_uses(branch, name, bound)
                        for branch in term.branches), default=0)
        if isinstance(term, CaseExpr):
            return (_cs_count_uses(term.scrut, name, bound)
                    + max(_cs_count_uses(
                              term.left, name, bound | {term.x}),
                          _cs_count_uses(
                              term.right, name, bound | {term.y})))
        total = 0
        for field, value in _term_fields(term):
            below = bound | _bound_here(term, field)
            if _is_term_node(value):
                total += _cs_count_uses(value, name, below)
            elif isinstance(value, tuple):
                total += sum(_cs_count_uses(item, name, below)
                             for item in value if _is_term_node(item))
        return total

    def _cs_prepare_normal_forms(shape, authority):
        """Construct each q_i once, normalize only it, and retain M_i."""
        avoid = _all_names(shape.occurrence)
        summands = authority.ordered_summands
        expected_inputs = authority.expected_branch_inputs
        ports, normalized = [], []
        for index, (branch, summand, expected_input) in enumerate(zip(
                shape.branch_terms, summands,
                expected_inputs)):
            name = _fresh_name(f"cs_port_{index}", avoid)
            ports.append((name, summand))
            live = Var(name, summand)
            producer = (Pair(shape.shared_term, live)
                        if shape.orientation == "R"
                        else Pair(live, shape.shared_term))
            if (isinstance(branch, LetPair)
                    and isinstance(branch.pair, Id)
                    and branch.pair.ty == expected_input):
                q_i = LetPair(
                    branch.x, branch.y, branch.ty_x, branch.ty_y,
                    producer, branch.body)
            else:
                q_i = Seq(producer, branch)
            assert_well_typed(q_i)
            m_i = _normalize(q_i)
            assert_well_typed(m_i)

            captured = (tuple(authority.gamma_bindings[index])
                        + tuple(authority.delta_bindings))
            expected = {b.name: b.logical for b in captured}
            if len(expected) != len(captured):
                raise CSUnsupported(
                    f"Emit-CS branch {index}: a captured name aliases "
                    "another owned resource")
            _fin_ = _cs_fragments_in[0] or {}
            free_m = tuple(e for e in _ordered_free_vars(m_i)
                           if e[0] not in _fin_)
            by_name = dict(free_m)
            if (len(by_name) != len(free_m)
                    or by_name.get(name) != summand
                    or {n: ty for n, ty in free_m if n != name}
                    != expected):
                raise CSUnsupported(
                    f"Emit-CS branch {index}: NF_LO(q_i) has judgment "
                    f"{free_m}, expected formal {(name, summand)} plus "
                    f"{tuple(expected.items())}")
            if _cs_count_uses(m_i, name) != 1:
                raise CSUnsupported(
                    f"Emit-CS branch {index}: formal port is not linear")
            for binding in captured:
                if _cs_count_uses(m_i, binding.name) != 1:
                    raise CSUnsupported(
                        f"Emit-CS branch {index}: {binding.name!r} is not "
                        "linear in the normalized branch")
            normalized.append(m_i)

        if (_cs_count_uses(normalized[0], ports[1][0])
                or _cs_count_uses(normalized[1], ports[0][0])):
            raise CSUnsupported(
                "Emit-CS formal port leaked into the other alternative")
        return tuple(ports), tuple(normalized)

    def _cs_gate_free_tail(term):
        if term is None:
            return True
        atoms = (DistL, DistR, UndistL, UndistR, TwistTen, TwistPlus,
                 AssocTenL, AssocTenR, AssocPlusL, AssocPlusR,
                 TagPerm, WireIdentity, Id)
        if isinstance(term, (Seq, TenTerm)):
            return (_cs_gate_free_tail(term.f)
                    and _cs_gate_free_tail(term.g))
        return isinstance(term, atoms)

    def _cs_projection(artifact, index, polarity, alphabet,
                       label_wires, root, captured):
        """Issue j_i^-/j_i^+ from the retained formal/result interface."""
        chart = (artifact.selected_boundary.ingress
                 if polarity == "ingress"
                 else artifact.selected_boundary.egress)
        label_wires = tuple(label_wires)
        alphabet = tuple(alphabet)
        positions = {code: i for i, code in enumerate(alphabet)}
        labels = []
        for row in chart.codes:
            symbol = gather_code(row, label_wires, chart.n_qubits)
            if symbol not in positions:
                raise CSUnsupported(
                    f"Emit-CS branch {index} {polarity} presents "
                    f"{symbol}, outside retained alphabet {alphabet}")
            labels.append(positions[symbol])
        fibre_wires = remaining(range(chart.n_qubits), label_wires)
        projection = RowProjection(
            port=SourcePortRef(
                ref=str(artifact.cut_id), origin_cut=artifact.cut_id,
                path=("cs", str(index), polarity), root=root),
            polarity=polarity, alphabet=alphabet,
            labels=tuple(labels),
            fibre_keys=tuple(
                gather_code(row, fibre_wires, chart.n_qubits)
                for row in chart.codes),
            presenters=(f"cs:{artifact.cut_id}:{polarity}",),
            support=tuple(range(chart.n_qubits)),
            rows=tuple(chart.codes), padding=(),
            label_wires=label_wires, fibre_wires=fibre_wires,
            row_width=chart.n_qubits)
        projection.check_rows(
            chart, f"Emit-CS branch {index} {polarity}: ")
        roles = BranchRoleContext(
            polarity=polarity, payload=(root,),
            fibre=tuple(captured), branch_index=index,
            cut_id=artifact.cut_id)
        return BranchMainProjection(
            branch_index=index, polarity=polarity,
            projection=projection, roles=roles,
            source_boundary=artifact.selected_boundary)

    def _cs_prepare_branch(index, formal_port, m_i,
                           authority, layout, fragments_in=None):
        name, summand = formal_port
        used = (tuple(authority.gamma_bindings[index])
                + tuple(authority.delta_bindings))
        # a retained value handed into the alternative is a deferred
        # computation on no wire of its own: not a context binding
        free_order = tuple(e for e in _ordered_free_vars(m_i)
                           if not (fragments_in and e[0] in fragments_in))
        formal_occurrences = tuple(
            entry for entry in free_order if entry[0] == name)
        context_order = tuple(
            entry for entry in free_order if entry[0] != name)
        expected_context = {
            binding.name: binding.logical for binding in used}
        if (formal_occurrences != (formal_port,)
                or len(context_order) != len(used)
                or dict(context_order) != expected_context):
            raise CSUnsupported(
                f"Emit-CS branch {index}: exact M_i does not retain formal "
                f"{formal_port} plus Gamma_i+delta")

        # Emit(M_i) is packed in retained premise order Gamma_i + delta;
        # free-variable traversal above validates membership but has no
        # authority to reorder the branch judgment.
        placement_bindings = used
        captured_width = sum(len(binding.wires) for binding in used)
        m_dom, m_cod = type_of(m_i)
        main_span = width(m_dom) - captured_width
        if main_span != width(summand):
            raise CSUnsupported(
                f"Emit-CS branch {index} has main span {main_span}, not "
                f"its formal input width {width(summand)}")
        sub_env = {}
        cursor = main_span
        for binding in placement_bindings:
            sub_env[binding.name] = tuple(
                range(cursor, cursor + len(binding.wires)))
            cursor += len(binding.wires)
        selected_in, selected_out = select_frames(m_i)
        n_local = max(
            cursor, allocation_width(m_i, sub_env),
            selected_in.n_qubits, selected_out.n_qubits)
        extra = n_local - cursor
        need_workspace = main_span + extra
        if len(layout.workspace_wires) < need_workspace:
            raise CSUnsupported(
                f"Emit-CS branch {index} needs {need_workspace} "
                "workspace coordinates")
        local_to_ambient = (
            tuple(layout.workspace_wires[:main_span])
            + tuple(w for binding in placement_bindings
                    for w in binding.wires)
            + tuple(layout.workspace_wires[
                main_span:main_span + extra]))
        views, placed_transports = localize_bindings(
            placement_bindings, sub_env, local_to_ambient,
            f"Emit-CS branch {index}: ")
        transports_by_owner = {
            transport.owner_id: transport
            for transport in placed_transports
        }
        if (len(transports_by_owner) != len(used)
                or set(transports_by_owner)
                != {binding.owner_id for binding in used}):
            raise CSUnsupported(
                f"Emit-CS branch {index} lost a retained binding transport")
        transports = tuple(
            transports_by_owner[binding.owner_id] for binding in used)

        parameter_scope = _prov.fork()
        parameter = BranchParameter(
            logical=summand, owner_id=parameter_scope.owner(),
            intro_cut=parameter_scope.cut(), cut_id=parameter_scope.cut(),
            codes=tuple(canonical_frame(summand).codes),
            ingress_placement=tuple(range(width(summand))),
            register_width=n_local)
        root_in = _prov.fork().owner()
        root_out = _prov.fork().owner()
        roots = {
            ("payload", "ingress"): root_in,
            ("payload", "egress"): root_out,
        }
        for binding in used:
            roots[("fibre", binding.owner_id)] = binding.owner_id
        artifact = _compile_branch_artifact(
            m_i, env=sub_env, scope=_branch_scope(),
            parameter=parameter, typed_env=views, port_roots=roots,
            already_normalized=True, fragments_in=fragments_in)
        if artifact.circuit.n_qubits != len(local_to_ambient):
            raise CSUnsupported(
                f"Emit-CS branch {index} compiled on "
                f"{artifact.circuit.n_qubits} wires but its retained "
                f"placement has {len(local_to_ambient)}")

        ingress = _cs_projection(
            artifact, index, "ingress",
            canonical_frame(summand).codes,
            tuple(range(width(summand))), root_in,
            tuple(binding.owner_id for binding in used))
        result_interface = artifact.egress_interface
        if result_interface is None:
            raise CSUnsupported(
                f"Emit-CS branch {index} retained no result interface")
        result_interface.require_provenance(
            f"Emit-CS branch {index} result: ")
        if (result_interface.polarity != "egress"
                or result_interface.cut_id != artifact.cut_id
                or result_interface.logical != m_cod):
            raise CSUnsupported(
                f"Emit-CS branch {index} result interface is not the "
                "compiled M_i egress")
        result_interface.check_reconstructs(
            artifact.fout,
            f"Emit-CS branch {index} result: ")

        result_chart = artifact.selected_boundary.egress
        result_face = artifact.letpair_egress_face
        if result_face is None:
            raise CSUnsupported(
                f"Emit-CS branch {index} retained no result face")
        result_face.check_against(
            result_chart, artifact.cut_id,
            f"Emit-CS branch {index} result: ")
        if (result_face.logical is not None
                and result_face.logical != m_cod):
            raise CSUnsupported(
                f"Emit-CS branch {index} result face has the wrong type")
        if code_count(result_face.alphabet) != semantic_dim(m_cod):
            raise CSUnsupported(
                f"Emit-CS branch {index} result face has the wrong alphabet")
        egress = _cs_projection(
            artifact, index, "egress",
            tuple(result_face.alphabet), tuple(result_face.placement),
            root_out, tuple(binding.owner_id for binding in used))
        if code_count(egress.alphabet) != semantic_dim(m_cod):
            raise CSUnsupported(
                f"Emit-CS branch {index} result alphabet has wrong size")
        projection = {"ingress": ingress, "egress": egress}
        branch_inputs = BranchInputs(
            index=index, artifact=artifact,
            uses=tuple(binding.owner_id for binding in used),
            bindings=used, local_to_ambient=local_to_ambient,
            transport=transports, projections=projection)
        return branch_inputs, projection, parameter

    def _execute_cs(shape, offset, env, parent_in, parent_out):
        """Execute one recognized CS occurrence without rebuilding its AST."""
        nonlocal circ, p
        occ = _cur_occ[0]
        _fin = _cs_fragments_in[0]      # cleared by the case that set it
        cut = _cut_ids[occ]
        outer_circuit, entry_perm = circ, p
        authority = None
        trace = []
        try:
            if not _cs_gate_free_tail(shape.original_tail):
                raise CSUnsupported(
                    "Emit-CS tail is not a gate-free structural path")
            authority = _cs_capture_authority(shape, env)
            ports, normalized = _cs_prepare_normal_forms(
                shape, authority)
            branch_cod = tuple(type_of(term)[1]
                               for term in normalized)
            summands = authority.ordered_summands
            sum_in = Plus(summands[0], summands[1])
            sum_out = Plus(branch_cod[0], branch_cod[1])
            if type_of(shape.scrutinee)[1] != sum_in:
                raise CSUnsupported(
                    "Emit-CS T does not produce the retained sum input")
            k_cod = type_of(shape.occurrence)[1]
            if shape.original_tail is None:
                if sum_out != k_cod:
                    raise CSUnsupported(
                        "Emit-CS has no structural Frame to K")
                structural_path = ()
            else:
                tail_dom, tail_cod = type_of(shape.original_tail)
                if tail_dom != sum_out or tail_cod != k_cod:
                    raise CSUnsupported(
                        "Emit-CS tail is not typed from Block to K")
                structural_path = _capture_cs_endpoint_transports(shape.original_tail)

            n_ambient = len(p.new_to_old)
            stage = Circuit(n_ambient)
            circ = stage

            # T is emitted exactly once, into the transactional stage.
            t_artifact = go(shape.scrutinee, offset, env)
            # the register's positions as T left them: every position outside
            # this occurrence's slot (a sibling pair component, a retained
            # value's question, an enclosing lambda's domain) keeps its wire
            # when the block exits; only the slot is re-routed to the result
            p_after_t = p
            trace.append(CSExecutionEvent(
                operation="T", subject=t_artifact, branch_index=None,
                detail=shape.scrutinee, gate_count=0))
            t_boundary = t_artifact.selected_boundary
            t_face = t_artifact.egress_face
            if t_boundary is None or t_face is None:
                raise CSUnsupported("Emit-CS T issued no egress face")
            main_in = tuple(t_face.interface_wires)
            if len(main_in) != width(sum_in):
                raise CSUnsupported(
                    f"Emit-CS T interface {main_in} has wrong width")
            tag_count = tag_width(sum_in)
            tag_wires = tuple(main_in[:tag_count])

            owned_ids = {
                binding.owner_id
                for group in (authority.gamma_bindings[0],
                              authority.gamma_bindings[1],
                              authority.delta_bindings)
                for binding in group
            }
            owned = tuple(
                binding for binding in authority.occurrence_bindings
                if binding.owner_id in owned_ids)
            if {binding.owner_id for binding in owned} != owned_ids:
                raise CSUnsupported(
                    "Emit-CS lost an owned Gamma/delta binding")
            owned_wires = tuple(
                wire for binding in owned for wire in binding.wires)
            if set(owned_wires) & set(tag_wires):
                raise CSUnsupported(
                    "Emit-CS T tag overlaps Gamma/delta")
            order = dict.fromkeys((*main_in[tag_count:], *range(n_ambient)))
            workspace = list(remaining(order, tag_wires, owned_wires))
            layout = UseBlockLayout(
                ambient_width=n_ambient, owned_wires=owned_wires,
                tag_wires=tag_wires,
                workspace_wires=tuple(workspace),
                independent_polarities=True)

            prepared, projections, parameters = [], [], []
            for index in range(2):
                branch_input, projection, parameter = (
                    _cs_prepare_branch(
                        index, ports[index], normalized[index],
                        authority, layout, fragments_in=_fin))
                prepared.append(branch_input)
                projections.append(projection)
                parameters.append(parameter)
                trace.append(CSExecutionEvent(
                    operation="M", subject=branch_input.artifact,
                    branch_index=index, detail=(normalized[index], parameter),
                    gate_count=0))
            _cs_frozen_out[0] = tuple(
                (bi.artifact.frozen or {}) for bi in prepared)

            complete_1 = complete_branch(
                index=0, artifact=prepared[0].artifact,
                uses=prepared[0].uses,
                inactive=tuple(authority.gamma_bindings[1]),
                used_bindings=prepared[0].bindings,
                binding_transport=prepared[0].transport,
                local_to_ambient=prepared[0].local_to_ambient,
                tag_value=0, ambient_width=n_ambient, label="cs",
                projections=prepared[0].projections,
                inactive_before=False)
            trace.append(CSExecutionEvent(
                operation="Complete", subject=complete_1, branch_index=0,
                detail=None, gate_count=0))
            complete_2 = complete_branch(
                index=1, artifact=prepared[1].artifact,
                uses=prepared[1].uses,
                inactive=tuple(authority.gamma_bindings[0]),
                used_bindings=prepared[1].bindings,
                binding_transport=prepared[1].transport,
                local_to_ambient=prepared[1].local_to_ambient,
                tag_value=1, ambient_width=n_ambient, label="cs",
                projections=prepared[1].projections,
                inactive_before=True)
            trace.append(CSExecutionEvent(
                operation="Complete", subject=complete_2, branch_index=1,
                detail=None, gate_count=0))
            completed = (complete_1, complete_2)
            block = plan_use_block(completed, layout, label="cs")
            trace.append(CSExecutionEvent(
                operation="Block", subject=block, branch_index=None,
                detail=None, gate_count=0))
            _preflight_open_use_block(block, n_ambient)
            check_block_resource_identity(
                block, owned, tuple(parameter.owner_id
                                    for parameter in parameters), "Emit-CS: ")

            descriptor = BlockDescriptor(
                cut_id=cut,
                branch_cuts=tuple(
                    branch.artifact.cut_id for branch in block.branches),
                tag_values=tuple(
                    branch.tag_value for branch in block.branches),
                uses=tuple(tuple(branch.uses)
                           for branch in block.branches),
                inactive=tuple(
                    tuple(binding.owner_id for binding in branch.inactive)
                    for branch in block.branches),
                block_dims=tuple(branch.dim for branch in block.branches),
                tag_wires=tuple(block.tag_wires),
                block_to_ambient=tuple(block.block_to_ambient),
                block_width=block.block_width,
                ambient_width=block.ambient_width)
            descriptor.check_against(block)
            block_in = aggregate_block_chart(
                block, "ingress", descriptor,
                root=_link(cut, "ingress"))
            block_out = aggregate_block_chart(
                block, "egress", descriptor,
                root=_link(cut, "egress"))

            main_out = _cs_block_egress_wires(block)
            block_to_ambient = tuple(block.block_to_ambient)
            try:
                main_in_block = locate(block_to_ambient, main_in)
                main_out_block = locate(block_to_ambient, main_out)
            except ValueError as error:
                raise CSUnsupported(
                    "Emit-CS interface lies outside its Block") from error

            alpha_in = antecedent_main_alphabet(
                block, main_in, "ingress", "Emit-CS ingress: ")
            alpha_out = antecedent_main_alphabet(
                block, main_out, "egress", "Emit-CS egress: ")
            block_face_in = _issue_block_face(
                block_in, block, alpha_in, main_in_block,
                main_in, cut, "ingress")
            block_face_out = _issue_block_face(
                block_out, block, alpha_out, main_out_block,
                main_out, cut, "egress")
            block_boundary = SelectedBoundary(
                ingress=block_in, egress=block_out,
                origin="cs:complete-block", authority=DERIVED)

            consumer_frame = Frame(
                logical=sum_in, n_qubits=len(main_in),
                codes=tuple(alpha_in), label="CS Block input")
            producer_frame = Frame(
                logical=sum_in, n_qubits=len(main_in),
                codes=tuple(t_face.alphabet), label="CS T output")
            transport = make_cut_transport(
                consumer_frame, producer_frame, main_in, n_ambient,
                label="Emit-CS producer-first splice",
                producer_wires=main_in, consumer_wires=main_in)

            def ambient_chart(chart, wires, logical, side):
                return _ambient_chart(
                    chart, wires, n_ambient, logical=logical,
                    root=_child_root(t_artifact, side))

            t_in_chart = ambient_chart(
                t_boundary.ingress, t_artifact.ingress_wires,
                t_artifact.input_frame.logical, "ingress")
            t_out_chart = ambient_chart(
                t_boundary.egress, t_artifact.egress_wires,
                t_artifact.output_frame.logical, "egress")
            ambient_t = _dc_replace(
                t_boundary, ingress=t_in_chart, egress=t_out_chart)
            producer_support = (
                t_in_chart.support("Emit-CS T ingress: "),
                t_out_chart.support("Emit-CS T egress: "))
            consumer_support = (
                block_in.support("Emit-CS Block ingress: "),
                block_out.support("Emit-CS Block egress: "))

            if t_boundary.egress.space == "ambient":
                producer_face = t_face
                producer_face.check_against(
                    t_out_chart, t_artifact.cut_id, "Emit-CS T: ")
            else:
                producer_face = _whole_premise_face(
                    t_out_chart, t_artifact.egress_interface,
                    t_artifact.cut_id, "egress", "Emit-CS T: ")
            if t_boundary.ingress.space == "ambient":
                producer_in_face = t_artifact.ingress_face
            else:
                producer_in_face = _whole_premise_face(
                    t_in_chart, t_artifact.ingress_interface,
                    t_artifact.cut_id, "ingress", "Emit-CS T: ")
            if producer_face is None:
                raise CSUnsupported(
                    "Emit-CS could not transport T's egress face")

            consumer_interface = InterfaceEmbedding(
                ambient_width=n_ambient, ordered_wires=main_in,
                local_codes=tuple(alpha_in),
                frame_width=len(main_in), logical=sum_in,
                cut_id=cut, origin_cut=cut, polarity="ingress")
            splice, splice_in_face, splice_out_face = seq_cut(
                ambient_t, block_boundary, transport,
                producer_support=producer_support,
                consumer_support=consumer_support,
                producer_face=producer_face,
                consumer_face=block_face_in,
                producer_ingress_face=producer_in_face,
                consumer_egress_face=block_face_out,
                producer_interface=t_artifact.egress_interface,
                consumer_interface=consumer_interface,
                where="Emit-CS: ", label="cs:producer-first-splice",
                preserve_relation=True)
            trace.append(CSExecutionEvent(
                operation="Splice", subject=splice, branch_index=None,
                detail=(transport, splice_in_face, splice_out_face),
                gate_count=0))
            frame_gate_start = stage.n_gates

            reuse_splice_ingress = not authority.occurrence_bindings
            if reuse_splice_ingress:
                input_wires = tuple(splice.ingress.support(
                    "Emit-CS closed Frame ingress: "))
            else:
                input_wires = tuple(
                    wire for binding in authority.occurrence_bindings
                    for wire in binding.wires)
            if (len(input_wires) != parent_in.n_qubits
                    or len(set(input_wires)) != len(input_wires)):
                raise CSUnsupported(
                    "Emit-CS retained K ingress does not give one exact "
                    "ordered ambient placement")
            if reuse_splice_ingress:
                binding_codes = tuple(splice.ingress.codes)
            else:
                retained_unit = Frame(
                    logical=Unit(), n_qubits=n_ambient, codes=(0,),
                    label="Frame_delta,K retained unit")
                binding_codes = completed_embedding(
                    retained_unit, authority.occurrence_bindings)
                selected_input_codes = tuple(
                    scatter_code(code, input_wires, n_ambient)
                    for code in parent_in.codes)
                if binding_codes != selected_input_codes:
                    raise CSUnsupported(
                        "Emit-CS retained occurrence bindings disagree with "
                        "K's selected ingress order")
            frame_ingress_factors = []
            for binding in authority.occurrence_bindings:
                factor_id = _prov.fork().owner()
                frame_ingress_factors.append(ChartFactor(
                    factor_id=factor_id,
                    source=FactorSource((SourcePortRef(
                        ref=factor_id, origin_cut=binding.intro_cut,
                        path=("cs", "Frame_delta,K", "ingress"),
                        root=binding.owner_id),)),
                    name=binding.name, owner=binding.owner_id,
                    n_qubits=len(binding.wires),
                    codes=tuple(binding.codes),
                    role="residual", logical=binding.logical))
            frame_ingress_factors = tuple(frame_ingress_factors)
            if reuse_splice_ingress:
                framed_ingress = splice.ingress
            else:
                _frame_rep, _frame_places = scatter_repart(
                    tuple(binding.wires
                          for binding in authority.occurrence_bindings),
                    n_ambient)
                framed_ingress = par_then_repart(
                    frame_ingress_factors, _frame_rep, n_ambient,
                    "Frame_delta,K^-", placements=_frame_places,
                    kind="scatter")
                framed_ingress = _dc_replace(
                    framed_ingress, support_wires=input_wires)
                framed_ingress.validate_joint()
            if tuple(framed_ingress.codes) != binding_codes:
                raise CSUnsupported(
                    "Emit-CS Frame ingress lost its binding product")
            if len(alpha_out) != semantic_dim(parent_out.logical):
                raise CSUnsupported(
                    "Emit-CS Frame egress does not match K's judgment")
            endpoint_iso = (
                tuple(range(len(alpha_out)))
                if shape.original_tail is None
                else _cs_endpoint_path_iso(
                    shape.original_tail, structural_path))
            endpoint_wire = (
                tuple(range(len(main_out)))
                if shape.original_tail is None
                else _cs_endpoint_path_wire(
                    shape.original_tail, structural_path))

            # Frame_{delta,K} retains delta's constructor ordering.  The
            # Block is tag/workspace/owned internally; delta_R exposes the
            # owned shared coordinates first, while delta_L exposes the
            # branch payload first.
            delta_order = tuple(block.tag_wires) + (
                (tuple(owned_wires) + tuple(block.workspace_wires))
                if shape.orientation == "R"
                else (tuple(block.workspace_wires) + tuple(owned_wires)))
            if (len(delta_order) != n_ambient
                    or sorted(delta_order) != list(range(n_ambient))):
                raise ProvenanceError(
                    "Emit-CS delta ordering does not cover the register")
            delta_pending = WirePerm(n_ambient, list(delta_order))
            pre_tail_slot = _slot_wires(
                tuple(delta_pending.new_to_old), offset, len(main_out))
            wire_on_slot = (
                len(endpoint_wire) == len(main_out)
                and tuple(main_out) == pre_tail_slot)
            if wire_on_slot:
                endpoint_out_wires = tuple(
                    main_out[wire] for wire in endpoint_wire)
                from compile.frames import permute_index
                wire_alpha_out = tuple(
                    permute_index(code, endpoint_wire, len(main_out))
                    for code in alpha_out)
                endpoint_step = embed_local_perm(
                    WirePerm(len(endpoint_wire), list(endpoint_wire)), offset)
                endpoint_pending = compose(endpoint_step, delta_pending)
                if (_slot_wires(tuple(endpoint_pending.new_to_old), offset,
                                len(endpoint_out_wires))
                        != endpoint_out_wires):
                    raise ProvenanceError(
                        "Emit-CS endpoint wire component missed its slot")
            else:
                endpoint_out_wires = tuple(main_out)
                wire_alpha_out = tuple(alpha_out)
                endpoint_pending = delta_pending
            framed_alpha_out = _cs_reindex_endpoint_rows(
                wire_alpha_out, endpoint_iso)
            output_codes = tuple(
                scatter_code(code, endpoint_out_wires, n_ambient)
                for code in framed_alpha_out)
            source_codes = tuple(
                scatter_code(code, main_out, n_ambient)
                for code in alpha_out)
            if set(output_codes) != set(source_codes):
                raise ProvenanceError(
                    "Emit-CS endpoint transport changed post-splice rows")
            frame_egress_id = _prov.fork().owner()
            frame_egress_factor = ChartFactor(
                factor_id=frame_egress_id,
                source=FactorSource((SourcePortRef(
                    ref=frame_egress_id, origin_cut=cut,
                    path=("cs", "Frame_delta,K", "egress"),
                    root=_link(cut, "egress")),)),
                name="K", owner=cut,
                n_qubits=len(endpoint_out_wires),
                codes=tuple(framed_alpha_out),
                role="residual", logical=parent_out.logical)
            _eg_rep, _eg_places = scatter_repart(
                (endpoint_out_wires,), n_ambient)
            framed_egress = par_then_repart(
                (frame_egress_factor,), _eg_rep, n_ambient,
                "Frame_delta,K^+", placements=_eg_places,
                kind="scatter")
            framed_egress = _dc_replace(
                framed_egress, support_wires=endpoint_out_wires)
            framed_egress.validate_joint()
            if tuple(framed_egress.codes) != output_codes:
                raise CSUnsupported(
                    "Emit-CS Frame egress lost its retained result")
            framed = SelectedBoundary(
                ingress=framed_ingress, egress=framed_egress,
                origin="cs:Frame_delta,K", authority=DERIVED)
            frame_in = Frame(
                logical=parent_in.logical, n_qubits=n_ambient,
                codes=tuple(framed.ingress.codes),
                label="Frame_delta,K^-")
            frame_out = Frame(
                logical=parent_out.logical, n_qubits=n_ambient,
                codes=tuple(framed.egress.codes),
                label="Frame_delta,K^+")
            frame_gate_count = stage.n_gates - frame_gate_start
            frame_authority = CSFrameAuthority(
                source_boundary=splice, framed_boundary=framed,
                delta=shape.original_delta, tail=shape.original_tail,
                structural_path=structural_path,
                interface_ordering=(input_wires, endpoint_out_wires),
                input_frame=frame_in, output_frame=frame_out,
                gate_count=frame_gate_count)
            frame_authority.validate()
            trace.append(CSExecutionEvent(
                operation="Frame", subject=frame_authority,
                branch_index=None, detail=framed, gate_count=frame_gate_count))

            egress_face = CutFace(
                factor_ids=(frame_egress_factor.factor_id,),
                polarity="egress", cut_id=cut, origin_cut=cut,
                codes=tuple(framed_alpha_out), placement=endpoint_out_wires,
                labels=tuple(range(len(framed_alpha_out))),
                n_labels=len(framed_alpha_out),
                alphabet=tuple(framed_alpha_out),
                interface_wires=endpoint_out_wires,
                fibre_sizes=tuple(1 for _ in framed_alpha_out),
                role="residual", logical=parent_out.logical,
                whole_chart=False)
            egress_face.check_against(
                framed.egress, cut, "Emit-CS framed egress: ")
            if reuse_splice_ingress:
                if splice_in_face is None:
                    raise CSUnsupported(
                        "Emit-CS closed Frame has no retained ingress face")
                ingress_face = splice_in_face.recut(cut, "ingress")
            else:
                ingress_face = CutFace(
                    factor_ids=tuple(
                        f.factor_id for f in frame_ingress_factors),
                    polarity="ingress", cut_id=cut, origin_cut=cut,
                    codes=tuple(parent_in.codes), placement=input_wires,
                    labels=tuple(range(len(parent_in.codes))),
                    n_labels=len(parent_in.codes),
                    alphabet=tuple(parent_in.codes),
                    interface_wires=input_wires,
                    fibre_sizes=tuple(1 for _ in parent_in.codes),
                    role="", logical=None,
                    whole_chart=False)
            ingress_face.check_against(
                framed.ingress, cut, "Emit-CS framed ingress: ")
            authority = _dc_replace(
                authority, endpoint_transports=structural_path,
                branch_projections=tuple(projections),
                interface_ordering=(input_wires, endpoint_out_wires),
                splice_transport=transport)
            plan = _CSPlan(
                orientation=shape.orientation,
                original_delta=shape.original_delta,
                original_tail=shape.original_tail,
                scrutinee=shape.scrutinee,
                formal_ports=ports,
                normalized_branches=normalized,
                shared_bindings=tuple(
                    (binding.name, binding.logical)
                    for binding in authority.delta_bindings),
                authority=authority, occurrence=shape.occurrence,
                occurrence_id=occ, occurrence_cut=cut,
                shared_term=shape.shared_term,
                branch_terms=shape.branch_terms,
                gamma_bindings=authority.gamma_bindings,
                delta_bindings=authority.delta_bindings,
                omega_bindings=authority.omega_bindings,
                branch_transports=tuple(
                    branch.transport for branch in prepared),
                endpoint_transports=structural_path,
                alpha=shape.alpha, beta=shape.beta,
                shared_side=shape.shared_side)
            plan.validate()
            import math as _math
            phase_applications = (
                (0, shape.alpha / _math.pi),
                (1, shape.beta / _math.pi))
            execution_trace = tuple(trace)
            trace_counts = _cs_execution_trace_counts(execution_trace)
            certificate = CSExecutionCertificate(
                occurrence=shape.occurrence, occurrence_id=occ,
                occurrence_cut=cut, plan=plan, authority=authority,
                branch_artifacts=tuple(
                    branch.artifact for branch in prepared),
                branch_parameters=tuple(parameters),
                scrutinee_artifact=t_artifact,
                completed_branches=completed, block_plan=block,
                splice_boundary=splice,
                splice_ingress_face=splice_in_face,
                splice_egress_face=splice_out_face,
                framed_boundary=framed,
                frame_authority=frame_authority,
                execution_trace=execution_trace,
                static_phases=phase_applications,
                **trace_counts)
            certificate.validate()

            # Physical emission consumes the exact validated records.
            emit_align_transport(circ, transport, inverse=True)
            _emit_open_use_block(circ, block)
            for tag, phase_ht in phase_applications:
                if abs(phase_ht) > 1e-12:
                    _emit_exact_tag_phase(
                        circ, list(tag_wires), tag, phase_ht)
            emit_align_transport(circ, transport, inverse=False)

            outer_circuit.append(stage)
            circ = outer_circuit
            # The exit layout: the result at THIS occurrence's slot; a live
            # binding the block neither read nor produced (a sibling pair
            # component, a retained value's question) keeps the position T
            # left it at; every wire the block consumed (its tag, the owned
            # context, its own inputs) and every spare follows in
            # Frame_{delta,K}'s constructor ordering, as before
            _live = {w for ws in (env or {}).values()
                     for w in ws if isinstance(w, int) and w >= 0}
            _consumed = (set(tag_wires) | set(owned_wires) | set(main_in)
                         | set(endpoint_out_wires))
            _final = [None] * n_ambient
            for i, w in enumerate(endpoint_out_wires):
                _final[offset + i] = w
            _pos_after = {w: i for i, w in enumerate(p_after_t.new_to_old)}
            for w in sorted(_live - _consumed):
                i = _pos_after[w]
                if _final[i] is None:
                    _final[i] = w
            _placed = set(w for w in _final if w is not None)
            _rest = deque(w for w in endpoint_pending.new_to_old if w not in _placed)
            for i in range(n_ambient):
                if _final[i] is None:
                    _final[i] = _rest.popleft()
            p = WirePerm(n_ambient, _final)
            if explain and list(p.new_to_old) != list(endpoint_pending.new_to_old):
                log.append(f"Emit-CS exit: result at [{offset},"
                           f"{offset + len(endpoint_out_wires)}), live "
                           f"siblings kept in place")
            _frame_in_override[occ] = frame_in
            _frame_override[occ] = frame_out
            _boundary_sink[occ] = framed
            _face_sink[occ] = (ingress_face, egress_face)
            input_wires = tuple(framed.ingress.support(
                "Emit-CS framed ingress: "))
            _placement_sink[occ] = input_wires
            _egress_sink[occ] = endpoint_out_wires
            _interface_sink[occ] = (
                (input_wires, None), (endpoint_out_wires, None))
            _placement_plans[occ] = block
            _plan_sink[occ] = plan
            _cs_execution_sink[occ] = certificate
            _CS_PLANNED.append(plan)
            _CS_EXECUTED.append(certificate)
            return certificate
        except Exception as error:
            circ = outer_circuit
            p = entry_perm
            reason = f"{type(error).__name__}: {error}"
            _CS_UNSUPPORTED.append((shape.orientation, reason))
            if isinstance(error, CSUnsupported):
                raise
            raise CSUnsupported(
                f"recognized Emit-CS occurrence is unsupported: "
                f"{reason}") from error

    def _emit_open_nplusmap(t, k, offset, env, parent_in, parent_out):
        """Emit an open n-ary sum DIRECTLY from its completed-branch Block.

        THE single placement authority for this occurrence. Every alternative
        is prepared exactly once, here, and the objects prepared are the exact
        objects the planner and the emitter consume -- by identity, not
        through a second parallel record. Nothing below re-selects the parent
        frames, rescans a branch's syntax, recompiles a substituted branch, or

        reconstructs a placement from `payload_base`, a width, or a physical
        wire.

        Once the prepared roots exist the completed plan is OWED: no failure
        here is swallowed and there is no legacy fallback, and every check runs
        before the parent circuit gains a command.
        """
        occ = _cur_occ[0]
        n_amb = len(p.new_to_old)

        # -- the occurrence's owned resources, in one recorded order --------
        _fv_uniq, _seen_nm = [], set()
        for _br in t.branches:
            for nm, ty_ in _ordered_free_vars(_br):
                if nm not in _seen_nm:
                    _seen_nm.add(nm)
                    _fv_uniq.append((nm, ty_))
        _ub_scope = _prov.fork()
        _bindings = _typed_bindings(_fv_uniq, _ub_scope, env)
        if not _bindings:
            raise UnsupportedFrame(
                f"NPlusMap: the occurrence is open in {[nm for nm, _ in _fv_uniq]} "
                f"but no binding could be taken from the environment, so the "
                f"Block has no context to complete against.")
        check_binding_consistency(_bindings, "NPlusMap open: ")

        _main_w = max(parent_in.n_qubits, parent_out.n_qubits)
        _layout = use_block_layout(_bindings, _main_w, k, n_amb)

        # -- PREPARE every alternative EXACTLY once -------------------------
        _prepared, _param_owners, _np_proj = [], [], {}
        for i, (st, br) in enumerate(zip(t.summand_types, t.branches)):
            pw = width(st)
            fv = _ordered_free_vars(br)
            if fv:
                sub_env, ctx_pos = {}, pw
                for nm, ty_fv in fv:
                    w_fv = width(ty_fv)
                    sub_env[nm] = list(range(ctx_pos, ctx_pos + w_fv))
                    ctx_pos += w_fv
                # Recorded ONCE, here: which owned resources this branch binds.
                _used = _typed_bindings(fv, _ub_scope, env)
                # THE HANDOFF, through the shared localiser. The parent's
                # binding is handed down as a branch-local VIEW -- same owner,
                # same introduction lineage, same type and ordered codes, on
                # the branch-local wires this adapter assigned it -- and the
                # nested compilation adopts that identity instead of minting
                # its own.
                _local = tuple(_layout.workspace_wires[:pw]) + tuple(
                    w for b in _used for w in b.wires)
                _views, _transport = localize_bindings(
                    _used, sub_env, _local, f"NPlusMap open branch {i}: ")
                _to_compile = br
                if deferred_fns:
                    for nm, _ty_fv in fv:
                        _key = tuple(env[nm])
                        if _key in deferred_fns:
                            _to_compile = _substitute(_to_compile, nm,
                                                      deferred_fns[_key])
                    _to_compile = _normalize(_to_compile)
                # THE DERIVATION SITE. This adapter is what puts a live
                # summand payload in the branch's slot, so it is what states
                # it -- from the selected summand type and the workspace
                # placement just chosen, never from the branch term or any
                # geometry.
                _bp = BranchParameter(
                    logical=st, owner_id=_ub_scope.fork().owner(),
                    intro_cut=_ub_scope.cut(), cut_id=_ub_scope.cut(),
                    codes=tuple(canonical_frame(st).codes),
                    ingress_placement=tuple(range(pw)),
                    register_width=ctx_pos)
                # THE BRANCH'S EXTERNAL ROOTS, issued before it compiles.
                _r_in = _roots.get(("payload", "ingress")) \
                    or _prov.fork().owner()
                _r_out = _roots.get(("payload", "egress")) \
                    or _prov.fork().owner()
                _broots = {("payload", "ingress"): _r_in,
                           ("payload", "egress"): _r_out}
                _broots.update({k: v for k, v in _roots.items()
                                if k[0] == "fibre"})
                for _b in _used:
                    _broots[("fibre", _b.owner_id)] = _b.owner_id
                _art = _compile_branch_artifact(
                    _to_compile, env=sub_env, scope=_branch_scope(),
                    parameter=_bp, typed_env=_views, port_roots=_broots)
                _param_owners.append(_bp.owner_id)
                _np_proj[i] = _branch_projections(
                    _art, _broots, _r_in, _r_out,
                    tuple(b.owner_id for b in _used), i)
            else:
                # No free variable at all: this alternative uses nothing.
                # Recorded, not rediscovered later by a second scan.
                # A context-free branch still presents a main occurrence.
                _used, _transport = (), ()
                _local = tuple(_layout.workspace_wires[:pw])
                _r_in = _roots.get(("payload", "ingress")) \
                    or _prov.fork().owner()
                _r_out = _roots.get(("payload", "egress")) \
                    or _prov.fork().owner()
                _broots = {("payload", "ingress"): _r_in,
                           ("payload", "egress"): _r_out}
                _broots.update({k: v for k, v in _roots.items()
                                if k[0] == "fibre"})
                _art = _compile_branch_artifact(br, scope=_branch_scope(),
                                                port_roots=_broots)
                _np_proj[i] = _branch_projections(
                    _art, _broots, _r_in, _r_out, (), i)
            _prepared.append(BranchInputs(
                index=i, artifact=_art,
                uses=tuple(b.owner_id for b in _used),
                bindings=tuple(_used), local_to_ambient=_local,
                transport=_transport, projections=_np_proj.get(i)))

        # COMPLETE each alternative against the context it does NOT use, then
        # Block the results. The plan holds the prepared artifacts themselves.
        _ublock = _plan_use_block_from(tuple(_prepared), _bindings, _layout,
                                       label="n")
        if _ublock is None:
            raise UnsupportedFrame(
                "NPlusMap: the completed-branch Block could not be planned "
                "for an open occurrence; failing closed before emission.")
        # THE authoritative placement. The audit list holds the same object.
        _placement_plans[occ] = _ublock
        _USE_BLOCK_OBSERVED.append(_ublock)

        # -- the parent's own interface, built FROM THE RECORDED LAYOUT ------
        # Not "widen canonically, then attach a port": the main sum is placed
        # on exactly the tag and workspace coordinates the layout selected
        # around the owned context, and the owned context appears once, as a
        # typed context port carrying its binder's identity and lineage.
        _dom, _cod = type_of(t)
        _cut = _cut_ids[occ]
        _cand_ports = tuple(
            Port(b.name, b.logical, tuple(b.wires), role="context",
                 owner_id=b.owner_id, cut_id=_cut, origin_cut=b.intro_cut)
            for b in _bindings)
        _main_wires = tuple(_layout.tag_wires) + tuple(_layout.workspace_wires)

        def _main_frame(ty, label):
            base = canonical_frame(ty)
            if base.n_qubits != len(_main_wires):
                raise UnsupportedFrame(
                    f"NPlusMap open: {_pretty_ty(ty)} needs "
                    f"{base.n_qubits} main coordinates but the layout "
                    f"selected {len(_main_wires)}; the two sides of this "
                    f"occurrence do not share one main placement. Failing "
                    f"closed before emission.")
            return Frame(logical=ty, n_qubits=n_amb,
                         codes=tuple(scatter_code(c, _main_wires, n_amb)
                                     for c in base.codes),
                         label=label)

        _fin_main = _main_frame(_dom, "NPlusMap open in")
        _fout_main = _main_frame(_cod, "NPlusMap open out")

        _bdesc = BlockDescriptor(
            cut_id=_cut,
            branch_cuts=tuple(b.artifact.cut_id for b in _ublock.branches),
            tag_values=tuple(b.tag_value for b in _ublock.branches),
            uses=tuple(tuple(b.uses) for b in _ublock.branches),
            inactive=tuple(tuple(x.owner_id for x in b.inactive)
                           for b in _ublock.branches),
            block_dims=tuple(b.dim for b in _ublock.branches),
            tag_wires=tuple(_ublock.tag_wires),
            block_to_ambient=tuple(_ublock.block_to_ambient),
            block_width=_ublock.block_width,
            ambient_width=_ublock.ambient_width)
        _bdesc.check_against(_ublock)
        # The Block occurrence was introduced HERE, inside this compilation,
        # so per polarity it serves whatever root the handed-down record
        # issues for what this compilation computes -- and records none at
        # all outside any branch. Read through `_link`, never chosen.
        _agg_in = aggregate_block_chart(_ublock, "ingress", _bdesc,
                                        root=_link(_cut, "ingress"))
        _agg_out = aggregate_block_chart(_ublock, "egress", _bdesc,
                                         root=_link(_cut, "egress"))

        # EVERY gate runs before the parent gains a command: the plan's own
        # validation and preflight, then the agreement between the completed
        # parent Frame and the Block it claims to describe -- ordered codes,
        # not merely equal cardinality.
        # EVERY gate runs before the parent gains a command: the plan's own
        # validation and preflight, then -- for each polarity independently --
        # the classification of how the Frame stands to the Block it
        # accompanies. The Block is the complete cut either way; what is
        # decided here is only whether the weaker Frame vocabulary can also
        # present it as main (x) unconditional context. Malformed provenance
        # raises inside the classifier; it never becomes a verdict.
        _preflight_open_use_block(_ublock, circ.n_qubits)
        # ... and the Block's resources ARE this occurrence's resources. The
        # ordered-code agreement below is about the BASIS and is satisfied by
        # any chart of the right shape; this is what refuses one whose factors
        # belong to freshly minted owners.
        check_block_resource_identity(_ublock, _bindings, tuple(_param_owners),
                                      "NPlusMap open: ")
        _cert_in, _pin_ports = classify_factorization(
            side="ingress", main_frame=_fin_main, ports=_cand_ports,
            bindings=_bindings, chart=_agg_in, cut_id=_cut,
            main_wires=_main_wires, where="NPlusMap open ingress: ")
        _cert_out, _pout_ports = classify_factorization(
            side="egress", main_frame=_fout_main, ports=_cand_ports,
            bindings=_bindings, chart=_agg_out, cut_id=_cut,
            main_wires=_main_wires, where="NPlusMap open egress: ")
        _fin_b = _dc_replace(_fin_main, ports=_pin_ports)
        _fout_b = _dc_replace(_fout_main, ports=_pout_ports)
        _ifc_main_in = restrict_to_cut(_fin_b, _main_wires, n_amb,
                                       "NPlusMap open ingress: ")[0]
        _ifc_main_out = restrict_to_cut(_fout_b, _main_wires, n_amb,
                                        "NPlusMap open egress: ")[0]

        _emit_open_use_block(circ, _ublock)
        _frame_in_override[occ] = _fin_b
        _frame_override[occ] = _fout_b
        # The slot this occurrence's INPUT arrived on is its main interface --
        # the tag and workspace coordinates the layout selected. The owned
        # context is not part of that input: the branches USE it, and it is
        # named by the context ports and by the Block, not by the slot. Taken
        # from the recorded layout, so nothing reads it back off a frame width.
        _placement_sink[occ] = _main_wires
        _egress_sink[occ] = _main_wires

        # THE BLOCK'S CUT FACE, issued from the plan's own recorded layout.
        # The cut sits at the tag and workspace coordinates the layout
        # selected; every one of the Block's states carries one of the main
        # interface's labels there, and the projection is many-to-one by
        # construction -- 192 states over six labels, 32 in each fibre. All
        # of them survive; a map from label back to state cannot exist.
        _b2a = tuple(_ublock.block_to_ambient)
        _main_in_block = locate(_b2a, _main_wires)

        def _block_face(chart, main_codes, pol):
            return _issue_block_face(chart, _ublock, main_codes,
                                     _main_in_block, _main_wires, _cut, pol)

        # The alphabet comes from the plan's rows; the recorded main
        # interface is passed only so a disagreement is caught here.
        _face_sink[occ] = (
            _block_face(_agg_in, tuple(_ifc_main_in), "ingress"),
            _block_face(_agg_out, tuple(_ifc_main_out), "egress"))
        # The RESULT coordinates, from the layout the plan already selected.
        # The owned context beside them is completion, not interface: it is
        # carried, not produced, and it must not enlarge an enclosing cut.
        _interface_sink[occ] = ((_main_wires, None), (_main_wires, None))
        _factorization_sink[occ] = (_cert_in, _cert_out)
        _boundary_sink[occ] = SelectedBoundary(
            ingress=_agg_in, egress=_agg_out,
            origin="nplusmap:use-block", authority=DERIVED)
        if explain:
            log.append(
                f"NPlusMap open: emitted {len(_ublock.branches)} completed "
                f"blocks, parent dim {_ublock.ingress.dim}")
        return _ublock

    def _certified_identity(a):
        """Is this compiled child a certified identity relay leg?

        Established from what the child ACTUALLY did -- no commands, no phase
        delta, no permutation change, and an ingress chart that is its egress
        chart -- never from its constructor, its type or equal widths. The
        connector is certified separately, by the caller.
        """
        if a is None or a.selected_boundary is None:
            return False
        if a.n_cmds != 0:
            return False
        if abs(a.phase_delta) > 1e-12:
            return False
        if tuple(a.perm_at_entry) != tuple(a.perm_at_exit):
            return False
        sb = a.selected_boundary
        return same_ordered_codes(sb.ingress.codes, sb.egress.codes)

    def _transport_frame(frame, tr, reg, where):
        """Carry a frame through THE recorded cut transport.

        The same object the gates were emitted from, applied at whichever
        width the frame is actually expressed in -- a cut-local frame through
        the map itself, an ambient one on the cut coordinates it occupies.
        """
        if frame.n_qubits == len(tr.wires):
            codes = tuple(tr.forward[c] for c in frame.codes)
        elif frame.n_qubits == reg:
            codes = tuple(tr.apply(c) for c in frame.codes)
        else:
            raise UnsupportedFrame(
                f"{where}spans {frame.n_qubits} wires, which is neither the "
                f"cut's {len(tr.wires)} nor the register's {reg}")
        if len(set(codes)) != len(codes):
            raise UnsupportedFrame(
                f"{where}is not injective after the cut transport")
        return Frame(logical=frame.logical, n_qubits=frame.n_qubits,
                     codes=codes,
                     label=f"{frame.label}@cut", sectors=(),
                     ports=frame.ports)

    def _lift_premise(artifact, sb, wires, reg, where, *, cut_side):
        """A premise's boundary in the AMBIENT register, with its support.

        The cut places only its adjacent local chart. The outer polarity
        has its own order, even for an operation with no gates. A chart
        already ambient is used as it stands. Nothing is
        widened silently: the support says exactly which coordinates the
        premise constrains, and the composition reads it rather than assuming
        the whole register.
        """
        if sb is None:
            raise UnsupportedFrame(
                f"{where}has no selected boundary, so there is nothing to "
                f"compose at this cut")
        if sb.ingress.space == "ambient" and sb.egress.space == "ambient":
            if sb.ingress.n_qubits != reg or sb.egress.n_qubits != reg:
                raise UnsupportedFrame(
                    f"{where}claims ambient space but spans "
                    f"{sb.ingress.n_qubits}/{sb.egress.n_qubits} of a {reg}-"
                    f"wire register")
            # The support is READ, per polarity. `range(reg)` was never an
            # answer -- it says the chart claims every coordinate, which for
            # a completed Block with declared spectators is false.
            return sb, (sb.ingress.support(where), sb.egress.support(where))
        if sb.ingress.space != "local" or sb.egress.space != "local":
            raise UnsupportedFrame(
                f"{where}mixes {sb.ingress.space!r} and {sb.egress.space!r} "
                f"charts; a cut composes one space at a time")
        def placement(side):
            if side == cut_side:
                ordered = tuple(wires)
            else:
                interface = getattr(artifact, f"{side}_interface")
                if interface is None:
                    raise UnsupportedFrame(
                        f"{where}has no recorded {side} interface")
                ordered = tuple(interface.ordered_wires)
            chart = getattr(sb, side)
            if chart.n_qubits != len(ordered):
                raise UnsupportedFrame(
                    f"{where}has a {chart.n_qubits}-wire local {side} "
                    f"chart on {len(ordered)} recorded wires")
            return ordered

        ins, outs = placement("ingress"), placement("egress")

        def _port(side):
            if artifact is None or artifact.cut_id is None:
                return None
            return SourcePortRef(
                ref=str(artifact.cut_id), origin_cut=artifact.cut_id,
                path=("seq-premise", side),
                root=_link(artifact.cut_id, side))

        return _dc_replace(
            sb,
            ingress=_lift_chart(sb.ingress, ins, reg,
                                f"{sb.ingress.label}@cut",
                                port=_port("ingress")),
            egress=_lift_chart(sb.egress, outs, reg,
                               f"{sb.egress.label}@cut",
                               port=_port("egress"))), (ins, outs)

    def _seq_boundary(a_f, a_g, strict_identity_cut, cut_kind,
                      transport=None, cut_wires=None, interfaces=None,
                      cut_error=None):
        """The ONE narrow Seq rule: relay a derived boundary across an
        identity leg.

        A. left derived, right a certified identity  -> relay the left.
        B. left a certified identity, right derived  -> relay the right.
        C. both frame defaults                       -> frame default.
        D. anything else                             -> fail closed.

        A derived boundary is never silently replaced by a frame default, and
        nothing is relayed across a wire-permutation align, a real Align or a
        sibling that emitted a command, a phase or a permutation. Those are
        general SeqCut transport, which this phase does not implement.
        """
        occ = _cur_occ[0]
        def _relay_faces(child, chart_in, chart_out, why, dedicated=False):
            """Carry a relayed child's faces onto this occurrence.

            A relay hands on the child's boundary UNCHANGED, so the face is
            recut, not re-issued: the factor was presented by the child and
            stays traceable to it. If the chart it describes moved, the face
            is not this chart's and must not be attached -- the relay only
            claims what it actually relayed, and each face is validated
            against the resulting chart before it goes on.
            """
            out = []
            in_face = (child.letpair_ingress_face if dedicated
                       else child.ingress_face)
            out_face = (child.letpair_egress_face if dedicated
                        else child.egress_face)
            for f, ch, pol in ((in_face, chart_in, "ingress"),
                               (out_face, chart_out, "egress")):
                if f is None:
                    out.append(None)
                    continue
                moved = f.recut(_cut_ids[occ], pol)
                moved.check_against(ch, _cut_ids[occ],
                                    f"Seq {why} {pol} relay: ")
                out.append(moved)
            return tuple(out)

        f_der = a_f is not None and a_f.selected_boundary is not None \
            and a_f.selected_boundary.authority == DERIVED
        g_der = a_g is not None and a_g.selected_boundary is not None \
            and a_g.selected_boundary.authority == DERIVED
        _f_fd = a_f is not None and a_f.selected_boundary is not None \
            and a_f.selected_boundary.authority == FRAME_DEFAULT
        _g_fd = a_g is not None and a_g.selected_boundary is not None \
            and a_g.selected_boundary.authority == FRAME_DEFAULT
        if _f_fd and _g_fd:
            # EXACTLY frame-default on both legs -- not merely "neither said
            # derived", which would also swallow a missing boundary.
            _boundary_sink[occ] = "seq:frame-default"
            return
        if strict_identity_cut:
            # L1: a CERTIFIED bound-variable routing handoff. The left leg
            # emitted nothing and carries no phase; it only brought its own
            # recorded binding into the consumer's slot, and it says so with
            # a certificate its own emitter issued. The right child was
            # compiled UNDER that new schedule, so its ambient chart already
            # names the correct physical states: the boundary is relayed
            # BYTE-FOR-BYTE and nothing is transported here. Materialisation
            # still transports the egress exactly once, at finalisation.
            if (g_der and a_f is not None and a_f.routing is not None):
                _cert = a_f.routing
                _cert.validate("Seq: ", artifact=a_f)
                _rb = a_g.selected_boundary
                _reg = len(p.new_to_old)
                if _rb.ingress.space != "ambient" or \
                        _rb.egress.space != "ambient":
                    raise UnsupportedFrame(
                        f"Seq: the routed consumer's boundary is "
                        f"{_rb.ingress.space!r}, not ambient, so a routing "
                        f"handoff cannot relay it")
                if _rb.ingress.n_qubits != _reg or _rb.egress.n_qubits != _reg:
                    raise UnsupportedFrame(
                        f"Seq: the routed consumer's boundary spans "
                        f"{_rb.ingress.n_qubits} wires but the register is "
                        f"{_reg}")
                if tuple(_cert.egress_wires) != tuple(a_g.ingress_wires):
                    raise UnsupportedFrame(
                        f"Seq: the routing handoff is {_cert.egress_wires} "
                        f"but the consumer receives on {a_g.ingress_wires}; "
                        f"they are not the same resource")
                _face_sink[occ] = _relay_faces(a_g, _rb.ingress, _rb.egress,
                                               "routing")
                _lp_faces = _relay_faces(
                    a_g, _rb.ingress, _rb.egress, "routing",
                    dedicated=True)
                if _lp_faces != (None, None):
                    _letpair_face_sink[occ] = _lp_faces
                _boundary_sink[occ] = _dc_replace(
                    _rb, origin=f"seq:routing-relay<-{_rb.origin}")
                return
            # A: left derived, right a CERTIFIED IDENTITY.
            # B: right derived, left a CERTIFIED IDENTITY.
            # What matters is that the other leg is certified to contribute
            # nothing -- not that it happens to lack a derived boundary of
            # its own. A Pair that emits no gate, no phase and no permutation
            # still carries a derived Par boundary, and refusing to relay
            # past it would reject a legitimate identity leg.
            _a_ok = f_der and _certified_identity(a_g)
            _b_ok = g_der and _certified_identity(a_f)
            if _a_ok and _b_ok:
                # Both legs derived AND both certified identities: which one
                # a relay would carry is not determined, so NOTHING is
                # relayed -- the two boundaries are COMPOSED through the
                # cut's own transport below, which needs no such choice.
                _a_ok = _b_ok = False
            if _a_ok:
                _sbf = a_f.selected_boundary
                _face_sink[occ] = _relay_faces(a_f, _sbf.ingress, _sbf.egress,
                                               "left")
                _lp_faces = _relay_faces(
                    a_f, _sbf.ingress, _sbf.egress, "left",
                    dedicated=True)
                if _lp_faces != (None, None):
                    _letpair_face_sink[occ] = _lp_faces
                _boundary_sink[occ] = _dc_replace(
                    _sbf, origin=f"seq:relay-left<-{_sbf.origin}")
                return
            if _b_ok:
                _sbg = a_g.selected_boundary
                _face_sink[occ] = _relay_faces(a_g, _sbg.ingress, _sbg.egress,
                                               "right")
                _lp_faces = _relay_faces(
                    a_g, _sbg.ingress, _sbg.egress, "right",
                    dedicated=True)
                if _lp_faces != (None, None):
                    _letpair_face_sink[occ] = _lp_faces
                _boundary_sink[occ] = _dc_replace(
                    _sbg, origin=f"seq:relay-right<-{_sbg.origin}")
                return
        # GENERAL SeqCut. Nothing is relayed: the two boundaries are
        # COMPOSED through the transport the cut actually selected. A frame
        # default is an explicit selected boundary for its own charts here,
        # not an absence of information.
        if transport is None or cut_wires is None:
            raise UnsupportedFrame(
                f"Seq: the cut is {cut_kind} and no relay applies, but no "
                f"cut transport could be selected, so the two boundaries "
                f"cannot be composed"
                + (f": {cut_error}" if cut_error else "."))
        _reg = len(p.new_to_old)
        # Each premise lifts onto ITS OWN recorded placement inside the cut
        # -- the completion certificate is what relates the two when they
        # differ -- never onto the whole completed cut by fiat.
        _p_own_w = tuple(transport.producer_wires or cut_wires)
        _c_own_w = tuple(transport.consumer_wires or cut_wires)
        _pb, _psup = _lift_premise(a_f, a_f.selected_boundary if a_f else None,
                                   _p_own_w, _reg, "Seq: the producer ",
                                   cut_side="egress")
        _cb, _csup = _lift_premise(a_g, a_g.selected_boundary if a_g else None,
                                   _c_own_w, _reg, "Seq: the consumer ",
                                   cut_side="ingress")
        # No action is consulted here. The composition joins the two
        # LAYOUTS at the cut; what the producer does stays in the composed
        # morphism. Deriving a layout by inverting the producer's physical
        # action would gauge it away.
        # Ingress and egress supports are independent: a premise may claim
        # different coordinates on its two polarities, and collapsing them
        # would make one polarity answer for the other.
        _p_ifc, _c_ifc, _wid_fr = interfaces or (None, None, None)

        # Use the premise's Seq face where it issued one. Otherwise express
        # its recorded result presenters (or its exhaustive product) on its
        # own interface embedding.
        def _face_or_whole(art, chart, rec, pol):
            f = (getattr(art, f"{pol}_face", None)
                 if art is not None else None)
            if f is not None:
                return f
            if art is None:
                return None
            if rec is None:
                rec = getattr(art, f"{pol}_interface", None)
            result_face = getattr(art, f"letpair_{pol}_face", None)
            return _whole_premise_face(chart, rec, _cut_ids[occ], pol,
                                       f"Seq {pol} face: ",
                                       result_face=result_face)

        _pf_e = _face_or_whole(a_f, _pb.egress, _p_ifc, "egress")
        _pf_i = _face_or_whole(a_f, _pb.ingress, None, "ingress")
        _cf_i = _face_or_whole(a_g, _cb.ingress, _c_ifc, "ingress")
        _cf_e = _face_or_whole(a_g, _cb.egress, None, "egress")
        _sb_out, _f_in, _f_out = seq_cut(
            _pb, _cb, transport,
            producer_support=_psup, consumer_support=_csup,
            producer_face=_pf_e, consumer_face=_cf_i,
            producer_ingress_face=_pf_i, consumer_egress_face=_cf_e,
            producer_interface=_p_ifc, consumer_interface=_c_ifc,
            widened_frame=_wid_fr,
            where="Seq: ", label=f"seq:cut<-{_pb.origin}+{_cb.origin}")
        _boundary_sink[occ] = _sb_out
        # The composite's faces are read at THIS occurrence's cut; each keeps
        # the origin of the premise that actually presented the factor.
        _face_sink[occ] = (
            None if _f_in is None else _f_in.recut(_cut_ids[occ], "ingress"),
            None if _f_out is None else _f_out.recut(_cut_ids[occ], "egress"))
        return

    def _var_boundary(t, cert, param, entry, exit_, offset, cut, reg):
        """A bound variable's selected boundary WHEN the derivation has said
        its slot holds a live summand payload.

            S_parameter (x) Y_binding   ->   S_result (x) Y_displaced

        Read positionally: the first factor is the SLOT -- it receives the
        branch parameter and leaves carrying the routed result -- and the
        second is the CARRIER, which brings the binding in and leaves holding
        the displaced payload. So the placements are

            ingress:  S on the entry slot,  Y on the binding
            egress:   S on the exit slot,   Y on the entry slot

        which for a payload at local wire 0 with its binding at wire 1 gives
        ((0,), (1,)) and, before materialisation, ((1,), (0,)). Both come
        from the recorded entry and exit schedules; the egress is never
        obtained by assuming the routing is an involutive swap.

        Without a BranchParameter this rule does not apply at all: an AppCut
        head or a LetPair producer is FETCHED, its slot holds nothing live,
        and its boundary stays exactly what it was.
        """
        w = width(t.ty)
        slot_in = _slot_wires(entry, offset, w)
        slot_out = _slot_wires(exit_, offset, w)
        bind = tuple(cert.wires)
        for nm, ws in (("entry slot", slot_in), ("exit slot", slot_out),
                       ("binding", bind)):
            if len(ws) != w:
                raise UnsupportedFrame(
                    f"bound Var {t.name!r}: its {nm} names {len(ws)} wires "
                    f"for a width-{w} type {pretty(t.ty)}")
        if slot_out != bind:
            raise UnsupportedFrame(
                f"bound Var {t.name!r}: its exit slot is {slot_out} but its "
                f"binding sits on {bind}; it did not route the binding in")
        if param.logical != t.ty:
            raise UnsupportedFrame(
                f"bound Var {t.name!r}: the branch parameter is typed "
                f"{pretty(param.logical)} but the occurrence is "
                f"{pretty(t.ty)}")
        if tuple(param.ingress_placement) != slot_in:
            raise UnsupportedFrame(
                f"bound Var {t.name!r}: the branch parameter was placed on "
                f"{tuple(param.ingress_placement)} but this occurrence's "
                f"entry slot is {slot_in}")
        param.check_against(cert, reg, f"bound Var {t.name!r}: ")

        # ONE slot lineage, TWO polarity presentations. The slot receives the
        # branch parameter and leaves carrying the routed result, so its
        # factor_id is the same on both sides -- one factor lineage -- but
        # each polarity gets its OWN SourcePortRef linked to ITS OWN issued
        # payload root. A single instance linked from ("payload","ingress")
        # would leave the egress presenter serving the ingress occurrence,
        # and the egress role context could not name it.
        def _S(pol):
            return ChartFactor(factor_id=f"param:{param.owner_id}",
                               source=FactorSource((SourcePortRef(
                                   ref=param.owner_id,
                                   origin_cut=param.intro_cut,
                                   path=("branch-parameter", pol),
                                   root=_roots.get(("payload", pol),
                                                   param.owner_id)),)),
                               name="S", owner=cut, n_qubits=w,
                               codes=tuple(param.codes), role="residual",
                               logical=t.ty)

        S_in, S_out = _S("ingress"), _S("egress")
        Y = ChartFactor(factor_id=f"binding:{cert.owner_id}",
                        source=FactorSource((SourcePortRef(
                            ref=cert.owner_id, origin_cut=cut,
                            path=("binding", cert.name),
                            root=_roots.get(("fibre", cert.owner_id),
                                            cert.owner_id)),)),
                        name=f"Y_{cert.name}", owner=cert.owner_id,
                        n_qubits=w, codes=tuple(canonical_frame(t.ty).codes),
                        role="operand", logical=t.ty)

        def side(S, places):
            rep, pl = scatter_repart(places, reg)
            ch = par_then_repart((S, Y), rep, reg, f"var:{t.name}",
                                 placements=pl, kind="scatter")
            ch.validate_joint()
            return ch

        # THE RULE CLASSIFIES ITS OWN FACTORS. S is the live summand payload
        # this derivation was HANDED; Y is the binding it carries beside it.
        # They come from different inputs -- the BranchParameter and the
        # RoutingOnly certificate -- so the split is stated here, not
        # recovered later from where the two happen to sit.
        _part = ((S_in.factor_id,), (Y.factor_id,))
        _sb = SelectedBoundary(ingress=side(S_in, (slot_in, bind)),
                               egress=side(S_out, (slot_out, slot_in)),
                               origin=f"var:branch-parameter({cert.name})",
                               authority=DERIVED,
                               ingress_partition=_part, egress_partition=_part)
        for _pol in ("ingress", "egress"):
            _sb.check_partition(_pol, f"bound Var {t.name!r}: ")
        return _sb

    def _par_boundary(children, occ, label):
        """Par of the immediate children's selected boundaries, in order.

        Both polarities are built independently from each child's OWN
        ingress/egress chart and its OWN recorded ingress/egress placement.
        The schedule is validated against the resulting embed rather than
        assumed, so a placement that does not lay the factors where the codes
        say is refused.
        """
        reg = len(p.new_to_old)
        cut = _cut_ids[occ]

        def side(which):
            factors, places = [], []
            result_faces, result_complete = [], True
            for a in children:
                sb = a.selected_boundary
                if sb is None:
                    raise TypeCheckError(
                        f"{label}: child occurrence {a.occurrence} "
                        f"({type(a.term).__name__}) records no selected "
                        f"boundary")
                ch = sb.ingress if which == "ingress" else sb.egress
                wires = (a.ingress_wires if which == "ingress"
                         else a.egress_wires)
                face_where = (
                    f"{label} child {a.occurrence} result {which}: ")
                result_face = getattr(a, f"letpair_{which}_face", None)
                if result_face is None:
                    result_face = getattr(a, f"{which}_face", None)
                if result_face is not None:
                    result_face.check_against(ch, a.cut_id, face_where)
                exhaustive_source = _exhaustive_face_source(
                    ch, result_face, face_where)
                # Par is ASSOCIATIVE, so a child that is itself a product
                # contributes its OWN ordered factors, with their identities,
                # roles, types and placements intact. Collapsing it into one
                # anonymous factor would keep the dimension and lose exactly
                # what tells S_h (x) Y_Endo from S_h (x) S_y (x) Y_Q.
                if (ch.space == "ambient" and ch.route is not None
                        and ch.route.reconstructible):
                    ch.route.check_schedule()
                    factors.extend(ch.route.parts)
                    places.extend(ch.route.placements)
                    if result_face is None:
                        result_complete = False
                    else:
                        result_faces.append(result_face)
                    continue
                # THE CHILD'S RECORDED OCCURRENCE, mapped by the handed-down
                # record. A child that records no external occurrence -- a
                # frame-default boundary, e.g. a beta-reduced Apply whose cut
                # was eliminated -- displays its OWN minted occurrence, which
                # was introduced inside this compilation; `_link` then reads
                # the enclosing record: a captured binding is fibre, an
                # occurrence introduced inside is what the branch computes,
                # and outside any branch there is no record and the link
                # stays absent. This is the same rule the spine's argument
                # uses; nothing here picks a root because one is in scope.
                # An exhaustive routed face already names every retained
                # source.  Preserve that ordered source set collectively;
                # asking for one root would erase a valid JoinRoute.
                if exhaustive_source is None:
                    _cr = _child_root(a, which)
                    _root = _link(
                        _cr if _cr is not None else a.cut_id, which)
                else:
                    _root = None
                f, w = _child_factor(
                    ch, wires, name=f"S_{type(a.term).__name__}",
                    owner=a.cut_id, logical=(a.input_frame.logical
                                             if which == "ingress"
                                             else a.output_frame.logical),
                    side=which, root=_root, source=exhaustive_source)
                factors.append(f)
                places.append(w)
                if result_face is None:
                    result_complete = False
                elif exhaustive_source is None and not result_face.whole_chart:
                    result_complete = False
                else:
                    # The wrapper presents the child's exact issued
                    # projection, reindexed by its retained row order.
                    result_faces.append(_wrap_result_face(
                        ch, result_face, f, w, cut, which, face_where))
            rep, places = scatter_repart(places, reg)
            ch = par_then_repart(tuple(factors), rep, reg,
                                 f"{label}^{'-' if which == 'ingress' else '+'}",
                                 placements=places, kind="scatter")
            ch.validate_joint()
            return ch, (tuple(result_faces) if result_complete else None)

        ingress, ingress_faces = side("ingress")
        egress, egress_faces = side("egress")
        ingress_face = (_compose_result_faces(
            ingress, ingress_faces, cut, "ingress", f"{label} ingress: ")
            if ingress_faces is not None else None)
        egress_face = (_compose_result_faces(
            egress, egress_faces, cut, "egress", f"{label} egress: ")
            if egress_faces is not None else None)
        if ingress_face is not None or egress_face is not None:
            _letpair_face_sink[occ] = (ingress_face, egress_face)
        return SelectedBoundary(ingress=ingress,
                                egress=egress, origin=label,
                                authority=DERIVED)

    def _plusmap_align_plan(t, arts, k, parent_in, parent_out,
                            placement_fn=None, P_inv=None,
                            payload_base_override=None,
                            summ_in=None, summ_out=None, selector_bits=1):
        """Build the occurrence's plan, or FAIL CLOSED.

        Called for an in-scope CLOSED boundary -- equal registers, both sides
        sector-described, first-order -- on either the k<=1 or the Strategy A
        path. For such a boundary a plan is owed: if one cannot be built the
        parent cannot honour A_pre J^- = K^- / A_post K^+ = J^+, and returning
        None would silently emit the pre-repair circuit under a boundary that
        claims otherwise. So this raises instead.

        `placement_fn(sector, artifact_n)` returns that branch's
        `local_to_block` tuple, which is the single authority consumed by the
        lift, by the lifted ports and by the emitted commands.
        """
        n = parent_in.n_qubits
        tag_wires, payload_base = _plusmap_placement(n, k)
        if payload_base_override is not None:
            payload_base = payload_base_override
        pw_parent = n - k
        if placement_fn is None:
            def placement_fn(_sector, artifact_n, _pb=payload_base):
                return tuple(_pb + i for i in range(artifact_n))

        def _fail(why):
            raise UnsupportedFrame(
                f"PlusMap: cannot construct the occurrence align plan "
                f"({why}). The boundary is closed and sector-described, so a "
                f"plan is required; refusing to emit an unaligned circuit "
                f"under it. Failing closed before emission.")

        pls, pre, mid = [], [], []
        if summ_in is None:
            summ_in = [t.ty_left, t.ty_right]
        if summ_out is None:
            summ_out = [type_of(t.left)[1], type_of(t.right)[1]]
        if len(summ_in) != len(arts) or len(summ_out) != len(arts):
            _fail(f"{len(arts)} branch artifacts but {len(summ_in)} ingress / "
                  f"{len(summ_out)} egress summands")
        for tv, a in enumerate(arts):
            wi, wo = a.fin.n_qubits, a.fout.n_qubits
            l2b = placement_fn(tv, max(wi, wo))
            if l2b is None or any(wr >= n for wr in l2b):
                _fail(f"branch {tv} artifact width {max(wi, wo)} does not fit "
                      f"a {n}-qubit parent")
            Km = _lift_via_placement(a.fin.codes, tv, n, l2b[:wi],
                                     P_inv, pw_parent, selector_bits)
            Kp = _lift_via_placement(a.fout.codes, tv, n, l2b[:wo],
                                     P_inv, pw_parent, selector_bits)
            if Km is None or Kp is None:
                _fail(f"branch {tv} does not lift into the parent register")
            pls.append(BranchPlacement(
                index=tv, tag_value=tv, tag_wires=tag_wires,
                payload_base=payload_base, width=max(wi, wo),
                logical_in=summ_in[tv], logical_out=summ_out[tv],
                K_minus=Km, K_plus=Kp, local_to_block=l2b,
                ports_in=tuple(_lift_port(pt, l2b) for pt in a.fin.ports),
                ports_out=tuple(_lift_port(pt, l2b) for pt in a.fout.ports)))
            pre.extend(Km)
            mid.extend(Kp)

        if len(set(pre)) != len(pre):
            _fail("lifted ingress codes are not injective")
        if len(set(mid)) != len(mid):
            _fail("lifted egress codes are not injective")
        if len(pre) != len(parent_in.codes):
            _fail(f"lifted ingress has {len(pre)} codes but the parent "
                  f"boundary has {len(parent_in.codes)}")
        if len(mid) != len(parent_out.codes):
            _fail(f"lifted egress has {len(mid)} codes but the parent "
                  f"boundary has {len(parent_out.codes)}")
        try:
            # Code-only Align operands. No ports: a parent residual port must
            # not be copied onto a coordinate a branch has made live.
            F_pre = Frame(logical=parent_in.logical, n_qubits=n,
                          codes=tuple(pre), label="PlusMap F_pre")
            F_mid = Frame(logical=parent_out.logical, n_qubits=n,
                          codes=tuple(mid), label="PlusMap F_mid")
        except ValueError as e:
            _fail(str(e))
        return PlusMapAlignPlan(
            n_qubits=n, tag_wires=tag_wires, payload_base=payload_base,
            placements=tuple(pls), F_pre=F_pre, F_mid=F_mid,
            parent_in=parent_in, parent_out=parent_out)

    def _emit_frame_align(src, dst, offset, n, *, where):
        """One coherent whole-register Align. Identity and wire-permutation
        stay free; anything else is one exact permutation box."""
        nonlocal p
        if align_is_identity(src, dst):
            return 0
        wp = align_as_wire_permutation(src, dst)
        if wp is not None:
            step = embed_local_perm(WirePerm(len(wp), list(wp)), offset)
            p = compose(step, p)
            if explain:
                log.append(f"PlusMap {where}: wire permutation {wp}")
            return 0
        phys = [p.apply_new_to_old(offset + i) for i in range(n)]
        emit_align(circ, phys, src, dst)
        if explain:
            log.append(f"PlusMap {where}: {align_permutation(src, dst)} "
                       f"on wires {phys}")
        return 1

    def _emit_controlled_branch(ctrl_q, sub_cmds, wire_map_fn, anti=False,
                                extra_anti_qubits=None):
        """Emit each gate controlled on ctrl_q, with wires mapped by wire_map_fn.

        Args:
            ctrl_q: Physical qubit for primary control
            sub_cmds: Commands from the sub-circuit
            wire_map_fn: Function mapping sub-circuit wire index to physical qubit
            anti: If True, wrap with X gates for anti-control on ctrl_q
            extra_anti_qubits: Additional physical qubits to anti-control (for
                Strategy A asymmetric splits where the sub-circuit doesn't use
                all k-1 inner tag bits — the unused bits must be anti-controlled
                to restrict the wrapped operation to valid leaf positions only).
        """
        from pytket.circuit import QControlBox
        extras = extra_anti_qubits or []
        # X-flip all anti-controls (primary + extras) so the underlying multi-
        # control sees them as positive.
        if anti:
            circ.X(ctrl_q)
        for q in extras:
            circ.X(q)
        all_ctrls = [ctrl_q] + list(extras)
        n_ctrls = len(all_ctrls)
        for cmd in sub_cmds:
            phys_qubits = [wire_map_fn(q.index[0]) for q in cmd.qubits]
            ctrl_op = _CTRL_GATE_MAP.get(cmd.op.type)
            if ctrl_op is not None and n_ctrls == 1:
                circ.add_gate(ctrl_op, cmd.op.params, all_ctrls + phys_qubits)
            elif cmd.op.type in (OpType.CnX, OpType.CCX):
                # CnX/CCX: n-ary controlled X; prepend ALL extra controls.
                circ.add_gate(OpType.CnX, [], all_ctrls + phys_qubits)
            else:
                qcb = QControlBox(cmd.op, n_ctrls)
                circ.add_qcontrolbox(qcb, all_ctrls + phys_qubits)
        # X-unflip
        for q in extras:
            circ.X(q)
        if anti:
            circ.X(ctrl_q)

    def _go_body(t: Term, offset: int = 0, env: Env = None, *,
                 is_value: bool = False, parent_in=None, parent_out=None) -> None:
        """Compile term t at given wire offset with variable environment.

        Args:
            t: The term to compile
            offset: Wire offset for this term within the circuit
            env: Environment mapping variable names to (start, width) wire ranges
            is_value: If True, this term is being compiled as a function value
                (e.g. inside a Pair argument). Lam terms defer body compilation
                when is_value=True, and the body is compiled later at Apply time.
        """
        if env is None:
            env = {}
        nonlocal p, circ
        if isinstance(t, Id):
            if explain:
                log.append(f"Id (offset={offset})")
            return
        if isinstance(t, (Inverse, RepresentationScope)):
            occ = _cur_occ[0]
            if isinstance(t, RepresentationScope):
                lowered = Seq(t.forward, t.body, Inverse(t.forward))
            else:
                from compile.operation_rewrites import lower_inverse
                lowered = lower_inverse(t)
            take_adjoint = lowered is t
            if not take_adjoint and not (_requires_cutgraph(lowered)
                                         or _has_datatype_case_with_function_context(lowered)):
                child = go(lowered, offset, env, is_value=is_value)
                _frame_in_override[occ] = child.input_frame
                _frame_override[occ] = child.output_frame
                _placement_sink[occ] = child.ingress_wires
                _egress_sink[occ] = child.egress_wires
                return

            block_term = t.body if take_adjoint else lowered
            block = _local_block(block_term)
            placed_block = block.placed
            n_block = block.circuit.n_qubits
            if offset + n_block > len(p.new_to_old):
                raise UnsupportedFrame(f"{type(t).__name__} exceeds its selected carrier")
            operation_circuit = block.circuit
            operation_in, operation_out = block.input_frame, block.output_frame
            route = block.perm
            has_route = route != identity(n_block)
            if has_route:
                # The deferred frame presents the raw circuit's output.
                # Report the frame at the block's routed boundary.
                operation_out = apply_wire_perm(operation_out, route.new_to_old)

            wires = p.new_to_old[offset:offset + n_block]
            if take_adjoint:
                operation_circuit = block.circuit.dagger()
                operation_in, operation_out = operation_out, operation_in
                # (P U)^† = P^-1 (P U^† P^-1). Emit the dagger through the
                # inverse wire map and retain that map as the pending route.
                route = inverse(route)
                wires = [wires[wire] for wire in route.new_to_old]
            # Attach the complete typed block, including its phase.
            circ.add_circuit(operation_circuit, wires)
            if placed_block is not None and placed_block.complete(block.circuit):
                exchanges.attach(circ, placed_block, wires, take_adjoint)
            if has_route:
                p = compose(embed_local_perm(route, offset), p)
            _frame_in_override[occ] = operation_in
            _frame_override[occ] = operation_out
            return

        if isinstance(t, GlobalPhase):
            # Scalar z·I on ty: track via pytket's circuit.phase (in half-turns).
            # pytket's get_unitary() respects add_phase, so the scalar factor
            # appears correctly in the compiled unitary. When this term appears
            # inside a controlled context (as a branch of PlusMap / Case /
            # PhasedPlusMap), the enclosing branch-compile site is responsible
            # for reading the accumulated sub-circuit .phase and promoting it
            # to an exact-tag relative phase on the tag qubits.
            import math as _math
            circ.add_phase(t.theta / _math.pi)
            if explain:
                log.append(f"GlobalPhase(θ={t.theta:.4f}) at offset {offset}")
            return
        if isinstance(t, WireIdentity):
            # Wire-level identity between two types of equal width: emit no gates.
            if explain:
                log.append(f"WireIdentity (no gates, dom→cod type coercion)")
            return
        if isinstance(t, TagPerm):
            from compile.guarded_basis import emit_guarded_operation, sparse_tag_permutation_box
            from lang.types import width as type_width
            k = type_width(t.ty)
            if k == 0:
                return  # nothing to do for unit type
            tag_phys = [p.apply_new_to_old(offset + i) for i in range(k)]
            box = sparse_tag_permutation_box(t.perm, k)
            # A single word exchange has an exact guarded-flip synthesis.
            if (rewrite and len(box.get_permutation()) == 2
                    and emit_guarded_operation(circ, box, tag_phys, ())):
                if _rewrite_changes is not None:
                    _rewrite_changes.append(True)
            else:
                circ.add_toffolibox(box, tag_phys)
            if explain:
                log.append(f"TagPerm: k={k}, perm={t.perm}")
            return
        if isinstance(t, Seq):
            _hdl = _coherent_case_with_handles(t, env)
            if _hdl is not None:
                _fc_h = fragments[tuple(env[_hdl[1][_hdl[2][0]].name])]
                if len(_hdl[2]) == 1 and (_fc_h.port_targets
                                          or _fc_h.frag.iface_calls):
                    # a value owing deliveries or provider calls that both
                    # alternatives apply on one shared port is applied once,
                    # here (the shared-call schedule) -- an optimization of
                    # the general import below
                    try:
                        _emit_coherent_shared_call(t, offset, env, _hdl)
                        return
                    except UnsupportedFrame as _e:
                        if "named capability refusal" not in str(_e):
                            raise
                _emit_case_with_handles(t, offset, env, _hdl)
                return
            _coh = _coherent_case_with_interface(t)
            if _coh is not None:
                # one common call serving both alternatives is scheduled
                # once (an optimization); every other well-typed case is
                # lowered per alternative and joined by the block path. The
                # shared-call preconditions are checked before any emission.
                try:
                    _emit_coherent_shared_call(t, offset, env, _coh)
                except UnsupportedFrame as _e:
                    if "named capability refusal" not in str(_e):
                        raise
                    _emit_coherent_block_arms(t, offset, env, _coh)
                return
            cs_shape = _recognize_cs_shape(t)
            if cs_shape is not None:
                _execute_cs(
                    cs_shape, offset, env, parent_in, parent_out)
                return
            a_f = go(t.f, offset, env)
            # A composite's input boundary is its PRODUCER's, wherever that
            # arrived; the slot naming at Seq's own entry describes the stage
            # before the producer claimed anything.
            _placement_sink[_cur_occ[0]] = a_f.ingress_wires
            _sb_f0 = a_f.selected_boundary
            if (_sb_f0 is not None and getattr(_sb_f0, "origin", "")
                    in ("appcut:retained", "appcut:interface-delivery")
                    and a_f.input_frame is not None
                    and a_f.input_frame.n_qubits == len(a_f.ingress_wires)):
                # the producer recorded its REAL input (from its argument,
                # not the type-level slot), so the frame matches the placement
                _frame_in_override[_cur_occ[0]] = a_f.input_frame
            try:
                g_in, g_out = select_frames(t.g)
            except UnsupportedFrame:
                raise

            # Align at the splice, against the producer's EFFECTIVE output
            # frame from its returned artifact -- never a frame recomputed
            # from type_of.  A u_C^- = u_P^+ , so A carries CONSUMER codes
            # onto PRODUCER codes.
            prod_out, cons_in = a_f.output_frame, g_in
            # The consumer's OWN ingress width, before any common-ambient
            # widening below. That width is the cut: widening pads a frame
            # with spectators to make an Align expressible, and taking the
            # padded width would put the cut on the whole register.
            _cons_own = g_in
            _cons_own_w = g_in.n_qubits
            _prod_own = a_f.output_frame
            # Unequal registers need an explicitly selected common ambient
            # frame with typed residual ports -- Align never widens silently.
            # THIS is the step that knows why an extra coordinate exists, so
            # it is the step that records it: the cut selection below consumes
            # the certificate and never infers a common placement from one
            # wire set containing another.
            _cut_completion_reason = None
            if prod_out.n_qubits != cons_in.n_qubits:
                _amb = max(prod_out.n_qubits, cons_in.n_qubits)
                _cut_completion_reason = (
                    "the two premises meet at registers of "
                    f"{prod_out.n_qubits} and {cons_in.n_qubits} wires; the "
                    f"splice selects a common {_amb}-wire frame with typed "
                    f"splice_pad residual ports")
                _widened_side = ("producer" if prod_out.n_qubits < _amb
                                 else "consumer")
                _widened_from = min(prod_out.n_qubits, cons_in.n_qubits)
                if prod_out.n_qubits < _amb:
                    prod_out = with_spectators(prod_out, _amb,
                                               residual_name="splice_pad")
                if cons_in.n_qubits < _amb:
                    cons_in = with_spectators(cons_in, _amb,
                                              residual_name="splice_pad")
                    g_out = with_spectators(g_out, _amb,
                                            residual_name="splice_pad")
            _strict_identity_cut = align_is_identity(cons_in, prod_out)

            def _pick_cut():
                """THE cut, selected ONCE from the two recorded interfaces.

                Every kind of Seq cut -- identity, wire-permutation and
                code-permutation -- consumes this one selection: the same
                CutTransport reaches the physical lowering and the
                relational composition, so the gates and the metadata
                cannot describe different cuts. Nothing here derives a
                width from a frame's n_qubits, a slot, a bit pattern, or a
                restriction that happened to succeed.

                Returns (transport, wires, p_if, c_if, widened_frame).
                """
                _reg_w = len(p.new_to_old)
                _p_face = a_f.egress_face
                if _p_face is not None and not _p_face.whole_chart:
                    _p_if = InterfaceEmbedding(
                        ambient_width=_reg_w,
                        ordered_wires=tuple(_p_face.interface_wires),
                        local_codes=_p_face.alphabet,
                        frame_width=len(_p_face.interface_wires),
                        logical=(_p_face.logical
                                 if _p_face.logical is not None
                                 else a_f.output_frame.logical),
                        cut_id=a_f.cut_id,
                        origin_cut=_p_face.origin_cut,
                        polarity="egress")
                else:
                    _p_if = a_f.egress_interface
                if _p_if is None:
                    raise UnsupportedFrame(
                        f"Seq: the producer records no egress interface, so "
                        f"where its result meets this cut is unknown; it "
                        f"cannot be selected from the frame's shape")
                _c_if = interface_from_frame(
                    _cons_own,
                    _slot_wires(tuple(p.new_to_old), offset, _cons_own_w),
                    _reg_w, polarity="ingress",
                    where="Seq: the consumer's ingress ")
                if _p_if.ambient_width != _reg_w or \
                        _c_if.ambient_width != _reg_w:
                    raise UnsupportedFrame(
                        f"Seq: an interface record is over "
                        f"{_p_if.ambient_width}/{_c_if.ambient_width} wires "
                        f"but the register is {_reg_w}")
                # THE TWO ORDERED PLACEMENTS BIND THE CUT. If they already
                # describe the same typed cut, that IS the cut, and each
                # premise keeps its own order. If they differ, only the
                # splice's own recorded reconciliation may complete them onto
                # a common one -- a wire set containing another is a
                # coincidence, not a derivation, and comparing them as sets
                # would throw away the order the codes are written in.
                _pwires = tuple(_p_if.ordered_wires)
                _cwires = tuple(_c_if.ordered_wires)
                _completion = None
                if set(_pwires) == set(_cwires):
                    wires = list(_cwires)
                elif _cut_completion_reason is None:
                    raise UnsupportedFrame(
                        f"Seq: the producer leaves its result on {_pwires} "
                        f"and the consumer receives on {_cwires}. Those are "
                        f"different cuts, and no frame reconciliation "
                        f"recorded why they should be completed onto one; a "
                        f"containment between them is not a derivation.")
                else:
                    _common = list(_pwires) + list(remaining(_cwires, _pwires))
                    _completion = CutCompletion(
                        ordered_wires=tuple(_common), ambient_width=_reg_w,
                        producer_wires=_pwires, consumer_wires=_cwires,
                        widened=_widened_side, from_width=_widened_from,
                        to_width=len(_common),
                        reason=_cut_completion_reason,
                        cut_id=_cut_ids[_cur_occ[0]],
                        producer_logical=_p_if.logical,
                        consumer_logical=_c_if.logical,
                        residual_name="splice_pad")
                    _completion.check_against(
                        _p_if, _c_if, _cut_ids[_cur_occ[0]],
                        prod_out if _widened_side == "producer" else cons_in,
                        "Seq: ")
                    wires = list(_completion.ordered_wires)
                # Each premise is read at the width the CUT is, from its
                # own frame when that already matches and from the explicitly
                # padded one otherwise. Padding enumerates its spectators, so
                # a padded frame is only ever restricted at its own width.
                # A cut-width frame's codes are its own local expression; the
                # same wire set in two recorded orders is ONE cut, and any
                # ordering difference is already absorbed in the frames and
                # the running permutation, never re-derived here.
                def _at_cut(own, padded, nm):
                    for f in (own, padded):
                        if f.n_qubits in (len(wires), _reg_w):
                            return restrict_to_cut(f, wires, _reg_w, nm)
                    raise UnsupportedFrame(
                        f"{nm}spans {own.n_qubits}/{padded.n_qubits} wires, "
                        f"neither the cut's {len(wires)} nor the register's "
                        f"{_reg_w}")
                if _p_face is not None and not _p_face.whole_chart:
                    # Use the exact issued alphabet. Materializing it loses
                    # the factorization needed by the transport checks.
                    _pc = _p_if.local_codes
                    if not _pc or not valid_codes(_pc, len(wires)):
                        raise UnsupportedFrame(
                            "Seq: the producer's proper face has invalid codes")
                else:
                    _pc, _ = _at_cut(_prod_own, prod_out,
                                     "Seq: the producer's egress ")
                _cc, _ = _at_cut(_cons_own, cons_in,
                                 "Seq: the consumer's ingress ")
                _cut_in = Frame(logical=cons_in.logical,
                                n_qubits=len(wires), codes=_cc, label="cut^-")
                _cut_out = Frame(logical=prod_out.logical,
                                 n_qubits=len(wires), codes=_pc,
                                 label="cut^+")
                # THE transport, selected once. The physical lowering and
                # the composed boundary all consume this object, so the
                # gates and the metadata cannot describe different
                # permutations.
                _tr = make_cut_transport(_cut_in, _cut_out, wires, _reg_w,
                                         label=f"seq{_cur_occ[0]}",
                                         producer_wires=_pwires,
                                         consumer_wires=_cwires,
                                         completion=_completion)
                _tr.check_selected(_cc, _pc, "Seq: ")
                _wid = (None if _completion is None else
                        (prod_out if _widened_side == "producer"
                         else cons_in))
                return _tr, list(wires), _p_if, _c_if, _wid

            def _staged_consumer(tr):
                """G_C' = A G_C A^dagger, emitted chronologically as
                A^dagger ; G_C ; A -- STAGED, so a refused composition
                leaves the parent exactly as it was. Identity and
                wire-permutation transports emit nothing physical; the one
                staging discipline covers all three kinds."""
                nonlocal circ, exchanges
                outer = circ, exchanges
                circ = Circuit(circ.n_qubits)
                exchanges = PlacedExchanges(circ)
                try:
                    if tr is not None:
                        emit_align_transport(circ, tr, inverse=True)
                    _a = go(t.g, offset, env)
                    if tr is not None:
                        emit_align_transport(circ, tr, inverse=False)
                    return _a, exchanges
                finally:
                    circ, exchanges = outer

            if not _strict_identity_cut:
                wp = align_as_wire_permutation(cons_in, prod_out)
                if wp is not None:
                    # A pure wire permutation folds into the frames -- its
                    # physical lowering emits nothing -- but its BOUNDARY
                    # flows through the same transport + seq_cut authority
                    # as every other cut kind.
                    if g_out.n_qubits == len(wp):
                        _frame_override[_cur_occ[0]] = Frame(
                            logical=g_out.logical, n_qubits=g_out.n_qubits,
                            codes=permute_codes(g_out.codes, wp),
                            expr=FOpaque("transported through Align"),
                            label=f"{g_out.label}@aligned", ports=g_out.ports)
                    else:
                        _frame_override[_cur_occ[0]] = transported_frame(
                            build_align(cons_in, prod_out), g_out)
                    _cut_err = None
                    try:
                        _tr, wires, _p_if, _c_if, _wid = _pick_cut()
                    except UnsupportedFrame as _ce:
                        _tr = wires = _p_if = _c_if = _wid = None
                        _cut_err = str(_ce)
                    _a_g, _staged = _staged_consumer(_tr)
                    _seq_boundary(a_f, _a_g, False, "wire-permutation align",
                                  transport=_tr, cut_wires=wires,
                                  interfaces=(_p_if, _c_if, _wid),
                                  cut_error=_cut_err)
                    exchanges.append(circ, _staged)
                    return
                _tr, wires, _p_if, _c_if, _wid = _pick_cut()
                _reg_w = len(p.new_to_old)
                _a_g, _staged = _staged_consumer(_tr)
                # The effective output is A u_C^+ , where u_C^+ is what the
                # consumer ACTUALLY returned -- not the frame preselected
                # before it was compiled. An emitter may report a different
                # effective output (an open sum reports its Block, a Seq its
                # own transported one), and transporting the stale
                # preselection instead is a silent 5.66 leak.
                _eff_out = _a_g.output_frame
                # THE Seq's OWN records: its ingress is the producer's, its
                # egress is the consumer's returned effective interface
                # carried through the same transport the gates used.
                if _a_g.egress_interface is None:
                    raise UnsupportedFrame(
                        "Seq: the consumer records no egress interface, so "
                        "the composite's cannot be carried through the cut")
                if not set(_a_g.egress_interface.ordered_wires) <= set(wires):
                    raise UnsupportedFrame(
                        f"Seq: the consumer leaves its result on "
                        f"{tuple(_a_g.egress_interface.ordered_wires)}, which "
                        f"the cut {wires} does not cover")
                # Ingress from the producer's recorded placement; egress on
                # the cut, which is where the closing Align left the result.
                _interface_sink[_cur_occ[0]] = (
                    (tuple(_p_if.ordered_wires), _p_if),
                    (tuple(wires), _a_g.egress_interface))
                # A Seq leaves its result where its consumer left it. An
                # ambient frame legitimately spans the register while its
                # result occupies a narrower recorded slot; that is the same
                # situation an open sum is in, and the placement is what says
                # so.
                _egress_sink[_cur_occ[0]] = _a_g.egress_wires
                if _eff_out.n_qubits < len(wires):
                    # Explicitly padded to the cut, exactly as the ingress
                    # side was above -- never silently.
                    _eff_out = with_spectators(_eff_out, len(wires),
                                               residual_name="splice_pad")
                _frame_override[_cur_occ[0]] = _transport_frame(
                    _eff_out, _tr, _reg_w, "Seq: the consumer's egress ")
                _seq_boundary(a_f, _a_g, False, "a real Align",
                              transport=_tr, cut_wires=wires,
                              interfaces=(_p_if, _c_if, _wid))
                exchanges.append(circ, _staged)
                return
            # A STRICT IDENTITY CUT. The relay cases are tried first inside
            # _seq_boundary; when none applies, the composition runs through
            # the SAME transport + seq_cut authority as every other cut --
            # never a refusal, and never a silent frame default.
            _cut_err = None
            try:
                _tr, wires, _p_if, _c_if, _wid = _pick_cut()
            except UnsupportedFrame as _ce:
                _tr = wires = _p_if = _c_if = _wid = None
                _cut_err = str(_ce)
            _a_g, _staged = _staged_consumer(_tr)
            _seq_boundary(a_f, _a_g, True, "identity cut", transport=_tr,
                          cut_wires=wires, interfaces=(_p_if, _c_if, _wid),
                          cut_error=_cut_err)
            exchanges.append(circ, _staged)
            return

        # TenTerm: parallel composition with offset semantics (Phase 2)
        if isinstance(t, TenTerm):
            # Get the type of the left branch to compute right branch offset
            # Offset the right operand by the left operand's SELECTED
            # physical width -- including any residual wires it holds --
            # never by its judgment width, which would let one operand's
            # residual coordinates collide with the other's.
            _lf_in, _lf_out = select_frames(t.f)
            left_width = max(_lf_in.n_qubits, _lf_out.n_qubits)
            go(t.f, offset, env)
            go(t.g, offset + left_width, env)
            if explain:
                log.append(f"TenTerm left_width={left_width}")
            return

        if isinstance(t, TwistTen):
            local_step = twist_tensor_perm(t.a, t.b)
            step = embed_local_perm(local_step, offset)
            p = compose(step, p)
            if explain:
                log.append(f"TwistTen local={local_step.new_to_old} offset={offset} global={step.new_to_old}")
            return
        if isinstance(t, AssocTenL):
            local_step = assoc_tensor_L_perm(t.a, t.b, t.c)
            step = embed_local_perm(local_step, offset)
            p = compose(step, p)
            if explain:
                log.append(f"AssocTenL perm={step.new_to_old}")
            return
        if isinstance(t, AssocTenR):
            local_step = assoc_tensor_R_perm(t.a, t.b, t.c)
            step = embed_local_perm(local_step, offset)
            p = compose(step, p)
            if explain:
                log.append(f"AssocTenR perm={step.new_to_old}")
            return

        if isinstance(t, TwistPlus):
            tagged = twist_plus_perm(t.a, t.b)
            apply_tagged_perm(tagged, offset)
            if explain:
                log.append(f"TwistPlus perm={tagged.perm.new_to_old} flips={tagged.tag_flips}")
            return
        if isinstance(t, AssocPlusL):
            tagged = assoc_plus_L_perm(t.a, t.b, t.c)
            apply_tagged_perm(tagged, offset)
            if explain:
                log.append(f"AssocPlusL perm={tagged.perm.new_to_old} flips={tagged.tag_flips}")
            return
        if isinstance(t, AssocPlusR):
            tagged = assoc_plus_R_perm(t.a, t.b, t.c)
            apply_tagged_perm(tagged, offset)
            if explain:
                log.append(f"AssocPlusR perm={tagged.perm.new_to_old} flips={tagged.tag_flips}")
            return

        # Distributivity: now supported with tagged layout
        if isinstance(t, DistL):
            # Gate-free either way. At equal widths the canonical frames were
            # selected and the two layouts differ by a wire permutation, which
            # is contributed here and costs no gates. At unequal widths the
            # shared layout was selected: both readings are the same physical
            # layout, so nothing moves and any conversion a consumer needs
            # happens at the splice, via Align.
            if _distributor_canonical_frames(t) is not None:
                tagged = dist_L_perm(t.a, t.b, t.c)
                apply_tagged_perm(tagged, offset)
                if explain:
                    log.append(
                        f"DistL perm={tagged.perm.new_to_old} (identity)")
            elif explain:
                log.append("DistL: gate-free in the shared layout")
            return

        if isinstance(t, DistR):
            # Gate-free either way. At equal widths the canonical frames were
            # selected and the two layouts differ by a wire permutation, which
            # is contributed here and costs no gates. At unequal widths the
            # shared layout was selected: both readings are the same physical
            # layout, so nothing moves and any conversion a consumer needs
            # happens at the splice, via Align.
            if _distributor_canonical_frames(t) is not None:
                tagged = dist_R_perm(t.a, t.b, t.c)
                apply_tagged_perm(tagged, offset)
                if explain:
                    log.append(
                        f"DistR perm={tagged.perm.new_to_old} (tag moves to front)")
            elif explain:
                log.append("DistR: gate-free in the shared layout")
            return

        # Inverse distributivity: now supported with tagged layout
        if isinstance(t, UndistL):
            # Gate-free either way. At equal widths the canonical frames were
            # selected and the two layouts differ by a wire permutation, which
            # is contributed here and costs no gates. At unequal widths the
            # shared layout was selected: both readings are the same physical
            # layout, so nothing moves and any conversion a consumer needs
            # happens at the splice, via Align.
            if _distributor_canonical_frames(t) is not None:
                tagged = undist_L_perm(t.a, t.b, t.c)
                apply_tagged_perm(tagged, offset)
                if explain:
                    log.append(
                        f"UndistL perm={tagged.perm.new_to_old} (identity)")
            elif explain:
                log.append("UndistL: gate-free in the shared layout")
            return
        if isinstance(t, UndistR):
            # Gate-free either way. At equal widths the canonical frames were
            # selected and the two layouts differ by a wire permutation, which
            # is contributed here and costs no gates. At unequal widths the
            # shared layout was selected: both readings are the same physical
            # layout, so nothing moves and any conversion a consumer needs
            # happens at the splice, via Align.
            if _distributor_canonical_frames(t) is not None:
                tagged = undist_R_perm(t.a, t.b, t.c)
                apply_tagged_perm(tagged, offset)
                if explain:
                    log.append(
                        f"UndistR perm={tagged.perm.new_to_old} (identity)")
            elif explain:
                log.append("UndistR: gate-free in the shared layout")
            return

        # Frame-awareness for primitive gates: checked BEFORE any emission.
        _check_primitive_frame(t, parent_in)

        if isinstance(t, H):
            emit_H(t.i, offset); return
        if isinstance(t, S):
            emit_S(t.i, offset); return
        if isinstance(t, CX):
            emit_CX(t.i, t.j, offset); return

        # Phase 4C: Additional fixed gates
        if isinstance(t, X):
            emit_X(t.i, offset); return
        if isinstance(t, Y):
            emit_Y(t.i, offset); return
        if isinstance(t, Z):
            emit_Z(t.i, offset); return
        if isinstance(t, T):
            emit_T(t.i, offset); return
        if isinstance(t, Tdg):
            emit_Tdg(t.i, offset); return
        if isinstance(t, Sdg):
            emit_Sdg(t.i, offset); return
        if isinstance(t, CZ):
            emit_CZ(t.i, t.j, offset); return
        if isinstance(t, CCX):
            emit_CCX(t.i, t.j, t.k, offset); return

        if isinstance(t, _SwapRun):
            for control, i, j in t.steps:
                emit_CSWAP(control, i, j, offset)
            return
        if isinstance(t, CSWAP):
            emit_CSWAP(t.c, t.i, t.j, offset); return

        # Ctrl: inductive controlled combinator
        # Compiles Ctrl(f) : Bool ⊗ A → Bool ⊗ A
        # Uses built-in controlled gates when available, recurses otherwise
        if isinstance(t, Ctrl):
            # Control qubit is at offset, payload starts at offset+1
            ctrl_wire = offset
            payload_offset = offset + 1

            def compile_multi_ctrl(body: Term, ctrls: list, pay_off: int) -> None:
                """Recursively compile controlled body with multiple control wires.

                Args:
                    body: The term to control
                    ctrls: List of control wire positions (in order)
                    pay_off: Offset where payload wires start
                """
                n_ctrls = len(ctrls)

                # Single-controlled gates (built-in)
                if n_ctrls == 1:
                    ctrl = ctrls[0]
                    if isinstance(body, H):
                        emit_CH(ctrl, body.i + pay_off)
                        return
                    if isinstance(body, S):
                        emit_CS(ctrl, body.i + pay_off)
                        return
                    if isinstance(body, Sdg):
                        emit_CSdg(ctrl, body.i + pay_off)
                        return
                    if isinstance(body, X):
                        emit_CX(ctrl, body.i + pay_off)
                        return
                    if isinstance(body, Z):
                        emit_CZ(ctrl, body.i + pay_off)
                        return
                    if isinstance(body, Rz):
                        emit_CRz(body.theta, ctrl, body.i + pay_off)
                        return
                    if isinstance(body, CX):
                        emit_CCX(ctrl, body.i + pay_off, body.j + pay_off)
                        return
                    # Ctrl(TwistTen) on Q ⊗ Q = CSWAP
                    if isinstance(body, TwistTen):
                        from lang.types import Q as QTy
                        if isinstance(body.a, QTy) and isinstance(body.b, QTy):
                            emit_CSWAP(ctrl, pay_off, pay_off + 1)
                            return
                        else:
                            w_a = width(body.a)
                            w_b = width(body.b)
                            for i in range(min(w_a, w_b)):
                                emit_CSWAP(ctrl, pay_off + i, pay_off + w_a + i)
                            return

                # Doubly-controlled gates (built-in)
                if n_ctrls == 2:
                    c0, c1 = ctrls[0], ctrls[1]
                    if isinstance(body, X):
                        # CCX = Toffoli
                        emit_CCX(c0, c1, body.i + pay_off)
                        return

                # Structural: identity (any number of controls)
                if isinstance(body, Id):
                    return

                # Inductive: Ctrl(Seq(f, g)) = Ctrl(f); Ctrl(g)
                if isinstance(body, Seq):
                    compile_multi_ctrl(body.f, ctrls, pay_off)
                    compile_multi_ctrl(body.g, ctrls, pay_off)
                    return

                # Inductive: Ctrl(TenTerm(f, g)) = Ctrl(f) ⊗ Ctrl(g) with shared controls
                if isinstance(body, TenTerm):
                    left_dom, _ = type_of(body.f)
                    left_width = width(left_dom)
                    compile_multi_ctrl(body.f, ctrls, pay_off)
                    compile_multi_ctrl(body.g, ctrls, pay_off + left_width)
                    return

                # Inductive: Ctrl(Ctrl(f)) adds another control
                # Layout: [c_outer | c_inner | A]
                # When body is Ctrl(inner), we add its control to our list
                if isinstance(body, Ctrl):
                    inner_ctrl = pay_off  # Inner control is first wire of payload
                    inner_pay_off = pay_off + 1  # Inner payload starts after inner control
                    compile_multi_ctrl(body.body, ctrls + [inner_ctrl], inner_pay_off)
                    return

                # Fallback: primitive gates with n >= 2 controls via QControlBox
                def _prim_to_qcontrolbox(body, n_ctrls, ctrls, pay_off):
                    """Try to emit a primitive gate with n controls using QControlBox.
                    Returns True if handled, False otherwise."""
                    from pytket.circuit import QControlBox, Op
                    # Map term types to (OpType, params, target_wires)
                    if isinstance(body, H):
                        base_op = Op.create(OpType.H)
                        targets = [body.i]
                    elif isinstance(body, S):
                        base_op = Op.create(OpType.S)
                        targets = [body.i]
                    elif isinstance(body, Sdg):
                        base_op = Op.create(OpType.Sdg)
                        targets = [body.i]
                    elif isinstance(body, X):
                        base_op = Op.create(OpType.X)
                        targets = [body.i]
                    elif isinstance(body, Y):
                        base_op = Op.create(OpType.Y)
                        targets = [body.i]
                    elif isinstance(body, Z):
                        base_op = Op.create(OpType.Z)
                        targets = [body.i]
                    elif isinstance(body, T):
                        base_op = Op.create(OpType.T)
                        targets = [body.i]
                    elif isinstance(body, Tdg):
                        base_op = Op.create(OpType.Tdg)
                        targets = [body.i]
                    elif isinstance(body, Rz):
                        base_op = Op.create(OpType.Rz, [body.theta])
                        targets = [body.i]
                    elif isinstance(body, Rx):
                        base_op = Op.create(OpType.Rx, [body.theta])
                        targets = [body.i]
                    elif isinstance(body, Ry):
                        base_op = Op.create(OpType.Ry, [body.theta])
                        targets = [body.i]
                    elif isinstance(body, CX):
                        base_op = Op.create(OpType.CX)
                        targets = [body.i, body.j]
                    else:
                        return False
                    qcb = QControlBox(base_op, n_ctrls)
                    phys_targets = [p.apply_new_to_old(t + pay_off) for t in targets]
                    ctrl_phys = [p.apply_new_to_old(c) for c in ctrls]
                    circ.add_qcontrolbox(qcb, ctrl_phys + phys_targets)
                    return True

                if _prim_to_qcontrolbox(body, n_ctrls, ctrls, pay_off):
                    return

                # General fallback: compile any body to a sub-circuit
                # and control each gate (no decomposition needed).
                from pytket.circuit import QControlBox
                sub_cmds, _ctrl_phase_ht = _compile_branch(
                    body, scope=_branch_scope())
                # The body's scalar becomes a phase conditional on all
                # controls firing (tag value all-ones).
                _discharge_branch_phase(
                    circ, [p.apply_new_to_old(c) for c in ctrls],
                    [(1 << n_ctrls) - 1], _ctrl_phase_ht)
                for cmd in sub_cmds:
                    phys_qubits = [p.apply_new_to_old(q.index[0] + pay_off)
                                   for q in cmd.qubits]
                    ctrl_phys = [p.apply_new_to_old(c) for c in ctrls]
                    ctrl_op = _CTRL_GATE_MAP.get(cmd.op.type) if n_ctrls == 1 else None
                    if ctrl_op is not None:
                        circ.add_gate(ctrl_op, cmd.op.params,
                                      ctrl_phys + phys_qubits)
                    elif cmd.op.type in (OpType.CnX, OpType.CCX):
                        # CnX/CCX: n-ary controlled X; prepend more controls
                        circ.add_gate(OpType.CnX, [],
                                      ctrl_phys + phys_qubits)
                    else:
                        qcb = QControlBox(cmd.op, n_ctrls)
                        circ.add_qcontrolbox(qcb, ctrl_phys + phys_qubits)
                return

            compile_multi_ctrl(t.body, [ctrl_wire], payload_offset)
            if explain:
                log.append(f"Ctrl: compiled with control at {ctrl_wire}, payload at {payload_offset}")
            return

        # Phase 4C: Parameterized gates
        if isinstance(t, Rz):
            emit_Rz(t.theta, t.i, offset); return
        if isinstance(t, Rx):
            emit_Rx(t.theta, t.i, offset); return
        if isinstance(t, Ry):
            emit_Ry(t.theta, t.i, offset); return
        if isinstance(t, Phase):
            emit_Phase(t.phi, t.i, offset); return
        if isinstance(t, CRz):
            emit_CRz(t.theta, t.i, t.j, offset); return

        # Controlled single-qubit gates
        if isinstance(t, CH):
            emit_CH(t.i, t.j, offset); return
        if isinstance(t, CS):
            emit_CS(t.i, t.j, offset); return
        if isinstance(t, CSdg):
            emit_CSdg(t.i, t.j, offset); return

        # Exponentials of structural involutions
        if isinstance(t, ExpSwap):
            emit_ExpSwap(t.theta, t.i, t.j, offset); return

        if isinstance(t, ExpInvolution):
            # Small carriers validate the realized generator numerically.
            # Wider carriers use the structural certificate.
            import numpy as np
            import math as _math

            body_w = width(type_of(t.body)[0])
            if body_w > 3:
                from compile.structural_exponential import emit_structural_exponential

                wires = tuple(p.apply_new_to_old(offset + i) for i in range(body_w))
                if not emit_structural_exponential(circ, t.body, wires, t.theta / _math.pi):
                    raise NotImplementedError(
                        "Wide ExpInvolution requires a certified structural involution")
                if explain:
                    log.append(f"ExpInvolution theta={t.theta} body_w={body_w} via structural spectrum")
                return

            body = compile(t.body)
            body_circuit = body.circuit
            U = logical_matrix(body_circuit, body.perm)
            body_n = U.shape[0]
            body_w = int(_math.log2(body_n))

            # Verify involution: U² ≈ I
            UU = U @ U
            if not np.allclose(UU, np.eye(body_n), atol=1e-9):
                raise TypeCheckError(
                    f"ExpInvolution body must be an involution (U²=I), "
                    f"but U² deviates from I by {np.max(np.abs(UU - np.eye(body_n))):.2e}"
                )

            # If U ≈ I then exp(iθ·I) = e^{iθ}·I, a SCALAR z·I. Invariant P:
            # scalars are unobservable standing alone but fully observable
            # inside a branch, so this must be recorded, not discarded. The
            # enclosing controlled-emission site promotes it to an exact-tag
            # conditional phase.
            if np.allclose(U, np.eye(body_n), atol=1e-9):
                circ.add_phase(t.theta / _math.pi)
                if explain:
                    log.append(f"ExpInvolution theta={t.theta} body=I "
                               f"-> scalar recorded as global phase")
                return

            if not 1 <= body_w <= 3:
                raise TypeCheckError("ExpInvolution body outgrew its certified carrier")
            phys_wires = [p.apply_new_to_old(i + offset) for i in range(body_w)]

            if abs(t.theta) == _math.pi / 2 and all(
                src == dst for src, dst in body_circuit.implicit_qubit_permutation().items()
            ):
                # exp(±iπP/2) = ±iP. Keep the placed generator visible to
                # enclosing control, and carry its phase beside the ±i.
                local = body_circuit
                trailing = body.perm
                phase = t.theta / _math.pi
                synthesis = "phase times generator"
            else:
                from pytket.circuit import Unitary1qBox, Unitary2qBox, Unitary3qBox

                cosine, sine = _math.cos(t.theta), _math.sin(t.theta)
                M = cosine * np.eye(body_n) + 1j * sine * U
                box_type = (Unitary1qBox, Unitary2qBox, Unitary3qBox)[body_w - 1]
                box = box_type(M)
                # Use the same angle reduction as the dense matrix even
                # when dividing a large unreduced angle would lose turns.
                angle = _math.atan2(sine, cosine) / _math.pi
                local = _small_structural_exponential(t.body, U, angle, box)
                trailing = identity(body_w)
                phase = 0.0
                synthesis = "structural spectrum"

            if local is None:
                circ.add_gate(box, phys_wires)
                synthesis = "direct unitary synthesis"
            else:
                for cmd in local.get_commands():
                    circ.add_gate(cmd.op, [phys_wires[q.index[0]] for q in cmd.qubits])
                if trailing != identity(body_w):
                    p = compose(embed_local_perm(trailing, offset), p)
                circ.add_phase(local.phase + phase)
            if explain:
                log.append(f"ExpInvolution theta={t.theta} body_w={body_w} via {synthesis}")
            return

        # Qubit encoding isomorphism: Q ↔ I + I
        if isinstance(t, EncodeQubit):
            # encode : Q → I + I
            # Circuit: CX[0,1]; X[0]
            # Wire 0 is input Q, wire 1 is ancilla (assumed |0⟩)
            # Output: wire 0 = t₀, wire 1 = t₁ of I+I
            emit_CX(0, 1, offset)
            emit_X(0, offset)
            if explain:
                log.append(f"EncodeQubit: CX(0,1); X(0) at offset {offset}")
            return

        if isinstance(t, DecodeQubit):
            # decode : I + I → Q
            # Circuit: X[0]; CX[0,1]
            # Input: wires 0,1 are I+I (t₀, t₁)
            # Output: wire 0 is Q, wire 1 is ancilla (returned to |0⟩)
            emit_X(0, offset)
            emit_CX(0, 1, offset)
            if explain:
                log.append(f"DecodeQubit: X(0); CX(0,1) at offset {offset}")
            return

        # Case/copairing: redirect to PlusMap (identical semantics and fields)
        if isinstance(t, Case):
            _pm = PlusMap(t.ty_left, t.ty_right, t.left, t.right)
            _payload_binders[id(_pm)] = _payload_binders.get(id(t), ())
            go(_pm, offset, env)
            return

        # CaseExpr: pure syntactic sugar — desugar to Seq(scrut, Case(...))
        if isinstance(t, CaseExpr):
            _case = Case(t.ty_x, t.ty_y, t.left, t.right)
            # The pattern BINDS these names to the payload. Recorded here so
            # the desugared PlusMap can tell a bound payload variable from a
            # genuinely unresolved one.
            _payload_binders[id(_case)] = (t.x, t.y)
            desugared = Seq(t.scrut, _case)
            go(desugared, offset, env)
            if explain:
                log.append(f"CaseExpr: desugared to Seq(scrut, Case({t.ty_x}, {t.ty_y}, ...))")
            return

        # PlusMap (⊕-Map): f ⊕ g : (A + B) → (C + D)
        # Bifunctorial action on sums. Same anti-control pattern as Case.
        #
        # For nested sums, auto-flatten to NPlusMap (preferred n-ary path).
        # Falls back to Strategy A (tag perm sandwich) for opaque branches
        # that can't be decomposed (e.g., from the elaborate pipeline).
        #
        # Wire layout: [tag₀ | tag₁ | ... | tag_{k-1} | payload]
        if isinstance(t, PlusMap):
            from lang.types import Plus, flatten_plus, tag_width as tw_fn, payload_width
            import math

            # Compute structure of the sum type
            n_left = len(flatten_plus(t.ty_left)) if isinstance(t.ty_left, Plus) else 1
            n_right = len(flatten_plus(t.ty_right)) if isinstance(t.ty_right, Plus) else 1
            n_sum = n_left + n_right
            k = math.ceil(math.log2(n_sum)) if n_sum > 1 else 0

            # Compute branch widths
            left_dom, _ = type_of(t.left)
            left_w = width(left_dom)
            right_dom, _ = type_of(t.right)
            right_w = width(right_dom)

            # Check for open branches (free variables widen domain beyond declared type).
            # For value-style branches (apply_f_branch pattern), the type_of'd dom
            # already includes the free var context, so left_w - payload_w gives ctx.
            # For morphism-style branches (Seq, etc.), the dom is the morphism's
            # declared input only — free vars don't appear there. Use the explicit
            # free-var width sum (filtered by env membership, to avoid counting
            # CaseExpr/PlusMap payload-bound vars that aren't in env) so both cases work.
            payload_left_w = width(t.ty_left)
            payload_right_w = width(t.ty_right)
            fv_left_w = sum(width(ty_fv) for n, ty_fv in _ordered_free_vars(t.left) if n in env)
            fv_right_w = sum(width(ty_fv) for n, ty_fv in _ordered_free_vars(t.right) if n in env)
            ctx_left_w = max(left_w - payload_left_w, fv_left_w)
            ctx_right_w = max(right_w - payload_right_w, fv_right_w)


            # An UNRESOLVED free variable is not an open branch: nothing in
            # the enclosing environment supplies its context, so there is no
            # binding to own, place or complete against. Decided HERE, before
            # any branch is prepared and before the circuit is touched, and
            # named -- the NPlusMap path has always done this, and the binary
            # path silently compiled with no context port at all.
            _pm_bound = set(_payload_binders.get(id(t), ()))
            _pm_unresolved = []
            for _side_nm, _br in (("left", t.left), ("right", t.right)):
                for _nm, _ in _ordered_free_vars(_br):
                    if _nm in _pm_bound:
                        continue          # bound to this sum's own payload
                    if not (env and _nm in env):
                        _pm_unresolved.append((_side_nm, _nm))
            if _pm_unresolved:
                raise UnsupportedFrame(
                    f"PlusMap: unresolved free variable(s) "
                    f"{[f'{b}:{n}' for b, n in _pm_unresolved]} are not bound "
                    f"in the enclosing environment, so their context is "
                    f"unresolved and no binding can be completed against. "
                    f"Failing closed before emission.")

            # FAIL CLOSED FIRST. When the parent's ingress and egress
            # embeddings differ, the branch result has to be carried between
            # them. On the open path the register also carries context wires
            # the parent frame does not describe, so that carry cannot be
            # placed. Decide it HERE -- before any branch is compiled, any
            # controlled command or phase is emitted, and before delegating to
            # the flattened NPlusMap. Raising later would leave a partial
            # circuit behind.
            if ctx_left_w > 0 or ctx_right_w > 0:
                _pf_in, _pf_out = select_frames(t)
                # Only judge a boundary that is genuinely a SUM boundary.
                # Sectors are recorded exactly when the summands tile the
                # frame; when they do not -- an Arrow summand encodes as a
                # wire bundle, so its "dimension" is the whole register -- the
                # two sides are not comparable as ingress/egress and the
                # pre-existing path is left alone. The specific wire-conflict
                # guard downstream still applies there.
                # TEMPORARY CONTAINMENT -- not a statement about the source.
                # This does NOT claim the source language has higher-order
                # sums. It says only that WITHOUT context provenance this
                # emitter cannot tell a genuine sum-boundary width mismatch
                # from the artifact of an Arrow-carrying context, and the
                # downstream wire-conflict guard gives the more specific
                # diagnostic for the cases that matter today. Remove this
                # scoping once context provenance exists (the F2 seam); it is
                # a containment, not an invariant.
                _d_par, _c_par = type_of(t)
                _is_sum_boundary = (bool(_pf_in.sectors) and bool(_pf_out.sectors)
                                    and _first_order(_d_par)
                                    and _first_order(_c_par))
                if _is_sum_boundary and (_pf_in.n_qubits != _pf_out.n_qubits
                                         or _pf_in.dim != _pf_out.dim):
                    raise UnsupportedFrame(
                        f"PlusMap (open branches): the parent ingress and "
                        f"egress are not even comparable "
                        f"({_pf_in.n_qubits} qubits / dim {_pf_in.dim} versus "
                        f"{_pf_out.n_qubits} qubits / dim {_pf_out.dim}), so "
                        f"no carry between them exists and the branches are "
                        f"open. Failing closed before emission.")
                if _is_sum_boundary and not align_is_identity(_pf_in, _pf_out):
                    raise UnsupportedFrame(
                        f"PlusMap (open branches): the parent ingress "
                        f"{tuple(_pf_in.codes)} and egress "
                        f"{tuple(_pf_out.codes)} embeddings differ, so the "
                        f"branch result must be carried between them, but the "
                        f"branches are open and the carry cannot be placed "
                        f"against context wires the parent frame does not "
                        f"describe. Failing closed before emission.")

            # Auto-flatten nested PlusMap to NPlusMap when possible
            if isinstance(t.ty_left, Plus) or isinstance(t.ty_right, Plus):
                flat = _try_flatten_plusmap(t)
                if flat is not None:
                    # Delegate to NPlusMap compilation
                    go(flat, offset, env)
                    return
                # Fall through to Strategy A for opaque branches

            if ctx_left_w > 0 or ctx_right_w > 0:
                # Prepared-artifact planning happens below, after every
                # alternative has been prepared exactly once. The frames and
                # free-variable list are gathered here.
                _fv_all = [(nm, ty_) for nm, ty_ in
                           (_ordered_free_vars(t.left)
                            + _ordered_free_vars(t.right))]
                _seen_nm = set()
                _fv_uniq = [x for x in _fv_all
                            if not (x[0] in _seen_nm or _seen_nm.add(x[0]))]
                _pi, _po = select_frames(t)
                # Open branches: compile with parent env for free variable routing
                tag_phys = p.apply_new_to_old(offset)
                payload_base = offset + max(k, 1)

                # PREPARE every alternative exactly once, BEFORE planning
                # or emitting. All of them are prepared even if legacy
                # emission later fails on an earlier branch, because the
                # planner needs the complete occurrence.
                #
                # The occurrence's Block coordinates are selected ONCE, in the
                # register the compiler actually allocated -- not in a width
                # re-derived from the parent frames -- so each branch's
                # local-to-register map can be RECORDED here rather than
                # rebuilt later from chart geometry.
                _ub_scope = _prov.fork()
                _ub_bindings = _typed_bindings(_fv_uniq, _ub_scope, env)
                _ub_layout = None
                if _ub_bindings:
                    _ub_layout = use_block_layout(
                        _ub_bindings,
                        max(_pi.n_qubits, _po.n_qubits), max(k, 1),
                        len(p.new_to_old))
                _prepared, _pm_param_owners, _pm_roots = [], [], {}
                for _bidx, (branch, pw, ctx_w, anti, st) in enumerate([
                    (t.left, payload_left_w, ctx_left_w, True, t.ty_left),
                    (t.right, payload_right_w, ctx_right_w, False, t.ty_right),
                ]):
                    if pw + ctx_w == 0:
                        _prepared.append(None)
                        continue
                    _used, _views, _transport = (), {}, ()
                    if ctx_w > 0:
                        fv = _ordered_free_vars(branch)
                        sub_env = {}
                        ctx_pos = pw
                        for name, ty_fv in fv:
                            w_fv = width(ty_fv)
                            sub_env[name] = list(range(ctx_pos, ctx_pos + w_fv))
                            ctx_pos += w_fv
                        # Recorded ONCE, here: which owned resources this
                        # branch actually binds.
                        _used = _typed_bindings(fv, _ub_scope, env)
                        # THE HANDOFF, through the same shared localiser the
                        # n-ary adapter uses. Without it this compilation
                        # would mint its own owner for a resource it was
                        # HANDED, and the branch's copy would be a different
                        # resource that merely has the same type on the same
                        # wires.
                        _local_pre = ()
                        if _ub_layout is not None:
                            _local_pre = tuple(
                                _ub_layout.workspace_wires[:pw]) + tuple(
                                    w for b in _used for w in b.wires)
                            _views, _transport = localize_bindings(
                                _used, sub_env, _local_pre,
                                f"PlusMap open branch {_bidx}: ")
                        branch_to_compile = branch
                        if deferred_fns:
                            for name, ty_fv in fv:
                                if name in env:
                                    key = tuple(env[name])
                                    if key in deferred_fns:
                                        branch_to_compile = _substitute(
                                            branch_to_compile, name,
                                            deferred_fns[key])
                            branch_to_compile = _normalize(branch_to_compile)
                        # THE DERIVATION SITE. This adapter is what puts a
                        # live summand payload in the branch's slot, so it is
                        # what states that -- from the selected summand type
                        # and the workspace placement it just chose, never
                        # from the branch term or any geometry.
                        _bp = BranchParameter(
                            logical=st, owner_id=_ub_scope.fork().owner(),
                            intro_cut=_ub_scope.cut(),
                            cut_id=_ub_scope.cut(),
                            codes=tuple(canonical_frame(st).codes),
                            ingress_placement=tuple(range(pw)),
                            register_width=pw + ctx_w)
                        # THE BRANCH'S EXTERNAL ROOTS, issued BEFORE it is
                        # compiled and handed down, so every port minted
                        # inside records its link to one of them at mint
                        # time. Without this the adapter would know only
                        # "payload root" and "binding f" while the finished
                        # factors carried unrelated internal Apply
                        # identities, and the split would have to be invented
                        # after the fact.
                        _roots_in = _roots.get(("payload", "ingress")) \
                            or _prov.fork().owner()
                        _roots_out = _roots.get(("payload", "egress")) \
                            or _prov.fork().owner()
                        _branch_roots = {("payload", "ingress"): _roots_in,
                                         ("payload", "egress"): _roots_out}
                        _branch_roots.update(
                            {k: v for k, v in _roots.items()
                             if k[0] == "fibre"})
                        for _b in _used:
                            _branch_roots[("fibre", _b.owner_id)] = _b.owner_id
                        _art = _compile_branch_artifact(
                            branch_to_compile, env=sub_env,
                            scope=_branch_scope(), parameter=_bp,
                            typed_env=_views, port_roots=_branch_roots)
                        _pm_roots[_bidx] = _branch_projections(
                            _art, _branch_roots, _roots_in, _roots_out,
                            tuple(b.owner_id for b in _used), _bidx)
                        _pm_param_owners.append(_bp.owner_id)
                        ctx_parent_phys = []
                        for name, ty_fv in fv:
                            if name in env:
                                ctx_parent_phys.extend(env[name])
                    else:
                        # ctx_w == 0 means no free variable of this branch is
                        # bound in env, so it uses nothing. Recorded, not
                        # rediscovered by a second scan.
                        # A CONTEXT-FREE branch still presents a main
                        # occurrence, so it gets its own issued payload root.
                        # "No context" is not "no payload".
                        _roots_in = _roots.get(("payload", "ingress")) \
                            or _prov.fork().owner()
                        _roots_out = _roots.get(("payload", "egress")) \
                            or _prov.fork().owner()
                        _branch_roots = {("payload", "ingress"): _roots_in,
                                         ("payload", "egress"): _roots_out}
                        _branch_roots.update(
                            {k: v for k, v in _roots.items()
                             if k[0] == "fibre"})
                        _art = _compile_branch_artifact(
                            branch, scope=_branch_scope(),
                            port_roots=_branch_roots)
                        _pm_roots[_bidx] = _branch_projections(
                            _art, _branch_roots, _roots_in, _roots_out,
                            (), _bidx)
                        ctx_parent_phys = []
                    _local = ()
                    if _ub_layout is not None:
                        _local = tuple(_ub_layout.workspace_wires[:pw]) + tuple(
                            w for b in _used for w in b.wires)
                    _prepared.append((_art, pw, ctx_w, anti,
                                      list(ctx_parent_phys), _used, _local,
                                      _transport))

                _bins = tuple(
                    BranchInputs(index=_i, artifact=_pr[0],
                                 uses=tuple(b.owner_id for b in _pr[5]),
                                 bindings=tuple(_pr[5]),
                                 local_to_ambient=_pr[6],
                                 transport=_pr[7],
                                 projections=_pm_roots.get(_i))
                    for _i, _pr in enumerate(_prepared) if _pr is not None)

                # COMPLETE each alternative against the context it does NOT
                # use, then Block the results. Once prepared Part-I roots are
                # present this is OWED: it is not wrapped in a swallowing
                # handler, so a malformed plan fails here, before any legacy
                # emission, with the parent circuit untouched.
                _ublock = (None if _ub_layout is None
                           else _plan_use_block_from(_bins, _ub_bindings,
                                                     _ub_layout))
                if _ublock is not None:
                    # THE authoritative placement for this occurrence -- the
                    # only one. The audit list holds the same object, not a
                    # second record.
                    _placement_plans[_cur_occ[0]] = _ublock
                    _USE_BLOCK_OBSERVED.append(_ublock)

                if _ublock is not None:
                    # PLAN-AUTHORITATIVE EMISSION. The completed blocks are
                    # emitted directly from the plan: no Align, no A_pre or
                    # A_post, no payload_base or ctx_parent_phys arithmetic,
                    # and no second pass over the branches. Every block is
                    # validated before the parent gains a command.
                    #
                    # Including that the Block's resources ARE this
                    # occurrence's resources: the carried ones by their
                    # factors, the ones a branch CONSUMED by their recorded
                    # handoffs. Ordered-code agreement is about the basis and
                    # says nothing about identity.
                    check_block_resource_identity(
                        _ublock, _ub_bindings, tuple(_pm_param_owners),
                        "PlusMap open: ")
                    _emit_open_use_block(circ, _ublock)
                    # The occurrence's boundary IS the Block. Without this the
                    # successful artifact would keep the obsolete
                    # frame-default 16/4 boundary and would not compose.
                    # The occurrence's boundary IS the Block. Without this
                    # the successful artifact would keep the obsolete
                    # frame-default boundary and would not compose.
                    #
                    # It is exposed as ONE aggregate factor over the Block's
                    # own direct-sum alphabet, so it carries a genuine
                    # one-factor scatter route and the ordinary TenPack and
                    # Splice can consume it. The sectors are NOT split into
                    # product factors: a direct sum is not a tensor product.
                    _bdesc = BlockDescriptor(
                        cut_id=_cut_ids[_cur_occ[0]],
                        branch_cuts=tuple(b.artifact.cut_id
                                          for b in _ublock.branches),
                        tag_values=tuple(b.tag_value
                                         for b in _ublock.branches),
                        uses=tuple(tuple(b.uses) for b in _ublock.branches),
                        inactive=tuple(tuple(x.owner_id for x in b.inactive)
                                       for b in _ublock.branches),
                        block_dims=tuple(b.dim for b in _ublock.branches),
                        tag_wires=tuple(_ublock.tag_wires),
                        block_to_ambient=tuple(_ublock.block_to_ambient),
                        block_width=_ublock.block_width,
                        ambient_width=_ublock.ambient_width)
                    _bdesc.check_against(_ublock)
                    # Introduced HERE: the Block occurrence's per-polarity
                    # root comes from the handed-down record via `_link`,
                    # exactly as on the n-ary path; outside a branch there
                    # is none and the aggregate factor stays unlinked.
                    _pm_in = aggregate_block_chart(
                        _ublock, "ingress", _bdesc,
                        root=_link(_cut_ids[_cur_occ[0]], "ingress"))
                    _pm_out = aggregate_block_chart(
                        _ublock, "egress", _bdesc,
                        root=_link(_cut_ids[_cur_occ[0]], "egress"))
                    _boundary_sink[_cur_occ[0]] = SelectedBoundary(
                        ingress=_pm_in, egress=_pm_out,
                        origin="plusmap:use-block", authority=DERIVED)
                    # THE OPEN BINARY SUM'S MAIN INTERFACE, recorded here
                    # where its plan is built, independently per polarity.
                    # The layout gives the PLACEMENT; the label alphabet is
                    # whatever the plan's own parent rows present, which is
                    # why no canonical frame appears.
                    _pm_main = tuple(_ub_layout.tag_wires) + tuple(
                        _ub_layout.workspace_wires)
                    _pm_b2a = tuple(_ublock.block_to_ambient)
                    _pm_ib = locate(_pm_b2a, _pm_main)
                    _pm_cut = _cut_ids[_cur_occ[0]]
                    _placement_sink[_cur_occ[0]] = _pm_main
                    _egress_sink[_cur_occ[0]] = _pm_main
                    _interface_sink[_cur_occ[0]] = ((_pm_main, None),
                                                    (_pm_main, None))
                    # THE ANTECEDENT ALPHABETS. The formerly-PENDING gap is
                    # closed by the branch projections: each branch's
                    # completed per-polarity projection expresses its
                    # SELECTED interface on the cut coordinates through its
                    # own recorded schedule -- no parent frame in local
                    # space needs relating, and no row image is taken. The
                    # antecedent is their tagged concatenation in summand
                    # order, and the face's rows are validated against it
                    # through the SAME shared rule the n-ary path uses.
                    _pm_ante_in = antecedent_main_alphabet(
                        _ublock, _pm_main, "ingress", "PlusMap open: ")
                    _pm_ante_out = antecedent_main_alphabet(
                        _ublock, _pm_main, "egress", "PlusMap open: ")
                    _face_sink[_cur_occ[0]] = (
                        _issue_block_face(_pm_in, _ublock, _pm_ante_in,
                                          _pm_ib, _pm_main, _pm_cut,
                                          "ingress"),
                        _issue_block_face(_pm_out, _ublock, _pm_ante_out,
                                          _pm_ib, _pm_main, _pm_cut,
                                          "egress"))
                    if explain:
                        log.append(
                            f"PlusMap open: emitted {len(_ublock.branches)} "
                            f"completed blocks, parent dim "
                            f"{_ublock.ingress.dim}")
                    return

                # EMIT from the SAME artifacts. No branch is compiled again.
                for _pr in _prepared:
                    if _pr is None:
                        continue
                    _art, pw, ctx_w, anti, ctx_parent_phys = _pr[:5]
                    cmds, _open_phase_ht = _art.cmds, _art.phase
                    if ctx_w > 0:
                        def make_open_wire_map(_pw=pw, _pb=payload_base,
                                               _cpp=list(ctx_parent_phys)):
                            def wm(w):
                                if w < _pw:
                                    return p.apply_new_to_old(w + _pb)
                                else:
                                    return _cpp[w - _pw]
                            return wm

                        if cmds:
                            _wm_open = make_open_wire_map()
                            _check_open_placement(
                                branch_name=("PlusMap left" if anti
                                             else "PlusMap right"),
                                payload_phys=[p.apply_new_to_old(_w + payload_base)
                                              for _w in range(pw)],
                                context_phys=list(ctx_parent_phys),
                                tag_phys=[tag_phys],
                                cmds=cmds, wire_map=_wm_open)
                            _emit_controlled_branch(tag_phys, cmds,
                                                    _wm_open, anti=anti)
                    else:
                        if pw == 0:
                            cmds = []
                        if cmds:
                            def make_closed_wire_map(_pb=payload_base):
                                def wm(w):
                                    return p.apply_new_to_old(w + _pb)
                                return wm
                            _emit_controlled_branch(tag_phys, cmds,
                                                    make_closed_wire_map(),
                                                    anti=anti)

                    _discharge_branch_phase(circ, [tag_phys],
                                            [0 if anti else 1], _open_phase_ht)

                if explain:
                    log.append(f"PlusMap(k={k}, open branches): "
                               f"ctx_left={ctx_left_w}, ctx_right={ctx_right_w} "
                               f"at offset {offset}")
                return

            # Closed branches: compile as standalone sub-circuits.
            # If deferred function values exist (from outer Apply β-reduction),
            # reconstruct the branch input value and inject it so _normalize
            # can β-reduce Apply(Var("f"), ...) terms inside the branch.
            def _compile_branch_with_deferred(branch, branch_w, payload_base_off):
                """Returns (cmds, phase_ht). phase_ht is the branch's accumulated
                global phase in half-turns (from any GlobalPhase inside the
                branch), which the caller must promote to an exact-tag relative
                phase on the tag qubits — otherwise the scalar becomes an
                observable relative branch operation that is silently dropped."""
                if branch_w == 0:
                    # Still compile so we can extract any accumulated global
                    # phase from a GlobalPhase term inside the branch.
                    _a = _compile_branch_artifact(branch, scope=_branch_scope())
                    return BranchArtifact([], _a.phase, _a.fin, _a.fout,
                                          _a.circuit)
                if deferred_fns:
                    parent_phys = [p.apply_new_to_old(payload_base_off + i)
                                   for i in range(branch_w)]
                    br_dom, _ = type_of(branch)
                    input_val = _reconstruct_value(parent_phys, br_dom, deferred_fns)
                    if input_val is not None and not isinstance(input_val, Id):
                        modified = _inject_input_value(branch, input_val)
                        modified = _normalize(modified)
                        return _compile_branch_artifact(
                            modified, scope=_branch_scope())
                return _compile_branch_artifact(branch, scope=_branch_scope())

            payload_base_for_branches = offset + max(k, 1)
            _left_art = _compile_branch_with_deferred(t.left, left_w, payload_base_for_branches)
            _right_art = _compile_branch_with_deferred(t.right, right_w, payload_base_for_branches)
            shared = _shared_route((_left_art, _right_art)) if k <= 1 else None
            left_cmds, left_phase = _left_art.relative_to(shared), _left_art.phase
            right_cmds, right_phase = _right_art.relative_to(shared), _right_art.phase

            if k <= 1:
                # Simple binary case: 1 outer tag bit.
                # The boundary is the one THIS occurrence selected in `go`;
                # emission never reselects it.
                _pf_in, _pf_out = parent_in, parent_out
                _plan = None
                # IN SCOPE is decided HERE, by an explicit predicate -- never
                # by a plan failing to build. Once in scope a plan is owed and
                # `_plusmap_align_plan` raises rather than returning None, so
                # there is no path on which a missing plan quietly degrades to
                # the pre-repair circuit.
                #
                # Sectors alone are insufficient for open function
                # contexts. Only an exact, closed bundle map has the
                # same alignment contract as a first-order map here.
                _dp, _cp = type_of(t)
                if (_pf_in is not None and _pf_out is not None
                        and _pf_in.n_qubits == _pf_out.n_qubits
                        and bool(_pf_in.sectors) and bool(_pf_out.sectors)
                        and ((_first_order(_dp) and _first_order(_cp)) or _aligned_bundle(t))):
                    _plan = _plusmap_align_plan(
                        t, (_left_art, _right_art), max(k, 1), _pf_in, _pf_out)
                    _plan_sink[_cur_occ[0]] = _plan

                # ONE placement object feeds both the lifting (inside the
                # plan) and the wire map below.
                _pb_local = (_plan.payload_base if _plan is not None
                             else _plusmap_placement(
                                 _pf_in.n_qubits if _pf_in is not None
                                 else offset + 1, k)[1])
                payload_base = offset + _pb_local

                # (1) A_pre : parent ingress -> where the block expects input
                if _plan is not None:
                    _emit_frame_align(_pf_in, _plan.F_pre, offset,
                                      _plan.n_qubits, where="A_pre")

                tag_phys = p.apply_new_to_old(offset)
                wire_map = lambda w: p.apply_new_to_old(w + payload_base)
                if left_cmds:
                    _emit_controlled_branch(tag_phys, left_cmds, wire_map, anti=True)
                if right_cmds:
                    _emit_controlled_branch(tag_phys, right_cmds, wire_map)

                # Promote each branch's accumulated global phase to an exact-tag
                # relative phase on the tag qubit. Left branch fires at tag=0,
                # right at tag=1. Without this, a GlobalPhase inside a branch
                # (e.g., `phase (-1) A` as the left branch of `omap0 A B _ _`)
                # would be silently dropped from the compiled circuit despite
                # being an OBSERVABLE relative branch operation.
                if abs(left_phase) > 1e-10:
                    _emit_exact_tag_phase(circ, [tag_phys], 0, left_phase)
                if abs(right_phase) > 1e-10:
                    _emit_exact_tag_phase(circ, [tag_phys], 1, right_phase)

                if shared is not None:
                    p = compose(embed_local_perm(shared, payload_base), p)
                # (3) A_post : where the block left its result -> parent egress
                if _plan is not None:
                    _emit_frame_align(_plan.F_mid, _pf_out, offset,
                                      _plan.n_qubits, where="A_post")

                if explain:
                    log.append(f"PlusMap(k=1): {len(left_cmds)} left gates (anti-ctrl), "
                               f"{len(right_cmds)} right gates (ctrl); "
                               f"left_phase_ht={left_phase:.4f}, "
                               f"right_phase_ht={right_phase:.4f} at offset {offset}")
                return

            # k >= 2: Strategy A — tag permutation sandwich
            # (fallback for opaque branches that can't be auto-flattened)
            half = 2 ** (k - 1)

            if n_left > half or n_right > half:
                # Strategy B: one full-register unitary, built DIRECTLY in the
                # occurrence-selected parent code frames.
                #
                # The previous construction sized each branch's tag blocks from
                # its INGRESS leaf count and reused that for the egress
                # (_splat, additive tag offsets, n_left/n_right). That is the
                # defect: a branch may change leaf count (3 in, 4 out), and
                # then the egress does not fit -- SB_L had its egress block
                # zeroed to make room for the other branch, and SB_R's fourth
                # egress block would have landed at parent code 8, outside the
                # register. None of that arithmetic is used here.
                import numpy as np
                pw = payload_width(Plus(t.ty_left, t.ty_right))
                w = k + pw
                dim = 2 ** w

                _sb_in, _sb_out = parent_in, parent_out

                def _sb_fail(why):
                    raise UnsupportedFrame(
                        f"PlusMap: cannot construct the Strategy B dense "
                        f"placement plan ({why}). Failing closed before "
                        f"emission.")

                if _sb_in is None or _sb_out is None:
                    _sb_fail("the occurrence selected no parent frames")
                if _sb_in.n_qubits != _sb_out.n_qubits:
                    _sb_fail(f"parent registers differ "
                             f"({_sb_in.n_qubits} vs {_sb_out.n_qubits} qubits)")
                if _sb_in.n_qubits != w:
                    _sb_fail(f"parent register {_sb_in.n_qubits} qubits but "
                             f"Strategy B synthesises {w}")
                if len(_sb_in.codes) != len(_sb_out.codes):
                    _sb_fail(f"parent dimensions differ "
                             f"({len(_sb_in.codes)} vs {len(_sb_out.codes)})")
                if len(_sb_in.sectors) != 2 or len(_sb_out.sectors) != 2:
                    _sb_fail(f"expected exactly two parent sectors, got "
                             f"{len(_sb_in.sectors)} / {len(_sb_out.sectors)}")

                _sb_arts = (_left_art, _right_art)
                if len(_sb_arts) != 2:
                    _sb_fail("expected exactly two branch artifacts")

                _K_minus, _K_plus = [], []
                _in_maps, _out_maps = [], []
                _lg_in, _lg_out = [], []
                _G = []
                for _i, _a in enumerate(_sb_arts):
                    _Jm = tuple(_sb_in.sectors[_i].codes)
                    _Jp = tuple(_sb_out.sectors[_i].codes)
                    if _sb_in.sectors[_i].logical != type_of(
                            (t.left, t.right)[_i])[0]:
                        _sb_fail(f"sector {_i} ingress type disagrees with the "
                                 f"branch artifact interface")
                    if _sb_out.sectors[_i].logical != type_of(
                            (t.left, t.right)[_i])[1]:
                        _sb_fail(f"sector {_i} egress type disagrees with the "
                                 f"branch artifact interface")
                    if len(_a.fin.codes) != len(_Jm):
                        _sb_fail(f"sector {_i} ingress code map is "
                                 f"{len(_a.fin.codes)} -> {len(_Jm)}")
                    if len(_a.fout.codes) != len(_Jp):
                        _sb_fail(f"sector {_i} egress code map is "
                                 f"{len(_a.fout.codes)} -> {len(_Jp)}")
                    if len(set(_Jm)) != len(_Jm) or len(set(_Jp)) != len(_Jp):
                        _sb_fail(f"sector {_i} parent codes are not injective")
                    if any(not (0 <= c < dim) for c in _Jm + _Jp):
                        _sb_fail(f"sector {_i} parent codes leave the register")
                    _Ua = _a.unitary
                    if _Ua is None:
                        _sb_fail(f"sector {_i} artifact carries no unitary")

                    from compile.frames import (semantic_action as _sa2,
                                                leakage as _lk_fn)
                    _Gi = _sa2(_a.fin, _Ua, _a.fout)
                    _lk = _lk_fn(_a.fin, _Ua, _a.fout)
                    if _lk > 1e-9:
                        _sb_fail(f"branch {_i} leaks ({_lk:.6e}); projecting it "
                                 f"would mask the leak")
                    if _Gi.shape[0] != _Gi.shape[1] or _Gi.shape[0] != len(_Jm):
                        _sb_fail(f"branch {_i} action is {_Gi.shape}, expected "
                                 f"({len(_Jm)},{len(_Jm)})")
                    if not np.allclose(_Gi.conj().T @ _Gi,
                                       np.eye(_Gi.shape[0]), atol=1e-9,
                                       rtol=0.0):
                        _sb_fail(f"branch {_i} action is not unitary")

                    _K_minus.append(_Jm)
                    _K_plus.append(_Jp)
                    _in_maps.append(tuple(zip(tuple(_a.fin.codes), _Jm)))
                    _out_maps.append(tuple(zip(tuple(_a.fout.codes), _Jp)))
                    _lg_in.append(_sb_in.sectors[_i].logical)
                    _lg_out.append(_sb_out.sectors[_i].logical)
                    _G.append(_Gi)

                _used_in = [c for s_ in _K_minus for c in s_]
                _used_out = [c for s_ in _K_plus for c in s_]
                if len(set(_used_in)) != len(_used_in):
                    _sb_fail("parent ingress sectors overlap")
                if len(set(_used_out)) != len(_used_out):
                    _sb_fail("parent egress sectors overlap")
                if sorted(_used_in) != sorted(_sb_in.codes):
                    _sb_fail("ingress sectors are not exhaustive of the "
                             "parent codes")
                if sorted(_used_out) != sorted(_sb_out.codes):
                    _sb_fail("egress sectors are not exhaustive of the "
                             "parent codes")

                _free_in = tuple(sorted(set(range(dim)) - set(_used_in)))
                _free_out = tuple(sorted(set(range(dim)) - set(_used_out)))
                if len(_free_in) != len(_free_out):
                    _sb_fail(f"complement sizes differ "
                             f"({len(_free_in)} vs {len(_free_out)})")

                _sb_plan = StrategyBDensePlan(
                    n_qubits=w, K_minus=tuple(_K_minus), K_plus=tuple(_K_plus),
                    in_maps=tuple(_in_maps), out_maps=tuple(_out_maps),
                    free_in=_free_in, free_out=_free_out,
                    logicals_in=tuple(_lg_in), logicals_out=tuple(_lg_out))

                # B_valid = sum_i E(K_i^+) G_i E(K_i^-)^dagger, then the
                # deterministic ascending complement completion.
                def _E(codes):
                    M = np.zeros((dim, len(codes)), complex)
                    for _m, _c in enumerate(codes):
                        M[_c, _m] = 1.0
                    return M

                U_full = np.zeros((dim, dim), complex)
                for _Jm, _Jp, _Gi in zip(_sb_plan.K_minus, _sb_plan.K_plus, _G):
                    U_full += _E(_Jp) @ _Gi @ _E(_Jm).conj().T
                for _src, _dst in zip(_sb_plan.free_in, _sb_plan.free_out):
                    U_full[_dst, _src] = 1.0     # rows are outputs

                if not np.allclose(U_full.conj().T @ U_full, np.eye(dim),
                                   atol=1e-9, rtol=0.0):
                    _sb_fail("the completed block is not unitary")

                _plan_sink[_cur_occ[0]] = _sb_plan
                phys = [p.apply_new_to_old(offset + _j) for _j in range(w)]

                def _is_perm_matrix(U):
                    n_ = U.shape[0]
                    for r_ in range(n_):
                        mags = np.abs(U[r_])
                        if not (np.sum(mags > 0.5) == 1
                                and np.allclose(mags[mags <= 0.5], 0)):
                            return False
                    for c_ in range(n_):
                        mags = np.abs(U[:, c_])
                        if not (np.sum(mags > 0.5) == 1
                                and np.allclose(mags[mags <= 0.5], 0)):
                            return False
                    for r_ in range(n_):
                        for c_ in range(n_):
                            if np.abs(U[r_, c_]) > 0.5 and not np.allclose(
                                    U[r_, c_], 1.0, atol=1e-10):
                                return False
                    return True

                if w == 2:
                    from pytket.circuit import Unitary2qBox
                    box = Unitary2qBox(U_full)
                    circ.add_unitary2qbox(box, phys[0], phys[1])
                elif w == 3:
                    from pytket.circuit import Unitary3qBox
                    box = Unitary3qBox(U_full)
                    circ.add_unitary3qbox(box, phys[0], phys[1], phys[2])
                elif _is_perm_matrix(U_full):
                    # ToffoliBox for arbitrary permutation matrices on w qubits.
                    from pytket.circuit import ToffoliBox, ToffoliBoxSynthStrat
                    perm_pairs = []
                    full_dim = 2 ** w
                    for i in range(full_dim):
                        # Find j such that U[j, i] = 1.
                        col = U_full[:, i]
                        j = int(np.argmax(np.abs(col)))
                        inp = tuple(bool((i >> (w - 1 - b)) & 1) for b in range(w))
                        out = tuple(bool((j >> (w - 1 - b)) & 1) for b in range(w))
                        perm_pairs.append((inp, out))
                    box = ToffoliBox(perm_pairs, ToffoliBoxSynthStrat.Matching)
                    circ.add_toffolibox(box, phys)
                else:
                    # Width > 3 and not a permutation. pytket 2.11 has no
                    # general n-qubit unitary box (the ceiling is
                    # Unitary3qBox) and no matrix-accepting synthesis pass, so
                    # the only exact realisations are structured ones. A
                    # uniformly controlled U2 is recognised from the COMPLETED
                    # matrix -- cross-blocks zero, diagonal blocks unitary --
                    # never from pw or the type.
                    _blocks = _as_uniformly_controlled_u2(U_full)
                    if _blocks is None:
                        _sb_fail(
                            f"width {w} > 3 and the completed block is neither "
                            f"a permutation nor a uniformly controlled U2; "
                            f"pytket offers no general {w}-qubit unitary box, "
                            f"so there is no exact realisation")
                    from pytket.circuit import (MultiplexedU2Box,
                                                Unitary1qBox)
                    _nctrl = w - 1
                    _map = {}
                    for _bi, _blk in enumerate(_blocks):
                        # Control state is big-endian over the leading wires,
                        # matching phys order: phys[0..w-2] control,
                        # phys[w-1] target.
                        _bits = tuple(bool((_bi >> (_nctrl - 1 - _j)) & 1)
                                      for _j in range(_nctrl))
                        _map[_bits] = Unitary1qBox(_blk)
                    circ.add_gate(MultiplexedU2Box(_map), phys)

                if explain:
                    log.append(f"PlusMap(k={k}, Strategy B full unitary): "
                               f"n_left={n_left}, n_right={n_right}, w={w}")
                return

            dim = 2 ** k

            # Build permutation P: left indices → MSB=0 half, right → MSB=1 half
            P_list = [None] * dim
            for i in range(n_left):
                P_list[i] = i
            for i in range(n_right):
                P_list[n_left + i] = half + i
            used_targets = set(v for v in P_list if v is not None)
            free_targets = sorted(set(range(dim)) - used_targets)
            j = 0
            for i in range(dim):
                if P_list[i] is None:
                    P_list[i] = free_targets[j]
                    j += 1
            P_tup = tuple(P_list)
            is_identity_P = (P_tup == tuple(range(dim)))

            tw_left = tw_fn(t.ty_left) if isinstance(t.ty_left, Plus) else 0
            tw_right = tw_fn(t.ty_right) if isinstance(t.ty_right, Plus) else 0

            # --- Strategy A boundary transport -------------------------
            # Same three equations as the closed k<=1 path; only the lift
            # differs, because a branch that is itself a sum puts its inner
            # tag in the PARENT's tag register rather than in the payload
            # field. Scope is decided by the same explicit predicate, and once
            # in scope the plan is owed (it raises rather than degrading).
            _sa_in, _sa_out = parent_in, parent_out
            _sa_plan = None
            _sa_dp, _sa_cp = type_of(t)
            if (_sa_in is not None and _sa_out is not None
                    and _sa_in.n_qubits == _sa_out.n_qubits
                    and bool(_sa_in.sectors) and bool(_sa_out.sectors)
                    and ((_first_order(_sa_dp) and _first_order(_sa_cp)) or _aligned_bundle(t))):
                _P_inv = [0] * dim
                for _a, _b in enumerate(P_tup):
                    _P_inv[_b] = _a
                _sub_tys = (t.ty_left, t.ty_right)

                def _sa_placement(sector, artifact_n, _st=_sub_tys, _k=k):
                    return _strategy_a_local_to_block(_st[sector], artifact_n, _k)

                _sa_plan = _plusmap_align_plan(
                    t, (_left_art, _right_art), k, _sa_in, _sa_out,
                    placement_fn=_sa_placement, P_inv=tuple(_P_inv),
                    payload_base_override=k)
                _plan_sink[_cur_occ[0]] = _sa_plan
                # (1) A_pre, before the P sandwich
                _emit_frame_align(_sa_in, _sa_plan.F_pre, offset,
                                  _sa_plan.n_qubits, where="A_pre (Strategy A)")

            # Step 1: Emit P (tag permutation) if non-identity
            if not is_identity_P:
                _emit_tag_perm_unitary(circ, p, P_tup, k, offset, explain, log)

            # Step 2: PlusMap_bit controlled on MSB.
            # When the sub-branch's tag width is less than k-1, the inner tag
            # bits NOT used by the sub-branch must be anti-controlled to
            # restrict the wrapped operation to valid leaf positions only
            # (the "extra" filler positions of the MSB half would otherwise
            # be incorrectly modified).
            msb_phys = p.apply_new_to_old(offset)

            if left_cmds:
                # When a plan exists its placement is THE authority; only the
                # unplanned path falls back to the formula.
                if _sa_plan is not None:
                    _pl0 = _sa_plan.placements[0]
                    left_wm = lambda w, _q=_pl0: p.apply_new_to_old(
                        offset + _q.wire(w))
                else:
                    left_wm = lambda w, stw=tw_left: p.apply_new_to_old(
                        _sub_wire_to_full(w, stw, offset, k))
                # Extra anti-control qubits: q[1..k-1-tw_left] (the inner tag
                # bits before the sub-circuit's bits, which are at the end).
                n_extra_left = k - 1 - tw_left
                extras_left = [p.apply_new_to_old(offset + 1 + i)
                               for i in range(n_extra_left)] if n_extra_left > 0 else None
                _emit_controlled_branch(msb_phys, left_cmds, left_wm,
                                        anti=True, extra_anti_qubits=extras_left)
            if right_cmds:
                if _sa_plan is not None:
                    _pl1 = _sa_plan.placements[1]
                    right_wm = lambda w, _q=_pl1: p.apply_new_to_old(
                        offset + _q.wire(w))
                else:
                    right_wm = lambda w, stw=tw_right: p.apply_new_to_old(
                        _sub_wire_to_full(w, stw, offset, k))
                n_extra_right = k - 1 - tw_right
                extras_right = [p.apply_new_to_old(offset + 1 + i)
                                for i in range(n_extra_right)] if n_extra_right > 0 else None
                _emit_controlled_branch(msb_phys, right_cmds, right_wm,
                                        extra_anti_qubits=extras_right)

            # Promote branch-accumulated global phases to exact-tag phases.
            # After the P permutation, left summands occupy NEW tag values
            # 0..n_left-1, and right summands occupy n_left..n_left+n_right-1.
            # A GlobalPhase inside a branch must fire once per tag value the
            # branch covers.
            tag_qubits_all = [p.apply_new_to_old(offset + i) for i in range(k)]
            if abs(left_phase) > 1e-10:
                for tag_value in range(n_left):
                    _emit_exact_tag_phase(circ, tag_qubits_all, tag_value, left_phase)
            if abs(right_phase) > 1e-10:
                for tag_value in range(n_right):
                    # P sends right summand i to tag (half + i), NOT (n_left + i);
                    # these coincide only when n_left == half. With n_left=3,
                    # n_right=2, k=3, half=4 the old base phased tag 3 (unused
                    # filler) and 4, missing tag 5 -> diag(1,1,1,-1,1) instead
                    # of diag(1,1,1,-1,-1).
                    _emit_exact_tag_phase(circ, tag_qubits_all, half + tag_value, right_phase)

            # Step 3: Emit P⁻¹ if non-identity
            if not is_identity_P:
                P_inv = [0] * dim
                for i in range(dim):
                    P_inv[P_tup[i]] = i
                _emit_tag_perm_unitary(circ, p, tuple(P_inv), k, offset, explain, log)

            # (3) A_post, after P^-1: the sandwich as a whole is the block B
            if _sa_plan is not None:
                _emit_frame_align(_sa_plan.F_mid, _sa_out, offset,
                                  _sa_plan.n_qubits, where="A_post (Strategy A)")

            if explain:
                log.append(f"PlusMap(k={k}, Strategy A): n_left={n_left}, n_right={n_right}, "
                           f"P={P_tup}, {len(left_cmds)} left gates, {len(right_cmds)} right gates "
                           f"at offset {offset}")
            return

        # NPlusMap: n-ary coherent sum eliminator
        # Uses per-branch X-flip + multi-controlled gates + X-unflip.
        # Open branches (with free vars referencing the outer env) get the
        # same deferred-Lam propagation + wire-mapped emission as binary
        # PlusMap. This is the single primitive that handles all n-ary
        # dispatch — binary PlusMap, control, anticontrol, etc. all desugar
        # to this path.
        if isinstance(t, Sum):
            # Block^sum_{alpha,beta}: the unitary block map  a.W1 (+) b.W2,
            # |alpha| = |beta| = 1.  NOT state preparation -- no Hadamard and
            # no amplitude preparation is emitted; the tag is the physical
            # coordinate of a boundary that is already a direct sum.
            import numpy as np
            from lang.types import (Plus as _Plus_s, flatten_plus as _fp_s,
                                    tag_width as _tw_s, payload_width as _pw_s)
            from typing_.check import _free_var_width as _fvw_s

            g1, a_ty = type_of(t.left)
            g2, b_ty = type_of(t.right)

            # Open premises need (Sum-complete)'s identity transport of the
            # inactive context, which requires the frame inclusions j_i^eps.
            # Those are deferred, so reject rather than approximate.
            if _fvw_s(t.left) > 0 or _fvw_s(t.right) > 0 or \
               width(g1) > 0 or width(g2) > 0:
                raise NotImplementedError(
                    "Sum with open premises requires inactive-context "
                    "completion (Sum-complete) via the frame inclusions "
                    "j_i^eps, which are deferred to the frame-aware repair "
                    "round. Closed premises are supported. See "
                    "docs/SUM_INTRODUCTION_DESIGN.md."
                )

            target = _Plus_s(a_ty, b_ty)
            k_s = _tw_s(target)
            pw_s = _pw_s(target)
            m_a = len(_fp_s(a_ty))
            w_tot = k_s + pw_s
            if w_tot > 3:
                raise NotImplementedError(
                    f"Sum needs a {w_tot}-qubit unitary box; pytket provides "
                    f"only Unitary1/2/3qBox (docs/LIMITATIONS.md sec 1).")

            U1 = _logical_unitary(t.left)
            U2 = _logical_unitary(t.right)
            # Branch coefficients only. Each premise's own global phase is
            # ALREADY carried by its get_unitary() (pytket's get_unitary
            # respects add_phase), so folding it into gamma as well would
            # square it -- e.g. a GlobalPhase(pi) premise gave (-1)*(-1) = +1.
            # Splatting U_i therefore promotes the premise scalar to an
            # exact-tag conditional phase automatically; gamma adds only
            # alpha / beta on top.
            gamma1 = np.exp(1j * t.alpha_theta)
            gamma2 = np.exp(1j * t.beta_theta)

            dim = 2 ** w_tot
            U_full = np.eye(dim, dtype=complex)

            for (U_i, gamma, off_i, ty_i) in (
                    (U1, gamma1, 0, a_ty), (U2, gamma2, m_a, b_ty)):
                m_i = len(_fp_s(ty_i))
                pw_i = _pw_s(ty_i) if isinstance(ty_i, _Plus_s) else width(ty_i)
                scale = 2 ** (pw_s - pw_i)

                def _g(u, y, _o=off_i, _s=scale):
                    return (_o + u) * (2 ** pw_s) + y * _s

                for u in range(m_i):
                    for y in range(2 ** pw_i):
                        gi = _g(u, y)
                        U_full[gi, :] = 0
                        U_full[:, gi] = 0
                for u1 in range(m_i):
                    for y1 in range(2 ** pw_i):
                        for u2 in range(m_i):
                            for y2 in range(2 ** pw_i):
                                L1 = u1 * (2 ** pw_i) + y1
                                L2 = u2 * (2 ** pw_i) + y2
                                # alpha / beta scale the ENTIRE valid block.
                                U_full[_g(u1, y1), _g(u2, y2)] = \
                                    gamma * U_i[L1, L2]

            phys = [p.apply_new_to_old(offset + j) for j in range(w_tot)]
            if w_tot == 1:
                from pytket.circuit import Unitary1qBox
                circ.add_unitary1qbox(Unitary1qBox(U_full), phys[0])
            elif w_tot == 2:
                from pytket.circuit import Unitary2qBox
                circ.add_unitary2qbox(Unitary2qBox(U_full), phys[0], phys[1])
            else:
                from pytket.circuit import Unitary3qBox
                circ.add_unitary3qbox(Unitary3qBox(U_full),
                                      phys[0], phys[1], phys[2])

            if explain:
                log.append(f"Sum(alpha={t.alpha_theta:.4f}, "
                           f"beta={t.beta_theta:.4f}, k={k_s}, pw={pw_s}) "
                           f"at offset {offset}")
            return

        if isinstance(t, ValidTagControl):
            from lang.types import tag_width as _tag_width

            k = _tag_width(t.dt_rep)
            tags = [p.apply_new_to_old(offset + j) for j in range(k)]
            commands, phase = _compile_branch(t.body, scope=_branch_scope())

            def place(w):
                return p.apply_new_to_old(offset + k + w)

            # Cover [0,arity) by disjoint aligned binary blocks. Each block
            # guards a fixed prefix while leaving its remaining bits free.
            offset_in_tags = 0
            while offset_in_tags < t.arity:
                suffix = (t.arity - offset_in_tags).bit_length() - 1
                prefix = offset_in_tags >> suffix
                guard = tags[:k - suffix]
                if commands and _emit_nway_controlled(
                    circ, guard, prefix, commands, place, guarded_basis=True, guarded_phase=rewrite,
                ) and _rewrite_changes is not None:
                    _rewrite_changes.append(True)
                _discharge_branch_phase(circ, guard, [prefix], phase)
                offset_in_tags += 1 << suffix
            return

        if isinstance(t, DatatypeControl):
            # Coherent control over an n-ary datatype, TENSOR frame:
            #     [ D_tag (tag_width(D)) | A payload (width(A)) ]
            # Branch i fires under exact-tag control on tag value i; invalid
            # datatype tags act as identity. This is the emitter that `control`
            # used before its lowering was separated from NPlusMap -- moved
            # here verbatim so Z_n behaviour is unchanged.
            from lang.types import tag_width as tw_dc
            k = tw_dc(t.dt_rep)
            tag_phys = [p.apply_new_to_old(offset + j) for j in range(k)]
            payload_base = offset + k
            branch_pw = width(t.a_ty)

            closed_branches = []
            if rewrite and k and len(t.branches) > 1:
                from compile.binary_focus import BinaryFocusBuilder
                from compile.guarded_basis import emit_selector_xors, xor_branch_targets
                from compile.indexed_readout import compiled_read_pairs

                focus = None
                index_reads = None
                if t.arity == len(t.branches) == 1 << k and width(t.dt_rep) == k:
                    focus = BinaryFocusBuilder(branch_pw)
                    if k <= 3:
                        index_reads = []
                share_swaps = True
                translations = []
                # Reuse the branches already compiled if either plan declines.
                for branch in t.branches:
                    if _free_names(branch):
                        break
                    commands, phase = _compile_branch(branch, scope=_branch_scope())
                    closed_branches.append((commands, phase))
                    if focus is not None and (
                        phase != closed_branches[0][1] or not focus.add(commands)
                    ):
                        focus = None
                    share_swaps = share_swaps and phase == 0 and all(
                        cmd.op.type == OpType.SWAP for cmd in commands
                    )
                    if translations is not None:
                        targets = xor_branch_targets(commands, branch_pw)
                        if targets is None:
                            translations = None
                        else:
                            translations.append(targets)
                    if index_reads is not None:
                        read_pairs = compiled_read_pairs(commands, branch_pw)
                        if read_pairs is None:
                            index_reads = None
                        else:
                            index_reads.append(read_pairs)
                    if (focus is None and not share_swaps and translations is None
                            and index_reads is None):
                        break
                else:
                    payload_phys = [p.apply_new_to_old(payload_base + j)
                                    for j in range(branch_pw)]
                    if translations is not None and any(translations):
                        emit_selector_xors(circ, translations, tag_phys, payload_phys)
                        for i, (_, phase) in enumerate(closed_branches):
                            _discharge_branch_phase(circ, tag_phys, [i], phase)
                        if _rewrite_changes is not None:
                            _rewrite_changes.append(True)
                        if explain:
                            log.append(f"Selector XOR masks for {t.name} at offset {offset}")
                        return
                    route = _emit_closed_selector_route(
                        circ, closed_branches, tag_phys, payload_phys, focus, share_swaps, index_reads,
                    )
                    if route is not None:
                        if _rewrite_changes is not None:
                            _rewrite_changes.append(True)
                        if explain:
                            log.append(f"{route} for {t.name} at offset {offset}")
                        return

            for i, br in enumerate(t.branches):
                fv = _ordered_free_vars(br)
                fv_in_env = [(nm, ty_fv) for nm, ty_fv in fv if nm in env]

                if fv_in_env:
                    sub_env = {}
                    ctx_pos = branch_pw
                    for name, ty_fv in fv_in_env:
                        w_fv = width(ty_fv)
                        sub_env[name] = list(range(ctx_pos, ctx_pos + w_fv))
                        ctx_pos += w_fv

                    branch_to_compile = br
                    if deferred_fns:
                        for name, ty_fv in fv_in_env:
                            key = tuple(env[name])
                            if key in deferred_fns:
                                branch_to_compile = _substitute(
                                    branch_to_compile, name, deferred_fns[key])
                        branch_to_compile = _normalize(branch_to_compile)

                    sub_cmds, branch_phase_ht = _compile_branch(
                        branch_to_compile, env=sub_env,
                        scope=_branch_scope())

                    if sub_cmds:
                        ctx_parent_phys = []
                        for name, ty_fv in fv_in_env:
                            ctx_parent_phys.extend(env[name])

                        def _wm_open(_pw=branch_pw, _pb=payload_base,
                                     _cpp=list(ctx_parent_phys)):
                            def wire_map(w):
                                if w < _pw:
                                    return p.apply_new_to_old(_pb + w)
                                return _cpp[w - _pw]
                            return wire_map

                        if _emit_nway_controlled(
                            circ, tag_phys, i, sub_cmds, _wm_open(),
                            guarded_basis=True, guarded_phase=rewrite,
                        ) and _rewrite_changes is not None:
                            _rewrite_changes.append(True)
                else:
                    if i < len(closed_branches):
                        sub_cmds, branch_phase_ht = closed_branches[i]
                    else:
                        sub_cmds, branch_phase_ht = _compile_branch(br, scope=_branch_scope())

                    if sub_cmds:
                        def _wm_closed(pb=payload_base):
                            def wire_map(w):
                                return p.apply_new_to_old(pb + w)
                            return wire_map

                        if _emit_nway_controlled(
                            circ, tag_phys, i, sub_cmds, _wm_closed(),
                            guarded_basis=True, guarded_phase=rewrite,
                        ) and _rewrite_changes is not None:
                            _rewrite_changes.append(True)

                _discharge_branch_phase(circ, tag_phys, [i], branch_phase_ht)

            if explain:
                log.append(f"DatatypeControl({t.name}, arity={t.arity}, "
                           f"k={k}, payload={branch_pw}) at offset {offset}")
            return

        if isinstance(t, NPlusMap):
            from lang.types import (Plus, flatten_plus, tag_width as tw_fn,
                                    payload_width, build_plus_tree)
            import math

            n_branches = len(t.summand_types)
            # one summand (the one-label datatype case): a width-zero tag and
            # one branch, emitted unconditioned; its phase is global
            assert n_branches >= 1

            # Invariant L (docs/COMPILER_INVARIANTS.md): the emitter must use the
            # canonical layout of the complete domain, not an independent
            # allocation. Previously this computed k from the BRANCH COUNT and
            # pw from max(width(summand)), which for sum-headed summands yields a
            # frame no isometry connects to the declared type — e.g. (Z3, Z5) has
            # 3+5=8 leaves so canonical width is 3, while the old formula gave
            # ceil(log2 2) + max(2,3) = 4.
            dom_sum = build_plus_tree(list(t.summand_types))
            k = tw_fn(dom_sum)
            pw = payload_width(dom_sum)

            # Per-branch leaf counts and global tag offsets:
            #   m_i = |leaves(A_i)|,  o_i = sum_{j<i} m_j
            # Local leaf tag u of branch i embeds as global tag o_i + u.
            leaf_counts = [len(flatten_plus(st)) for st in t.summand_types]
            offsets_i = []
            _acc = 0
            for _m in leaf_counts:
                offsets_i.append(_acc)
                _acc += _m

            # Fast path: when every summand is a single leaf, o_i = i and each
            # branch owns exactly tag value i, so the canonical frame coincides
            # with per-branch exact-tag dispatch and controlled emission applies
            # directly. (This is every NPlusMap in the current corpus.)
            # ---- capability dispatch, BEFORE any circuit mutation ----
            #
            #   if has_open_branches:  require fast path (env-aware), else reject
            #   elif fast_path_supports: fast path
            #   elif source_frame == target_frame: dense synthesis
            #   else: reject (asymmetric Block synthesis)
            #
            # Dense synthesis is never invoked with env=None on an open block:
            # standalone-compiling an open branch yields a unitary carrying its
            # own context wires, whose top-left corner is unrelated to the
            # branch's action, and splatting it would silently miscompile.
            from typing_.check import _free_var_width as _fvw

            # fast_path_supports: exact-tag dispatch needs branch i to own
            # exactly tag value i, i.e. every summand is a single leaf.
            fast_path_supports = all(m == 1 for m in leaf_counts)
            open_branches = [i for i, br in enumerate(t.branches)
                             if _fvw(br) > 0]

            if open_branches and not fast_path_supports:
                raise NotImplementedError(
                    f"NPlusMap has open branches {open_branches} (free-variable "
                    f"contexts) but leaf counts {leaf_counts} require dense "
                    f"synthesis, which compiles branches standalone and cannot "
                    f"resolve free variables. Rejected before emission. "
                    f"See docs/LIMITATIONS.md."
                )

            all_single_leaf = fast_path_supports
            if not all_single_leaf:
                # Block synthesis at the canonical frame. Branch i owns the tag
                # RANGE [o_i, o_i+m_i), which is not power-of-2 aligned in
                # general, so exact-tag controlled emission cannot express it.
                # Build the block-diagonal unitary directly.
                #
                # Index mapping (big-endian, q[0] = MSB; a branch's payload
                # occupies the first pw_i of the pw global payload wires):
                #   local   L = u * 2^pw_i + y            (u < m_i, y < 2^pw_i)
                #   global  G = (o_i + u) * 2^pw + y * 2^(pw - pw_i)
                # The tag relation is additive, not a bit projection — which is
                # exactly why controlled emission does not apply.
                import numpy as np

                cod_sum = build_plus_tree(
                    [type_of(br)[1] for br in t.branches])
                if (tw_fn(cod_sum), payload_width(cod_sum)) != (k, pw):
                    raise NotImplementedError(
                        f"NPlusMap block synthesis currently requires the domain "
                        f"and codomain to share a canonical frame; got "
                        f"dom (k={k}, pw={pw}) vs cod "
                        f"(k={tw_fn(cod_sum)}, pw={payload_width(cod_sum)})."
                    )

                w_total = k + pw
                if w_total > 3:
                    raise NotImplementedError(
                        f"NPlusMap block synthesis needs a {w_total}-qubit unitary "
                        f"box; pytket provides only Unitary1/2/3qBox "
                        f"(docs/LIMITATIONS.md §1)."
                    )

                dim = 2 ** w_total
                U_full = np.eye(dim, dtype=complex)

                for i, (st, br) in enumerate(zip(t.summand_types, t.branches)):
                    m_i = leaf_counts[i]
                    o_i = offsets_i[i]
                    pw_i = payload_width(st) if isinstance(st, Plus) else width(st)
                    scale = 2 ** (pw - pw_i)

                    # An OPEN branch carries context wires for its free
                    # variables, so its unitary is larger than the block we
                    # splat into and its top-left corner is unrelated to the
                    # branch's action. Reading it would silently miscompile
                    # (indices stay in range), so reject explicitly.
                    from typing_.check import _free_var_width as _fvw
                    fv_open = [nm for nm, _ in _ordered_free_vars(br)
                               if env and nm in env]
                    if fv_open or _fvw(br) > 0:
                        raise NotImplementedError(
                            f"NPlusMap block synthesis does not support open "
                            f"branches: branch {i} has free variables "
                            f"{[nm for nm, _ in _ordered_free_vars(br)]} "
                            f"(context width {_fvw(br)}). The "
                            f"controlled-emission path resolves these against "
                            f"the outer env; synthesis compiles branches "
                            f"standalone and cannot."
                        )

                    U_i = _logical_unitary(br)

                    def g_index(u, y, _o=o_i, _s=scale):
                        return (_o + u) * (2 ** pw) + y * _s

                    # Clear this branch's global block (rows and columns) before
                    # splatting, so the initial identity does not leak in.
                    for u in range(m_i):
                        for y in range(2 ** pw_i):
                            gi = g_index(u, y)
                            U_full[gi, :] = 0
                            U_full[:, gi] = 0

                    for u1 in range(m_i):
                        for y1 in range(2 ** pw_i):
                            for u2 in range(m_i):
                                for y2 in range(2 ** pw_i):
                                    L1 = u1 * (2 ** pw_i) + y1
                                    L2 = u2 * (2 ** pw_i) + y2
                                    U_full[g_index(u1, y1), g_index(u2, y2)] = \
                                        U_i[L1, L2]

                phys = [p.apply_new_to_old(offset + j) for j in range(w_total)]
                if w_total == 1:
                    from pytket.circuit import Unitary1qBox
                    circ.add_unitary1qbox(Unitary1qBox(U_full), phys[0])
                elif w_total == 2:
                    from pytket.circuit import Unitary2qBox
                    circ.add_unitary2qbox(Unitary2qBox(U_full), phys[0], phys[1])
                else:
                    from pytket.circuit import Unitary3qBox
                    circ.add_unitary3qbox(Unitary3qBox(U_full),
                                          phys[0], phys[1], phys[2])

                if explain:
                    log.append(
                        f"NPlusMap(block synthesis): leaf_counts={leaf_counts}, "
                        f"offsets={offsets_i}, k={k}, pw={pw} at offset {offset}")
                return

            tag_phys = [p.apply_new_to_old(offset + j) for j in range(k)]
            payload_base = offset + k

            # --- closed fast-path sector transport ---------------------------
            # The synthetic NPlusMap is its own occurrence and owns its own
            # plan; it does not inherit anything from a PlusMap that
            # auto-flatten dissolved. Its cut has one sector per leaf, which is
            # a different (and equally legitimate) classification of the same
            # embedding the outer PlusMap occurrence records with fewer
            # sectors.
            # "Closed" must mean SYNTACTICALLY closed -- free variables are
            # computed independently of `env`. Keying on env membership let a
            # branch with a free variable that simply is not in scope be
            # classified as closed and compiled standalone, which is not a
            # closed branch, it is an unresolved one.
            _np_fv = [[nm for nm, _ in _ordered_free_vars(br)]
                      for br in t.branches]
            _np_unresolved = [(i, [nm for nm in fv if not (env and nm in env)])
                              for i, fv in enumerate(_np_fv)]
            _np_unresolved = [(i, nms) for i, nms in _np_unresolved if nms]
            if _np_unresolved:
                # Before branch compilation, Align emission or any parent
                # mutation. The open/context path is a later phase; until it
                # exists this fails closed rather than compiling a branch
                # whose context nothing supplies.
                raise UnsupportedFrame(
                    f"NPlusMap: branch(es) "
                    f"{[i for i, _ in _np_unresolved]} have free variables "
                    f"{[nms for _, nms in _np_unresolved]} that are not bound "
                    f"in the enclosing environment, so their context is "
                    f"unresolved. Failing closed before emission.")
            if any(_np_fv):
                # PLAN-AUTHORITATIVE OPEN PATH. Every alternative is prepared
                # exactly once here, and the Block built from those exact
                # objects is what emits. There is no shadow placement, no
                # second scan of a branch's syntax, and no legacy fallback:
                # once the prepared roots exist the completed plan is OWED, so
                # a failure propagates with the parent circuit untouched
                # rather than dropping through to `payload_base` arithmetic.
                _emit_open_nplusmap(t, k, offset, env, parent_in, parent_out)
                return
            _np_arts = None
            _np_plan = None
            if not any(_np_fv):
                # Compile every branch EXACTLY once, carrying commands, phase
                # and both frames together.
                _np_arts = [_compile_branch_artifact(br, scope=_branch_scope())
                            for br in t.branches]
                _npf_in, _npf_out = parent_in, parent_out
                _np_dp, _np_cp = type_of(t)
                if (_npf_in is not None and _npf_out is not None
                        and _npf_in.n_qubits == _npf_out.n_qubits
                        and bool(_npf_in.sectors) and bool(_npf_out.sectors)
                        and len(_npf_in.sectors) == len(t.branches)
                        and len(_npf_out.sectors) == len(t.branches)
                        and ((_first_order(_np_dp) and _first_order(_np_cp)) or _aligned_bundle(t))):
                    _np_plan = _plusmap_align_plan(
                        t, _np_arts, k, _npf_in, _npf_out,
                        payload_base_override=k, selector_bits=k,
                        summ_in=list(t.summand_types),
                        summ_out=[type_of(br)[1] for br in t.branches])
                    # Validate against the derivation-selected parent sectors.
                    for _i, _pl in enumerate(_np_plan.placements):
                        if _pl.logical_in != _npf_in.sectors[_i].logical or \
                                _pl.logical_out != _npf_out.sectors[_i].logical:
                            raise UnsupportedFrame(
                                f"NPlusMap: branch {_i} interface disagrees "
                                f"with the selected parent sector. Failing "
                                f"closed before emission.")
                    _plan_sink[_cur_occ[0]] = _np_plan
                    _emit_frame_align(_npf_in, _np_plan.F_pre, offset,
                                      _np_plan.n_qubits, where="A_pre (NPlusMap)")

            # Unused selectors have an identity arm, even on padding.
            # Price their relative motion too, for a full-carrier equality.
            shared = None
            if _np_arts:
                routes = [a.route for a in _np_arts]
                idle = identity(routes[0].n)
                shared = common_route(routes + [idle] * ((1 << k) - len(routes)))
                if shared is not None and _np_plan is not None:
                    if any(pl.wire(w) != k + w for pl in _np_plan.placements
                           for w in range(shared.n)):
                        shared = None
            # Every OPEN occurrence returned above, through its Block, so by
            # construction every branch reaching here is closed.
            for i, br in enumerate(t.branches):
                # Closed branch: reuse the single compile from above.
                if _np_arts is not None:
                    sub_cmds = _np_arts[i].relative_to(shared)
                    branch_phase_ht = _np_arts[i].phase
                else:
                    sub_cmds, branch_phase_ht = _compile_branch(
                        br, scope=_branch_scope())

                if sub_cmds:
                    if _np_plan is not None:
                        # THE authority. `payload_base + w` happens to give
                        # the same answer here, and keeping both would
                        # recreate exactly the drift removed for Strategy A.
                        def make_wire_map(_pl=_np_plan.placements[i],
                                          _off=offset):
                            def wire_map(w):
                                return p.apply_new_to_old(_off + _pl.wire(w))
                            return wire_map
                    else:
                        # Unplanned legacy path only.
                        def make_wire_map(pb=payload_base):
                            def wire_map(w):
                                return p.apply_new_to_old(pb + w)
                            return wire_map

                    _emit_nway_controlled(circ, tag_phys, i, sub_cmds,
                                          make_wire_map())

                _discharge_branch_phase(circ, tag_phys, [i], branch_phase_ht)

            if shared is not None and shared != idle:
                restore = routed_commands([], idle, shared)
                for i in range(len(t.branches), 1 << k):
                    _emit_nway_controlled(circ, tag_phys, i, restore,
                                          lambda w: p.apply_new_to_old(payload_base + w))
                p = compose(embed_local_perm(shared, payload_base), p)
            if _np_plan is not None:
                _emit_frame_align(_np_plan.F_mid, _npf_out, offset,
                                  _np_plan.n_qubits, where="A_post (NPlusMap)")

            if explain:
                log.append(f"NPlusMap(n={n_branches}, k={k}): "
                           f"{n_branches} branches at offset {offset}")
            return

        # PhasedPlusMap: like PlusMap but with phase z = e^{iθ} on left branch
        if isinstance(t, PhasedPlusMap):
            from lang.types import Plus, flatten_plus, tag_width as tw_fn, payload_width
            import math

            theta = t.theta

            n_left = len(flatten_plus(t.ty_left)) if isinstance(t.ty_left, Plus) else 1
            n_right = len(flatten_plus(t.ty_right)) if isinstance(t.ty_right, Plus) else 1
            n_sum = n_left + n_right
            k = math.ceil(math.log2(n_sum)) if n_sum > 1 else 0

            # Compile branches to sub-circuits. Extract accumulated global
            # phase so any GlobalPhase inside a branch (as opposed to the
            # PhasedPlusMap's own phase parameter) is not silently dropped
            # during the commands-only extraction.
            left_dom, _ = type_of(t.left)
            left_w = width(left_dom)
            left = _compile_branch_artifact(t.left, scope=_branch_scope())
            right = _compile_branch_artifact(t.right, scope=_branch_scope())
            shared = _shared_route((left, right)) if k <= 1 else None
            left_cmds, left_branch_phase_ht = left.relative_to(shared), left.phase
            if left_w == 0:
                left_cmds = []

            right_dom, _ = type_of(t.right)
            right_w = width(right_dom)
            right_cmds, right_branch_phase_ht = right.relative_to(shared), right.phase
            if right_w == 0:
                right_cmds = []

            if k <= 1:
                tag_phys = p.apply_new_to_old(offset)
                payload_base = offset + max(k, 1)

                wire_map = lambda w: p.apply_new_to_old(w + payload_base)
                if left_cmds:
                    _emit_controlled_branch(tag_phys, left_cmds, wire_map, anti=True)
                if right_cmds:
                    _emit_controlled_branch(tag_phys, right_cmds, wire_map)

                if shared is not None:
                    p = compose(embed_local_perm(shared, payload_base), p)
                # Phase application: X; U1(θ/π); X for left branch (tag=0)
                half_turns = theta / math.pi
                circ.X(tag_phys)
                circ.add_gate(OpType.U1, [half_turns], [tag_phys])
                circ.X(tag_phys)

                # Promote branch-accumulated global phases to exact-tag
                # relative phases on the tag qubit, in addition to the
                # PhasedPlusMap's own phase parameter above. Without this,
                # a GlobalPhase inside a branch would be silently dropped.
                if abs(left_branch_phase_ht) > 1e-10:
                    _emit_exact_tag_phase(circ, [tag_phys], 0, left_branch_phase_ht)
                if abs(right_branch_phase_ht) > 1e-10:
                    _emit_exact_tag_phase(circ, [tag_phys], 1, right_branch_phase_ht)

                if explain:
                    log.append(f"PhasedPlusMap(k=1, θ={theta:.4f}): {len(left_cmds)} left, "
                               f"{len(right_cmds)} right; "
                               f"left_branch_phase_ht={left_branch_phase_ht:.4f}, "
                               f"right_branch_phase_ht={right_branch_phase_ht:.4f} "
                               f"at offset {offset}")
                return

            # k >= 2: Strategy A — tag permutation sandwich
            half = 2 ** (k - 1)

            if n_left > half or n_right > half:
                # Strategy B: full unitary synthesis (same as PlusMap, plus phase)
                import numpy as np
                pw = payload_width(Plus(t.ty_left, t.ty_right))
                w = k + pw
                dim_pw = 2 ** pw

                _sb_f = compile(t.left)
                _sb_g = compile(t.right)
                U_f = logical_matrix(_sb_f.circuit, _sb_f.perm)
                U_g = logical_matrix(_sb_g.circuit, _sb_g.perm)
                # Invariant P: a width-0 branch contributes ONLY a scalar; the
                # identity fill below would discard it.
                _zf = np.exp(1j * np.pi * float(_sb_f.circuit.phase))
                _zg = np.exp(1j * np.pi * float(_sb_g.circuit.phase))
                dim = 2 ** w

                def _splat_phased(U_dst, U_src, n_blocks, off, dim_pw):
                    for b1 in range(n_blocks):
                        for b2 in range(n_blocks):
                            d_rs1, d_re1 = (off + b1) * dim_pw, (off + b1 + 1) * dim_pw
                            d_rs2, d_re2 = (off + b2) * dim_pw, (off + b2 + 1) * dim_pw
                            s_rs1, s_re1 = b1 * dim_pw, (b1 + 1) * dim_pw
                            s_rs2, s_re2 = b2 * dim_pw, (b2 + 1) * dim_pw
                            U_dst[d_rs1:d_re1, d_rs2:d_re2] = U_src[s_rs1:s_re1, s_rs2:s_re2]

                if n_left > half:
                    U_full = U_f.copy()
                    w_g = width(type_of(t.right)[0])
                    for tr in range(n_right):
                        tf = n_left + tr
                        rs, re = tf * dim_pw, (tf + 1) * dim_pw
                        U_full[rs:re, :] = 0
                        U_full[:, rs:re] = 0
                    if w_g == 0:
                        for tr in range(n_right):
                            tf = n_left + tr
                            rs, re = tf * dim_pw, (tf + 1) * dim_pw
                            U_full[rs:re, rs:re] = _zg * np.eye(dim_pw)
                    else:
                        _splat_phased(U_full, U_g, n_right, n_left, dim_pw)
                else:
                    U_full = np.eye(dim, dtype=complex)
                    w_f = width(type_of(t.left)[0])
                    if w_f == 0:
                        for tl in range(n_left):
                            rs, re = tl * dim_pw, (tl + 1) * dim_pw
                            U_full[rs:re, rs:re] = _zf * np.eye(dim_pw)
                    else:
                        _splat_phased(U_full, U_f, n_left, 0, dim_pw)
                    _splat_phased(U_full, U_g, n_right, n_left, dim_pw)

                # Apply phase e^{iθ} to all left tag blocks
                phase = np.exp(1j * theta)
                for tl in range(n_left):
                    rs, re = tl * dim_pw, (tl + 1) * dim_pw
                    U_full[rs:re, :] *= phase

                phys = [p.apply_new_to_old(offset + i) for i in range(w)]
                if w == 2:
                    from pytket.circuit import Unitary2qBox
                    box = Unitary2qBox(U_full)
                    circ.add_unitary2qbox(box, phys[0], phys[1])
                elif w == 3:
                    from pytket.circuit import Unitary3qBox
                    box = Unitary3qBox(U_full)
                    circ.add_unitary3qbox(box, phys[0], phys[1], phys[2])
                else:
                    raise NotImplementedError(
                        f"PhasedPlusMap full unitary for width {w} > 3 not yet supported")

                if explain:
                    log.append(f"PhasedPlusMap(k={k}, θ={theta:.4f}, Strategy B): "
                               f"n_left={n_left}, n_right={n_right}, w={w}")
                return

            dim = 2 ** k
            P_list = [None] * dim
            for i in range(n_left):
                P_list[i] = i
            for i in range(n_right):
                P_list[n_left + i] = half + i
            used_targets = set(v for v in P_list if v is not None)
            free_targets = sorted(set(range(dim)) - used_targets)
            j = 0
            for i in range(dim):
                if P_list[i] is None:
                    P_list[i] = free_targets[j]
                    j += 1
            P_tup = tuple(P_list)
            is_identity_P = (P_tup == tuple(range(dim)))

            tw_left = tw_fn(t.ty_left) if isinstance(t.ty_left, Plus) else 0
            tw_right = tw_fn(t.ty_right) if isinstance(t.ty_right, Plus) else 0

            # Step 1: Emit P
            if not is_identity_P:
                _emit_tag_perm_unitary(circ, p, P_tup, k, offset, explain, log)

            # Step 2: PlusMap_bit on MSB
            msb_phys = p.apply_new_to_old(offset)

            if left_cmds:
                # When a plan exists its placement is THE authority; only the
                # unplanned path falls back to the formula.
                if _sa_plan is not None:
                    _pl0 = _sa_plan.placements[0]
                    left_wm = lambda w, _q=_pl0: p.apply_new_to_old(
                        offset + _q.wire(w))
                else:
                    left_wm = lambda w, stw=tw_left: p.apply_new_to_old(
                        _sub_wire_to_full(w, stw, offset, k))
                _emit_controlled_branch(msb_phys, left_cmds, left_wm, anti=True)
            if right_cmds:
                if _sa_plan is not None:
                    _pl1 = _sa_plan.placements[1]
                    right_wm = lambda w, _q=_pl1: p.apply_new_to_old(
                        offset + _q.wire(w))
                else:
                    right_wm = lambda w, stw=tw_right: p.apply_new_to_old(
                        _sub_wire_to_full(w, stw, offset, k))
                _emit_controlled_branch(msb_phys, right_cmds, right_wm)

            # Promote branch-accumulated global phases to exact-tag relative
            # phases at each tag value the branch covers. After the P
            # permutation, left summands live at NEW tag values 0..n_left-1
            # and right at n_left..n_left+n_right-1. Emits ONLY when a
            # branch's `.phase` is non-trivial; the PhasedPlusMap's own
            # phase parameter has already been applied below.
            tag_qubits_all_pp = [p.apply_new_to_old(offset + i) for i in range(k)]
            if abs(left_branch_phase_ht) > 1e-10:
                for tag_value in range(n_left):
                    _emit_exact_tag_phase(circ, tag_qubits_all_pp, tag_value, left_branch_phase_ht)
            if abs(right_branch_phase_ht) > 1e-10:
                for tag_value in range(n_right):
                    # Same tag-base correction as PlusMap Strategy A above.
                    _emit_exact_tag_phase(circ, tag_qubits_all_pp, half + tag_value, right_branch_phase_ht)

            # Step 3: Emit P⁻¹
            if not is_identity_P:
                P_inv = [0] * dim
                for i in range(dim):
                    P_inv[P_tup[i]] = i
                _emit_tag_perm_unitary(circ, p, tuple(P_inv), k, offset, explain, log)

            # Phase application on left branch (tag ∈ left_set).
            # After Strategy A's tag permutation P, left summands occupy
            # NEW tag values 0..n_left-1. Phase EACH of them; a single
            # anti-control on the MSB is insufficient when n_left is not
            # a full 2^(k-1) block (e.g., asymmetric n_left=3, n_right=1).
            sum_ty = Plus(t.ty_left, t.ty_right)
            total_tag_bits = tw_fn(sum_ty)
            half_turns = theta / math.pi
            tag_qubits = [p.apply_new_to_old(offset + i) for i in range(total_tag_bits)]

            for tag_value in range(n_left):
                _emit_exact_tag_phase(circ, tag_qubits, tag_value, half_turns)

            if explain:
                log.append(f"PhasedPlusMap(k={k}, θ={theta:.4f}, Strategy A): "
                           f"n_left={n_left}, n_right={n_right} at offset {offset}")
            return

        # PhasedControl: phase-weighted n-ary control
        if isinstance(t, PhasedControl):
            from lang.types import tag_width
            import math

            arity = t.arity
            phases = t.phases  # List of angles in radians
            n_tag_bits = tag_width(t.dt_rep)

            # Convert radians to half-turns for pytket
            half_turns = [theta / math.pi for theta in phases]

            # Get the tag qubits once (same for every branch)
            tag_qubits = [p.apply_new_to_old(offset + i) for i in range(n_tag_bits)]

            # For each branch i, apply phase e^{iθᵢ} at tag basis state i,
            # using the big-endian helper (matching NPlusMap's convention).
            # This replaces the earlier little-endian expression and unifies
            # the tag-indexing convention across NPlusMap/PhasedPlusMap/PhasedControl.
            for branch_idx in range(arity):
                theta_ht = half_turns[branch_idx]
                # Skip if phase is effectively 1 (theta ≈ 0 mod 2π)
                if abs(theta_ht) < 1e-10 or abs(abs(theta_ht) - 2.0) < 1e-10:
                    continue
                _emit_exact_tag_phase(circ, tag_qubits, branch_idx, theta_ht)

            if explain:
                non_trivial = sum(1 for ht in half_turns if abs(ht) >= 1e-10 and abs(abs(ht) - 2.0) >= 1e-10)
                log.append(f"PhasedControl({t.name}, arity={arity}): {non_trivial} non-trivial phases on {n_tag_bits} tag bits at offset {offset}")
            return

        # Compact-closed: Cup and Cap (pure wiring, zero gates)
        if isinstance(t, Cup):
            # η_A : I → A ⊗ A* — allocates 2·width(A) wires, no gates
            if explain:
                log.append(f"Cup({t.ty}): pure wiring, 0 gates at offset {offset}")
            return

        if isinstance(t, Cap):
            # ε_A : A* ⊗ A → I — wire identification, no gates
            if explain:
                log.append(f"Cap({t.ty}): pure wiring, 0 gates at offset {offset}")
            return

        # Higher-order constructs (compiled via cup/cap wiring)
        if isinstance(t, FunVar):
            # Identity on function wires (A ⊗ B)
            if explain:
                log.append(f"FunVar '{t.name}': identity on {width(t.dom) + width(t.cod)} wires at offset {offset}")
            return

        if isinstance(t, Freeze):
            # a retained value leaves this scope deferred: its live context
            # lines are presented here as data (typed, in captured order)
            # and its pending commands and ports are recorded for the
            # enclosing block to re-host on the common boundary
            key = tuple(env[t.name])
            fc = fragments.get(key)
            if fc is None:
                raise ProvenanceError(
                    f"Freeze: {t.name!r} names no retained value")
            wires = _freeze_record(fc, t.leaf, width(t.ty), "Freeze")
            tmp = _fresh_name("frozen", set(env))
            _prev = _bind_ids(**{tmp: 1})
            try:
                return _go_body(Var(tmp, t.ty), offset, {**env, tmp: wires})
            finally:
                _unbind_ids(_prev)

        if isinstance(t, Export):
            # a coherent alternative exports imported scope state as data on
            # its result, so the block joins it on the common boundary and
            # the enclosing scope reads it back: the open cells of an
            # imported port table, or the extra a proxied provider produced
            if t.kind == "port":
                cells, start, w_ = ports[t.name]
                lines = [c for c in cells[start:start + w_] if c is not None]
                displaced = [l for j in range(w_)
                             for l in port_displaced.get((t.name, j), [])]
                lines = lines + displaced
                if len(lines) != width(t.ty):
                    raise ProvenanceError(
                        f"Export: the port table {t.name!r} presents "
                        f"{len(lines)} lines (open cells and displaced) for a "
                        f"{width(t.ty)}-wide view")
            elif t.kind == "extra":
                prox = proxies[t.name]
                ex = prox.exports[prox.index]
                if ex is None:
                    raise ProvenanceError(
                        f"Export: the alternative never called the provider "
                        f"of {t.name!r}")
                if isinstance(ex, _FragCont):
                    lines = _freeze_record(ex, t.leaf, width(t.ty), "Export")
                else:
                    lines = list(ex)
                    if len(lines) != width(t.ty):
                        raise ProvenanceError(
                            f"Export: the extra of {t.name!r} is "
                            f"{len(lines)} wide, not {width(t.ty)}")
            else:
                raise ProvenanceError(f"Export: unknown kind {t.kind!r}")
            if t.kind == "port":
                # The view of an imported port table leaves the alternative:
                # a cell still holding the line it was imported with is a
                # context binding the alternative routes out (its ingress);
                # a cell the alternative delivered into holds a line that
                # entered through the delivering cut, so presenting it here
                # adds no ingress (a projection of that cut's egress).
                _route_wires_to(lines, offset, "Export (port)")
                occ_p = _cur_occ[0]
                cut_p = _cut_ids[occ_p]
                init = imported_ports_init.get(t.name, [])
                factors_p = []
                for j, c in enumerate(cells[start:start + w_]):
                    if c is None or j >= len(init) or c != init[j] \
                            or int(c) in scope_consumed:
                        continue      # delivered, or consumed by a cut here
                    fid = f"scope-port:{cut_p}:{t.name}:{j}"
                    factors_p.append((ChartFactor(
                        factor_id=fid,
                        source=FactorSource((SourcePortRef(
                            ref=fid, origin_cut=cut_p,
                            path=("scope", "export", "port", t.name, str(j))),)),
                        name=f"{t.name}[{j}]", owner=cut_p, n_qubits=1,
                        codes=tuple(canonical_frame(_qubits_ty(1)).codes),
                        role="operand", logical=_qubits_ty(1)), (int(c),)))
                if not factors_p:
                    fid = f"scope-port:{cut_p}:{t.name}"
                    factors_p.append((ChartFactor(
                        factor_id=fid,
                        source=FactorSource((SourcePortRef(
                            ref=fid, origin_cut=cut_p,
                            path=("scope", "export", "port", t.name)),)),
                        name="I", owner=cut_p, n_qubits=0, codes=(0,),
                        role="operand", logical=Unit()), ()))
                _publish_retained_cut(occ_p, None, factors_p, lines, t.ty,
                                      "scope-export")
                return
            if t.kind == "extra":
                # The extra is a PROJECTION of the provider call's egress:
                # that call's cut consumed its inputs and issued these lines,
                # so presenting them here adds no ingress of its own (a
                # dimension-1 factor on no wire) and the result descends from
                # the call's receipt.
                _route_wires_to(lines, offset, "Export (extra)")
                occ_e = _cur_occ[0]
                cut_e = _cut_ids[occ_e]
                fid = f"scope-export:{cut_e}"
                origin = prox.export_cut if prox.export_cut is not None else cut_e
                unit = ChartFactor(
                    factor_id=fid,
                    source=FactorSource((SourcePortRef(
                        ref=fid, origin_cut=origin,
                        path=("scope", "export", "extra")),)),
                    name="I", owner=cut_e, n_qubits=0, codes=(0,),
                    role="operand", logical=Unit())
                _publish_retained_cut(occ_e, None, [(unit, ())], lines, t.ty,
                                      "scope-export")
                return
            tmp = _fresh_name("export", set(env))
            _prev = _bind_ids(**{tmp: 1})
            try:
                return _go_body(Var(tmp, t.ty), offset, {**env, tmp: lines})
            finally:
                _unbind_ids(_prev)

        if isinstance(t, Lam):
            # Lambda: λx:A. body : Γ → (A ⊸ B)
            # Per spec §4.4: Boundary exposure
            #
            # body : (Γ ⊗ A) → B is compiled with x:A bound to extra input wires.
            # Lambda repackages: C_{λx.body} : ⟦Γ⟧ → ⟦A⟧||⟦B⟧
            #
            # Output layout: [A_slot | B_slot] where:
            #   - A_slot (wires [offset..offset+wA)) = x (argument input)
            #   - B_slot (wires [offset+wA..offset+wA+wB)) = body output
            wA = width(t.dom)
            wB = width(t.cod)

            # Deferred mode: when compiled as a function VALUE (is_value=True),
            # don't compile the body — just reserve the wire layout [A_slot|B_slot].
            # The body will be compiled at Apply time via β-reduction.
            # This is essential for the trace model: body gates must fire AFTER
            # the argument data is in place, not on |0⟩.
            if is_value:
                # Record deferred Lam by its physical wire positions
                phys_wires = tuple(p.new_to_old[offset + i] for i in range(wA + wB))
                deferred_fns[phys_wires] = t
                if explain:
                    log.append(f"Lam '{t.name}' (deferred): wA={wA}, wB={wB} at offset {offset}, phys={phys_wires}")
                return

            # Check for open lambda: body has free variables from enclosing scope.
            # If so, we must bind x AFTER the context wires to avoid overlap.
            fv = _ordered_free_vars(t.body, frozenset({t.name}))
            ctx_w = sum(width(ty) for _, ty in fv)

            if ctx_w > 0:
                # Open lambda: context wires Γ occupy [offset..offset+ctx_w)
                # in the env. Bind x at [offset+ctx_w..offset+ctx_w+wA) to avoid
                # overlapping with Γ wires.
                x_phys = [p.new_to_old[offset + ctx_w + i] for i in range(wA)]
                new_env = {**env, t.name: x_phys}
                _prev_ids = _bind_ids(**{t.name: 1})
                _prev_port = ports.pop(t.name, None)
                if _continuation_touches(t.body, t.name) \
                        or t.name in _track_binders:
                    _port_bind(t.name, x_phys)

                # Compile body: it accesses both Γ (via env) and x
                try:
                    _a_body = go(t.body, offset, new_env)
                    _lam_effective_egress(t, _a_body)
                    if t.name in ports:
                        binder_ports[t.name] = ports[t.name]
                        # a continuation pairing touched this parameter: its
                        # slot is laid out from its ports
                        _lam_egress_by_ports(t.name, wA, wB, offset,
                                             f"Lam '{t.name}' (open, ports)")
                    else:
                        # Route to [A_slot | B_slot] output layout.
                        # After body: result at logical [offset..offset+wB).
                        # Same rotation as closed case: shift body output to B_slot.
                        total_width = wA + wB
                        if total_width > 0 and wB > 0:
                            local_perm = list(range(wB, total_width)) + list(range(wB))
                            step = embed_local_perm(WirePerm(total_width, local_perm), offset)
                            p = compose(step, p)
                            if explain:
                                log.append(f"Lam '{t.name}' (open): route to [A|B], wA={wA}, wB={wB}")
                finally:
                    _port_unbind(t.name, _prev_port)

                if explain:
                    log.append(f"Lam '{t.name}' (open): x phys={x_phys}, ctx_w={ctx_w}, "
                               f"B_slot at [{offset+wA}, {offset+wA+wB})")
                return

            # Closed lambda: x bound at [offset..offset+wA), no context overlap.
            x_phys = [p.new_to_old[offset + i] for i in range(wA)]
            new_env = {**env, t.name: x_phys}
            _prev_ids = _bind_ids(**{t.name: 1})
            _prev_port = ports.pop(t.name, None)
            if _continuation_touches(t.body, t.name) \
                    or t.name in _track_binders:
                _port_bind(t.name, x_phys)

            # Compile body with x bound
            try:
                _a_body = go(t.body, offset, new_env)
                _lam_effective_egress(t, _a_body)
                if t.name in ports:
                    binder_ports[t.name] = ports[t.name]
                    _lam_egress_by_ports(t.name, wA, wB, offset,
                                         f"Lam '{t.name}' (ports)")
                else:
                    # Route body output to B_slot:
                    # After body: result at [offset..offset+wB). Rotate to [A_slot | B_slot].
                    total_width = wA + wB
                    if total_width > 0 and wB > 0:
                        local_perm = list(range(wB, total_width)) + list(range(wB))
                        step = embed_local_perm(WirePerm(total_width, local_perm), offset)
                        p = compose(step, p)
                        if explain:
                            log.append(f"Lam '{t.name}': route body output to B_slot, wA={wA}, wB={wB}")
            finally:
                _port_unbind(t.name, _prev_port)

            if explain:
                log.append(f"Lam '{t.name}': x phys={x_phys} at offset {offset}, B_slot at [{offset+wA}, {offset+wA+wB})")
            return

        if isinstance(t, Apply):
            # Apply: f arg : B
            # Per spec §4.5: Boundary splicing / β-reduction
            #
            # f : ... → Arrow(A, B) produces [A_slot | B_slot] on output
            # arg : ... → A produces [A] on output
            # Apply connects (identifies) arg's A output with f's A_slot
            # Result is B_slot

            # Multi-level β-reduction for nested Apply chains. Apply(Apply(Lam(x,
            # Lam(y, body)), v1), v2) → body[v1/x, v2/y] without mixing β-reduce
            # and boundary-splicing at different levels (which causes wire
            # misalignment). Skipped when any inner Lam doesn't reference its
            # variable, to preserve deferred semantics (qswitch / select_2).
            reduced = _peel_apply_chain(t, term_env)
            if reduced is not None:
                # The cut is peeled away before emission, so this occurrence
                # has no AppCut boundary. Said explicitly, with the reason, so
                # it is not mistaken for a rule that failed to fire.
                _boundary_sink[_cur_occ[0]] = "appcut:peeled"
                go(_normalize(reduced), offset, env)
                return

            f_dom, f_cod = type_of(t.f)
            if not isinstance(f_cod, Arrow):
                raise TypeCheckError(f"Apply expects function type, got {f_cod}")

            A = f_cod.dom
            B = f_cod.cod
            wA = width(A)
            wB = width(B)

            # Try to find the underlying Lam for β-reduction.
            # This handles: Apply(Lam, arg), Apply(Var(f), arg) where f is a known Lam,
            # and Apply(Seq(Lam, Id), arg).
            lam = _find_lam(t.f, term_env)

            if lam is None and isinstance(t.f, Var):
                # A head bound to a RETAINED value (a capture continuation, an
                # exported extra, a retained provider result): connect and
                # flush, no β and no abstract-head splice.
                if t.f.name in env and tuple(env[t.f.name]) in fragments:
                    _fc_h = fragments[tuple(env[t.f.name])]
                    if _fc_h.hole_question or _fc_h.hole_answer:
                        _apply_retained_hole(_fc_h, t.arg, offset, env,
                                             f"Apply (retained '{t.f.name}')")
                        return
                    _apply_fragment(t, offset, env)
                    return
                # A call through a handled interface: run the provider.
                _hi = term_env.get(t.f.name)
                if isinstance(_hi, _HandledIface):
                    _apply_handled(t, _hi, offset, env)
                    return
            if lam is None and isinstance(t.f, Apply):
                # The head is itself a handled call whose result is a
                # higher-order value ((g x) f, (f x) y). A RETAINED result
                # (the provider's result pair holds a lambda) is connected
                # here: its hole to a function argument, or its data input
                # to a data argument. A PLACED callable (the provider's
                # result is computed by another function, so the answer is
                # that function's result port) is applied by the ordinary
                # cut below, which reads the head's bundle placement.
                _base_h = _spine_base(t.f)
                if _base_h is not None and isinstance(
                        term_env.get(_base_h.name), _HandledIface) \
                        and _contains_lolli(type_of(t.f)[1]) \
                        and _handled_call_retains_result(t.f):
                    _a_head = go(t.f, offset, env)
                    _cr_h = _a_head.continuation_result
                    if _cr_h is None or not isinstance(_cr_h.tree, RetainedResult):
                        raise ProvenanceError(
                            "Apply: the handled call's higher-order result was "
                            "expected retained but no retained record was issued")
                    _fc_h = fragments.get(tuple(_cr_h.tree.handle_key))
                    if _fc_h is None:
                        raise ProvenanceError(
                            f"Apply: the retained result "
                            f"{_cr_h.tree.value_id!r} names no retained value")
                    if isinstance(_fc_h.dom, Arrow):
                        _apply_retained_hole(_fc_h, t.arg, offset, env,
                                             "Apply (retained result)")
                    else:
                        pending_fragments.remove(_fc_h)
                        fragments.pop(_fc_h.carrier, None)
                        _apply_fragment_fc(_fc_h, t.arg, offset, env,
                                           "Apply (retained result)")
                    return
            if lam is None and isinstance(t.arg, Var) \
                    and isinstance(term_env.get(t.arg.name), _HandledIface):
                # An interface handed to an abstract head: connect it to the
                # head's typed ports (the family pairing on that interface).
                _hd = _open_neutral_ports(t.f, offset, env)
                if _hd is not None:
                    _hn, _hlo, _ = _hd
                    _connect_interface_to_ports(term_env.pop(t.arg.name), _hn,
                                                _hlo, A, offset, env)
                    _res = _port_lines(_hn, _hlo + wA, wB)
                    if any(w is None for w in _res):
                        raise ProvenanceError(
                            f"Apply: the head {_hn!r} has no result port left")
                    _route_wires_to(_res, offset, "Apply (interface to ports)")
                    _boundary_sink[_cur_occ[0]] = "appcut:interface-delivery"
                    return

            if lam is not None:
                # β-reduction: compile arg (with deferred Lam bodies), then body
                # Arg compiled as value: Lam bodies within the arg are deferred
                # and registered in term_env for inner Apply β-reduction.
                _a_arg = go(t.arg, offset, env, is_value=True)
                # Register arg term in term_env for LetPair propagation --
                # LEXICALLY: the binding lives for the body compile alone,
                # and any shadowed sibling entry is restored afterwards.
                _had_te = lam.name in term_env
                _prev_te = term_env.get(lam.name)
                term_env[lam.name] = t.arg
                # Bind x to the argument wires (physical positions for perm stability)
                x_phys = [p.new_to_old[offset + i] for i in range(wA)]
                new_env = {**env, lam.name: x_phys}
                _prev_ids = _bind_ids(**{lam.name: 1})
                try:
                    _a_body = go(lam.body, offset, new_env)
                    # ---- THE SUBSTITUTION CUT, recorded where it happens --
                    #
                    # Beta reduction eliminates the Apply cut by
                    # SUBSTITUTION: the prepared argument's recorded egress
                    # is what the binder receives. TWO INDEPENDENT typed
                    # records meet in the certificate -- the lambda's own
                    # domain annotation and the argument artifact's recorded
                    # output -- and the owner is the one actually installed
                    # for the binder, checked against the environment while
                    # the binding is still live.
                    _occ = _cur_occ[0]
                    _subst = BetaSubstitution(
                        binder=lam.name,
                        owner_id=_binder_ids.get(lam.name),
                        binder_logical=lam.dom,
                        arg_logical=(_a_arg.output_frame.logical
                                     if _a_arg.output_frame is not None
                                     else None),
                        x_phys=tuple(x_phys),
                        arg_cut=_a_arg.cut_id,
                        arg_egress_wires=tuple(_a_arg.egress_wires),
                        at_cut=_cut_ids[_occ])
                    _subst.check_installed(_binder_ids.get(lam.name),
                                           f"Apply (beta '{lam.name}'): ")
                finally:
                    _unbind_ids(_prev_ids)
                    if _had_te:
                        term_env[lam.name] = _prev_te
                    else:
                        term_env.pop(lam.name, None)
                _subst_sink[_occ] = _subst
                # ---- THE BOUNDARY, built COMPOSITIONALLY ------------------
                #
                # The external negative boundary is the prepared argument
                # artifact's EXACT ingress boundary -- the function value's
                # own layout coordinates between the real inputs are a
                # dimension-1 factor there, internal, and never advertised
                # as external input padding. The external positive boundary
                # is the compiled body artifact's EXACT egress boundary.
                # Neither is rebuilt from type_of, a width, an offset, a
                # canonical frame or code geometry.
                _sb_a, _sb_b = (_a_arg.selected_boundary,
                                _a_body.selected_boundary)
                _reg_now = len(p.new_to_old)

                def _beta_lift(chart, art, side, label):
                    """A premise-LOCAL chart lifted into ambient space from
                    the child artifact's own recorded placement, its lifted
                    factor carrying the child's recorded occurrence -- so
                    finalisation keeps the derived boundary instead of
                    silently replacing it with a frame default."""
                    if chart.space == "ambient":
                        return chart
                    wires = tuple(art.ingress_wires if side == "ingress"
                                  else art.egress_wires)
                    _cr = _child_root(art, side)
                    _port = SourcePortRef(
                        ref=str(art.cut_id), origin_cut=art.cut_id,
                        path=("beta", side),
                        root=_link(_cr if _cr is not None else art.cut_id,
                                   side))
                    return _lift_chart(chart, wires, _reg_now, label,
                                       port=_port)

                _ing = _beta_lift(_sb_a.ingress, _a_arg, "ingress", "beta^-")
                _egr = _beta_lift(_sb_b.egress, _a_body, "egress", "beta^+")
                _boundary_sink[_occ] = SelectedBoundary(
                    ingress=_ing, egress=_egr,
                    origin="appcut:beta", authority=DERIVED)
                # The premises' own recorded faces and interfaces travel
                # with their boundaries, recut at this occurrence. An
                # EXHAUSTIVE atomic face over a lift's single factor is
                # matched by the recorded exhaustiveness -- the lift minted
                # its own id after the face was issued -- exactly the
                # convention seq_cut validates by.
                def _beta_face(face, chart, pol, nm):
                    if face is None:
                        return None
                    face = face.recut(_cut_ids[_occ], pol)
                    if chart.route is not None and face.whole_chart and \
                            len(chart.route.parts) == 1:
                        g = chart.route.parts[0]
                        if not same_ordered_codes(face.codes, g.codes):
                            raise TypeCheckError(
                                f"{nm}the exhaustive face records "
                                f"{len(face.codes)} states but the lifted "
                                f"premise's one factor has {len(g.codes)}, "
                                f"or different codes")
                        # the face FOLLOWS the factor: re-expressed onto the
                        # lift's own recorded identity and placement
                        face = _dc_replace(
                            face, factor_ids=(g.factor_id,),
                            placement=tuple(chart.route.placements[0]),
                            role=g.role, logical=g.logical,
                            descriptor=g.descriptor, whole_chart=False)
                    face.check_against(chart, _cut_ids[_occ], nm)
                    return face

                _bf_in = _beta_face(_a_arg.ingress_face, _ing, "ingress",
                                    "Apply (beta) ingress face: ")
                _bf_out = _beta_face(_a_body.egress_face, _egr, "egress",
                                     "Apply (beta) egress face: ")
                # The EFFECTIVE frames, placements and interface records
                # follow the same authorities, PER SIDE, whenever the
                # premise's chart is expressed in this register: the
                # argument's own ingress chart on its recorded arrival, the
                # body's own egress on its recorded exit. A premise-local
                # chart keeps the existing defaults -- its boundary above
                # still composes, and nothing is widened or reconstructed
                # to force a record. The egress frame keeps the existing
                # effective propagation; finalisation transports it exactly
                # once.
                _ch_in = _sb_a.ingress
                _in_wires = tuple(_a_arg.ingress_wires)
                _iface_in = _a_arg.ingress_interface
                _placement_sink[_occ] = _in_wires
                _egress_sink[_occ] = tuple(_a_body.egress_wires)
                if _ch_in.space == "ambient" and \
                        _ch_in.n_qubits == len(p.new_to_old):
                    # The closed function-value layout inside the argument
                    # is PRESERVED as a residual port: every factor of the
                    # argument's recorded Par schedule whose recorded type
                    # presents exactly one state occupies its coordinates
                    # without external input, and the effective frame says
                    # so -- with the factor's own type, owner and origin,
                    # never a port invented from widths or fixed bits.
                    _fn_ports = ()
                    if _ch_in.route is not None:
                        _fn_ports = tuple(
                            Port(name="fn_layout", logical=f.logical,
                                 wires=tuple(pl), role="residual",
                                 owner_id=f.owner,
                                 origin_cut=(f.source.refs[0].origin_cut
                                             if f.source is not None
                                             and f.source.refs else None))
                            for f, pl in zip(_ch_in.route.parts,
                                             _ch_in.route.placements)
                            if pl and f.logical is not None
                            and semantic_dim(f.logical) == 1)
                    _frame_in_override[_occ] = Frame(
                        logical=(_a_arg.input_frame.logical
                                 if _a_arg.input_frame is not None else None),
                        n_qubits=_ch_in.n_qubits,
                        codes=_ch_in.codes, label="beta^-",
                        ports=_fn_ports)
                    _route_in = _ch_in.route
                    if (_route_in is not None
                            and (_route_in.reconstructible
                                 or isinstance(_route_in, JoinRoute))):
                        # The complete ambient chart follows the recorded
                        # factor placements, including fixed residuals. A
                        # Pair's entry slot can still name other bindings.
                        _in_wires = tuple(w for place in _route_in.placements
                                          for w in place)
                        _published = interface_from_frame(
                            _frame_in_override[_occ], _in_wires, _reg_now,
                            cut_id=_a_arg.cut_id, polarity="ingress",
                            where="Apply (beta) argument ingress: ")
                        if (_iface_in is not None
                                and _iface_in.ordered_wires == _in_wires
                                and _iface_in.local_codes == _published.local_codes):
                            _published = _dc_replace(
                                _published, origin_cut=_iface_in.origin_cut)
                        _iface_in = _published
                elif _a_arg.input_frame is not None:
                    # A premise-local ingress: the argument's own recorded
                    # input frame IS the authority -- never the Apply's
                    # canonical function-layout frame, whose binder-slot
                    # coordinates are internal.
                    _frame_in_override[_occ] = _a_arg.input_frame

                if _bf_in is None and _ing.route is not None:
                    _bf_in = _whole_premise_face(
                        _ing, _iface_in, _cut_ids[_occ], "ingress",
                        "Apply (beta) issued ingress face: ")
                _face_sink[_occ] = (_bf_in, _bf_out)

                _ch_out = _sb_b.egress
                _iface_pair = (
                    ((_in_wires, _iface_in)
                     if _ch_in.space == "ambient"
                     and _ch_in.n_qubits == len(p.new_to_old)
                     else (None, None)),
                    ((tuple(_a_body.egress_wires), _a_body.egress_interface)
                     if _ch_out.space == "ambient"
                     and _ch_out.n_qubits == len(p.new_to_old)
                     else (None, None)))
                if _iface_pair != ((None, None), (None, None)):
                    _interface_sink[_occ] = _iface_pair
                if explain:
                    log.append(f"Apply (β-reduce '{lam.name}'): arg;body, x phys={x_phys}")
                return

            # ---- Canonical-form precondition, BEFORE any emission ---------
            #
            # The reference emitter is defined on canonical normal
            # derivations, in which an application's head is a neutral
            # variable spine. A head like
            #
            #     Seq(Var h, WireIdentity, TwistTen, WireIdentity)
            #
            # typechecks and reaches here, but it relabels the head's own
            # bundle, so its residual boundary is not the resource it was at
            # the cut -- Y_B^- and Y_B^+ genuinely part company and the
            # selected boundary leaks. Part H does not widen to cover such a
            # head; it refuses it, and the source/NF layer is what guarantees
            # one never arrives.
            #
            # Checked here -- after the beta/Lam cases are ruled out, and
            # before the argument, the head, or the circuit is touched -- so
            # the refusal costs no emission and leaves nothing half-built.
            if not _is_neutral_spine(t.f):
                raise UnsupportedFrame(
                    f"AppCut requires a canonical neutral variable spine as "
                    f"its head (neutral ::= Var | Apply(neutral, "
                    f"normal_argument)), but this head is "
                    f"{type(t.f).__name__}. The reference emitter is defined "
                    f"on canonical normal derivations; normalize the term "
                    f"before compiling it.")

            # General case: full boundary splicing with function layout
            # 1. Compile arg at offset - fills A_slot wires
            # 2. Compile f at offset - f's body operates on A_slot, B_slot is result
            # 3. Result is on B_slot: [offset+wA..offset+wA+wB)

            # ---- typed ports: does a continuation pairing touch this cut? --
            # A tracked head or a tracked argument (a view of a captured
            # operand, or a parameter already connected to one) makes the
            # other side tracked too, so the Lam egress of either binder can
            # lay its slot out from its ports.
            _base_f = _spine_base(t.f)
            _base_a = _spine_base(t.arg)
            _arg_tracked = (_base_a is not None and _base_a.name in ports)
            _head_tracked = (_base_f is not None and _base_f.name in ports)
            if _arg_tracked and not _head_tracked and _base_f is not None \
                    and _base_f.name in env and not _is_handle(env[_base_f.name]):
                _port_bind(_base_f.name, env[_base_f.name])
                _head_tracked = True
            if _head_tracked and not _arg_tracked and _base_a is not None \
                    and _base_a.name in env and not _is_handle(env[_base_a.name]):
                _port_bind(_base_a.name, env[_base_a.name])
                _arg_tracked = True
            _keep_ports.update(n for n in (
                _base_a.name if _base_a is not None else None,
                _base_f.name if _base_f is not None else None) if n)

            # Compile arg first - produces A on wires [offset..offset+wA)
            # This fills the A_slot that f will read from
            _abstract_head = (
                isinstance(t.f, Var) and t.f.name in env
                and not _is_handle(env[t.f.name])
                and not isinstance(term_env.get(t.f.name), _HandledIface)
                and len(env[t.f.name]) == wA + wB)
            if _abstract_head and isinstance(t.arg, Lam):
                # An eager lambda operand of an abstract head is a function
                # VALUE handed to that head: it is retained as a fragment and
                # realized on the head's own domain slot below, exactly as a
                # retained value `r k` is -- never drawn onto whatever lines
                # happen to sit at the operand's slot.
                fc_op = _retain_lambda_handle(
                    t.arg, env, where="Apply (lambda operand)",
                    label=f"operand of {t.f.name}")
                _hname = f"%operand{_cur_occ[0]}"
                env = {**env, _hname: list(fc_op.carrier)}
                t = Apply(t.f, Var(_hname, type_of(t.arg)[1]))
            if isinstance(t.arg, Var) and _abstract_head \
                    and t.arg.name in env and _is_handle(env[t.arg.name]) \
                    and tuple(env[t.arg.name]) in fragments:
                # a retained value handed to an abstract head: realized on
                # the head's own domain slot, as the eager lambda operand
                # is, so the head's question line is the value's input
                _operand_carrier[0] = tuple(env[t.f.name][:wA])
            _a_arg = go(t.arg, offset, env)
            _operand_carrier[0] = None
            # the operand's lines, read BEFORE the head's routing moves them
            _arg_lines = [p.new_to_old[offset + i] for i in range(wA)]

            # Compile f - operates on wires [offset..offset+wA+wB)
            # f's A_slot is [offset..offset+wA), B_slot is [offset+wA..offset+wA+wB)
            # For Lam, the body+swap makes B_slot contain the result
            _a_fun = go(t.f, offset, env)
            _keep_ports.difference_update(n for n in (
                _base_a.name if _base_a is not None else None,
                _base_f.name if _base_f is not None else None) if n)

            if _head_tracked:
                _hd = _spine_head(t.f)
                if _hd is not None:
                    _hn, _hlo, _hty = _hd
                    _sp = _spine_head(t.arg) if _arg_tracked else None
                    if _sp is not None:
                        _src = _side_of(_sp[0], _sp[1])
                    else:
                        _src = _Side(lines=_arg_lines)
                    _deliver(A, _side_of(_hn, _hlo), _src,
                             identify=_is_neutral_spine(t.arg))

            # After f: result is on B_slot [offset+wA..offset+wA+wB)
            # But Apply's output type is B (width wB), so we need to
            # route B_slot to [offset..offset+wB)
            #
            # This is the inverse of Lam's routing.
            # Lam did: rotate left by wB (body output [0..wB) → [wA..wA+wB))
            # Apply undoes: rotate right by wB (B_slot [wA..wA+wB) → [0..wB))
            # ---- AppCut selected boundary --------------------------------
            #
            #     B_hy^+-  =  (r_1^+-)^-1 [ S_y^+- (x) Y_B^+- ]
            #
            # The head is CONSUMED: it contributes no factor and no residual
            # port. What is retained is the operand package S_y and the
            # residual result boundary Y_B, operand first.
            #
            # THE TWO POLARITIES ARE BUILT SEPARATELY, from the two premises'
            # OWN recorded schedules -- never one snapshot reused:
            #
            #   S_y^-  the argument's ingress chart on its ingress placement
            #   S_y^+  the argument's egress  chart on its egress  placement
            #   Y_B^-  the head bundle's ingress placement, B half
            #   Y_B^+  the head bundle's egress  placement, B half
            #
            # A structural relabeller (TwistTen, DistR, Seq, Lam) reorders a
            # premise's ingress placement relative to its egress placement,
            # so these are four distinct tuples in general.
            #
            # Y_B's CODES are the canonical boundary of the residual type B,
            # read off the head's own Arrow type; the same codes on both
            # polarities is what yank_B says, while the two PLACEMENTS stay
            # independent. Nothing is read from `env` here, nothing is
            # inferred from widths, varying bits or a matrix fit, and the
            # operand's syntax is never inspected.
            _reg = len(p.new_to_old)   # `n` is shadowed inside this emitter
            _sb_arg = _a_arg.selected_boundary
            if _sb_arg is None:
                raise TypeCheckError(
                    "Apply: the AppCut boundary needs the argument's "
                    "selected boundary, which was not recorded")
            _yank_B = canonical_frame(B, label="Y_B")
            if _yank_B.n_qubits != wB:
                raise TypeCheckError(
                    f"Apply: the canonical boundary of B is "
                    f"{_yank_B.n_qubits} qubits but the B interface is {wB} "
                    f"wide")
            def _head_bundle_wires(side, rec):
                """The ambient wires carrying the head's A-oB bundle.

                Two recorded sources for the SAME thing, in canonical bundle
                order, so `[wA:]` is the residual boundary either way:

                  * the head artifact's own placement, when it records one
                    shaped like the bundle (a variable head does);
                  * when the head is itself an application, the placement of
                    its route's TERMINAL RESIDUAL factor -- identified by its
                    recorded role, never by position or dimension -- which is
                    the residual boundary of its result type, i.e. this
                    bundle.

                Nothing else is consulted. A head that records neither is an
                unreached case and says so.
                """
                if len(rec) == wA + wB:
                    return tuple(rec)
                _ch = _head_chart(side)
                if _ch is not None and _ch.route is not None \
                        and _ch.route.reconstructible and _ch.route.is_spine():
                    _res = _ch.route.residual
                    _i = _ch.route.parts.index(_res)
                    _pl = _ch.route.placements[_i]
                    if len(_pl) == wA + wB:
                        return tuple(_pl)
                raise TypeCheckError(
                    f"Apply: the head's {side} bundle placement is not "
                    f"recorded -- its own placement names {len(rec)} wires "
                    f"for a {wA}+{wB} bundle, and it carries no spine route "
                    f"whose terminal residual is that bundle. The residual "
                    f"boundary Y_B cannot be split off it")

            def _head_chart(side):
                _sb_f = _a_fun.selected_boundary
                if _sb_f is None:
                    return None
                return _sb_f.ingress if side == "ingress" else _sb_f.egress

            def _prefix(side):
                """The head spine's ACCUMULATED operand factors, with their
                recorded placements on THIS polarity.

                    B_j^+- = (r_j^+-)^-1 [S_1 (x) ... (x) S_j (x) Y_Tj]

                so an application keeps every operand factor its head already
                accumulated, and replaces only the head's terminal residual
                Y_{A-oB} with its own result residual Y_B. A Var head has no
                prefix. Discarding the prefix would give S_y (x) Y_B, which
                is a DIFFERENT chart that can have the same dimension.
                """
                ch = _head_chart(side)
                if ch is None or ch.route is None or not ch.route.parts:
                    return (), ()                 # a variable head: no prefix
                rt = ch.route
                if not (rt.reconstructible and rt.is_spine()):
                    raise TypeCheckError(
                        f"Apply: the head records a {side} boundary that is "
                        f"not a canonical spine, so its operand prefix "
                        f"cannot be carried")
                # The terminal residual is replaced only when its RECORDED
                # logical type is the head's own arrow type. Equal dimension
                # is not evidence: S_h (x) Y_Endo and S_h (x) S_y (x) Y_Q are
                # both dimension 16. The guard is a pure function so it can
                # be tested directly rather than only through a mutation no
                # reachable derivation exercises.
                res = check_spine_residual(rt, f_cod, "Apply")
                keep = tuple((f, pl) for f, pl in zip(rt.parts, rt.placements)
                             if f is not res)
                return tuple(f for f, _ in keep), tuple(pl for _, pl in keep)

            _reg = len(p.new_to_old)   # `n` is shadowed inside this emitter
            _sb_arg = _a_arg.selected_boundary
            if _sb_arg is None:
                raise TypeCheckError(
                    "Apply: the AppCut boundary needs the argument's "
                    "selected boundary, which was not recorded")
            _yank_B = canonical_frame(B, label="Y_B")
            if _yank_B.n_qubits != wB:
                raise TypeCheckError(
                    f"Apply: the canonical boundary of B is "
                    f"{_yank_B.n_qubits} qubits but the B interface is {wB} "
                    f"wide")
            _head_in = _head_bundle_wires("ingress", _a_fun.ingress_wires)
            _head_out = _head_bundle_wires("egress", _a_fun.egress_wires)

            def _arg_root(chart, art, side):
                """WHICH root this argument serves, from records only.

                A constructor-issued LetPair-facing face is asked first: it
                names the argument result inside a chart that may also carry
                operand-prefix factors. Failing that, the whole chart may
                transport one unambiguous link. A bound Var that merely
                ROUTED a binding says so in its RoutingOnly certificate. If
                none of those records answers, this refuses rather than
                picking whichever of the branch's roots is in scope.
                """
                r = None
                face = (getattr(art, "letpair_ingress_face", None)
                        if side == "ingress"
                        else getattr(art, "letpair_egress_face", None))
                if face is not None:
                    face.check_against(
                        chart, art.cut_id, f"Apply argument {side}: ")
                    if chart.route is not None:
                        by_id = {factor.factor_id: factor
                                 for factor in chart.route.parts}
                        presenters = tuple(
                            by_id[factor_id]
                            for factor_id in face.factor_ids)
                        roots = {
                            ref.root
                            for factor in presenters
                            if factor.source is not None
                            for ref in factor.source.refs
                        }
                        roots.discard(None)
                        if len(roots) > 1:
                            raise TypeCheckError(
                                f"Apply: the argument's {side} result face "
                                f"records several roots "
                                f"{sorted(map(str, roots))}")
                        r = roots.pop() if roots else None
                if r is None:
                    r = _recorded_root(chart)
                if r is None:
                    cert = getattr(art, "routing", None)
                    if cert is not None and cert.owner_id is not None:
                        r = cert.owner_id
                if r is None:
                    sb = getattr(art, "selected_boundary", None)
                    if sb is not None and not isinstance(sb, str):
                        r = _recorded_root(sb.ingress if side == "ingress"
                                           else sb.egress)
                # Whatever the record gave, it reaches a root by the SAME
                # rule the head does. An argument is not special.
                return _link(r, side) if r is not None else \
                    _roots.get(("payload", side))

            def _consumer_root(side):
                """The port that CONSUMES this spine's operands: the head
                variable's occurrence.

                The head is consumed at the cut, and what its consumption
                leaves on the boundary belongs to IT: at ingress the result
                port's face is the head bundle's B half at entry, and at
                egress the operand faces hold what the consumed head took.
                A Var head records its occurrence directly -- the binding its
                RoutingOnly certificate routed, or failing that its own
                minted occurrence, introduced inside this compilation -- and
                the handed-down record maps it: a captured binding is fibre,
                an internal occurrence is what this compilation computes, and
                outside any branch there is no record and the link stays
                absent. A spine head already recorded the same port on ITS
                egress operand factors, so it is READ BACK from that record,
                never re-derived from the head's syntax.
                """
                ch = _head_chart(side)
                if ch is None or ch.route is None or not ch.route.parts:
                    _cr = _child_root(_a_fun, side)
                    return _link(_cr if _cr is not None else _a_fun.cut_id,
                                 side)
                if side != "egress":
                    # The ingress residual of a spine head is INHERITED from
                    # the head's own terminal residual, so this path has no
                    # caller; a new one must say what it wants first.
                    raise TypeCheckError(
                        f"Apply: the consumer root of a spine head is only "
                        f"read back at egress, not {side}")
                roots = {r.root for f in ch.route.parts
                         if f.role == "operand" and f.source is not None
                         for r in f.source.refs}
                roots.discard(None)
                if len(roots) > 1:
                    raise TypeCheckError(
                        f"Apply: the head's {side} spine records operands "
                        f"consumed by several roots "
                        f"{sorted(map(str, roots))}; one spine has one "
                        f"consuming head")
                return roots.pop() if roots else None

            def _operand_factor(chart, wires, side, root=None):
                """The operand premise as ONE factor, on ONE polarity.

                A premise-local chart is placed at the argument artifact's
                own recorded placement for THIS polarity. A nested chart is
                already AMBIENT, and is localised from its own recorded
                scatter schedule -- its support is the wires that schedule
                names, never "the whole register" and never the wires whose
                bits happen to vary.
                """
                if chart.space == "ambient":
                    return localize_scatter(chart)
                if len(wires) != chart.n_qubits:
                    raise TypeCheckError(
                        f"Apply: the operand's {side} chart is "
                        f"{chart.n_qubits} qubits but its recorded {side} "
                        f"placement names {len(wires)} wires {wires}")
                return chart.n_qubits, tuple(chart.codes), tuple(wires)

            def _appcut_side(label, arg_chart, arg_wires, head_wires, side):
                # Every premise is NAMESPACED: an accumulated operand, the new
                # operand and the residual each address their own local wire 0
                # without collision. Only the ambient pullback can collide,
                # and par_then_repart refuses it when it does.
                pre_f, pre_pl = _prefix(side)
                # WHERE THE RESULT PORT COMES FROM.
                #
                # An application consumes its head's terminal residual, so
                # when the head records a spine the result residual descends
                # from that port. A VARIABLE head records no spine: it
                # displays no residual port to inherit, so this rule ISSUES
                # the result occurrence itself, minted from the derivation's
                # own scope. That is a derivation-issued port, not a recovery
                # from a missing one -- the Apply is where that result first
                # exists.
                _hc = _head_chart(side)
                _head_res_ref = None
                if _hc is not None and _hc.route is not None \
                        and _hc.route.parts:
                    _hr = _hc.route.parts[-1]
                    if _hr.source is None:
                        raise TypeCheckError(
                            f"Apply: the head's {side} spine records a "
                            f"terminal residual {_hr.name!r} with no source "
                            f"port, so the result cannot inherit it")
                    _head_res_ref = _hr.source.refs[-1]
                else:
                    # The result occurrence is minted per polarity, and each
                    # side links to the port its FACE actually descends from:
                    # at ingress those coordinates hold the consumed head's
                    # B half, so the ingress face descends from the head's
                    # own occurrence; at egress the result first exists here
                    # and serves this compilation's issued egress root.
                    _head_res_ref = SourcePortRef(
                        ref=_prov.fork().owner(),
                        origin_cut=_cut_ids[_cur_occ[0]],
                        path=("apply", "result", "issued", side),
                        root=(_consumer_root(side) if side == "ingress"
                              else _roots.get(("payload", side))))
                _nq, _codes, _wires = _operand_factor(
                    arg_chart, arg_wires, side,
                    root=_arg_root(arg_chart, _a_arg, side))
                # The operand's two faces descend from two different ports:
                # at ingress the argument arrives, resolved through ITS OWN
                # record; at egress its coordinates hold what the consumed
                # head took, so the egress face descends from the head's
                # occurrence -- captured head, carried context; internal
                # head, this compilation's own computation.
                new_operand = ChartFactor(
                    factor_id=f"spine-operand:{_a_arg.cut_id}",
                    source=FactorSource((SourcePortRef(
                        ref=str(_a_arg.cut_id), origin_cut=_a_arg.cut_id,
                        path=("apply", "argument", side),
                        root=(_arg_root(arg_chart, _a_arg, side)
                              if side == "ingress"
                              else _consumer_root(side))),)),
                    name="S_y", owner=_a_arg.cut_id,
                    n_qubits=_nq, codes=_codes,
                    role="operand", logical=A)
                residual = ChartFactor(
                    factor_id=f"spine-residual:{_cut_ids[_cur_occ[0]]}",
                    source=FactorSource((_head_res_ref,)),
                    name="Y_B", owner=_cut_ids[_cur_occ[0]],
                    n_qubits=_yank_B.n_qubits,
                    codes=tuple(_yank_B.codes),
                    role="residual", logical=B)
                factors = pre_f + (new_operand, residual)
                places = pre_pl + (_wires, tuple(head_wires[wA:]))
                rep, places = scatter_repart(places, _reg)
                ch = par_then_repart(factors, rep, _reg, label,
                                     placements=places, kind="scatter")
                ch.validate_joint()
                return ch

            _ac_ing = _appcut_side("r_1^-", _sb_arg.ingress,
                                   _a_arg.ingress_wires,
                                   _head_in, "ingress")
            _ac_egr = _appcut_side("r_1^+", _sb_arg.egress,
                                   _a_arg.egress_wires,
                                   _head_out, "egress")
            _boundary_sink[_cur_occ[0]] = SelectedBoundary(
                ingress=_ac_ing, egress=_ac_egr,
                origin="appcut", authority=DERIVED)

            # ISSUE the neutral spine's LetPair-FACING result-port
            # authority: a tensor elimination of this Apply consumes only
            # the terminal residual (operands survive as prefix). Named by
            # recorded identity, into the DEDICATED LetPair channel so the
            # Seq whole-premise presentation is untouched.
            def _appcut_result_face(chart, pol):
                r = chart.route
                if r is None or not r.is_spine():
                    return None
                res = r.residual
                idx = r.parts.index(res)
                place = tuple(r.placements[idx])
                return CutFace(
                    factor_ids=(res.factor_id,), polarity=pol,
                    cut_id=_cut_ids[_cur_occ[0]],
                    origin_cut=_cut_ids[_cur_occ[0]],
                    codes=tuple(res.codes), placement=place,
                    labels=tuple(range(len(res.codes))),
                    n_labels=len(res.codes), alphabet=tuple(res.codes),
                    interface_wires=place,
                    fibre_sizes=tuple([1] * len(res.codes)),
                    role=res.role, logical=res.logical,
                    whole_chart=False)

            _letpair_face_sink[_cur_occ[0]] = (
                _appcut_result_face(_ac_ing, "ingress"),
                _appcut_result_face(_ac_egr, "egress"))

            # ---- Egress routing by RECORDED roles ----------------------------
            #
            # The application's exit publishes the recorded RESULT followed by
            # the recorded OPERAND, each on its own recorded placement. The
            # old flat slot rotation read the head's A-half in the head's slot
            # order instead; for a function-valued operand compiled onto that
            # slot (`a (λy. H y)`) the operand's own [P | Q] order is the
            # reverse of the slot's, so the rotation published the answer on
            # a.P. With the recorded operand order the enclosing Lam puts the
            # answer at a.Q -- the same chart capture + continuation and the
            # resumption connect (handoff §6). Scope: a bare neutral VARIABLE
            # head with an arrow operand and no accumulated prefix; the rule
            # is selected by typed ownership, never by wire numbers alone:
            #   * the egress route has exactly the new operand and the
            #     terminal residual, by recorded role;
            #   * the operand factor is owned by the argument artifact, typed
            #     A, with A's canonical codes, on the argument's recorded
            #     egress placement;
            #   * the residual is typed B (check_spine_residual) on the head
            #     bundle's recorded B half;
            #   * the argument's recorded ingress is the head's recorded A
            #     half (the value was compiled onto the head's own carrier),
            #     the placements are disjoint and of the right widths.
            # Longer spines (accumulated operand factors) keep the rotation
            # until their own rule is checked separately.
            _rt = _ac_egr.route
            _routed_by_role = False
            if isinstance(t.f, Var) and isinstance(A, Arrow) \
                    and _rt is not None and len(_rt.parts) == 2:
                _ops = [(f, pl) for f, pl in zip(_rt.parts, _rt.placements)
                        if f.role == "operand"]
                _res_f = check_spine_residual(_rt, B, "Apply egress")
                _res_pl = tuple(_rt.placements[_rt.parts.index(_res_f)])
                if len(_ops) == 1:
                    _opf, _op_pl = _ops[0]
                    _op_pl = tuple(_op_pl)
                    # Ingress correspondence is ORDERED and against the head's
                    # recorded INGRESS A half: the operand was compiled onto
                    # exactly those lines in that order (a transported ingress
                    # would need its own typed evidence). The canonical-code
                    # check belongs to egress; ingress uses its selected
                    # alphabet.
                    if (_opf.owner == _a_arg.cut_id and _opf.logical == A
                            and tuple(_opf.codes)
                            == tuple(canonical_frame(A).codes)
                            and len(_op_pl) == wA and len(_res_pl) == wB
                            and _op_pl == tuple(_a_arg.egress_wires)
                            and tuple(_a_arg.ingress_wires) == tuple(_head_in[:wA])
                            and set(_op_pl) == set(_head_out[:wA])
                            and _res_pl == tuple(_head_out[wA:])
                            and not (set(_op_pl) & set(_res_pl))):
                        _route_wires_to(list(_res_pl) + list(_op_pl), offset,
                                        "Apply: egress by recorded roles")
                        _routed_by_role = True

            total_width = wA + wB
            if not _routed_by_role and total_width > 0 and wB > 0:
                # Inverse rotation: [wA, wA+1, ..., wA+wB-1, 0, 1, ..., wA-1]
                # This puts B_slot (was at [wA..wA+wB)) back to [0..wB)
                local_perm = list(range(wA, total_width)) + list(range(wA))
                step = embed_local_perm(WirePerm(total_width, local_perm), offset)
                p = compose(step, p)
                if explain:
                    log.append(f"Apply: route B_slot to output, wA={wA}, wB={wB}")

            if explain:
                log.append(f"Apply: arg at offset {offset}, f at offset {offset}, result at [{offset}, {offset+wB})")
            return

        if isinstance(t, Capture):
            # d_{P,Q,R} : ((P -o Q) -o R) -> P (x) (Q -o R)   (INTERNAL node;
            # the sealed Source operation holds the ground witnesses, and
            # typing_.check re-checked the constructor.)
            #
            # Capture adds no gate: it names which wire ends are connected.
            # A CONCRETE captured computation is retained as a fragment whose
            # internal open ports -- the hole's question (P), the hole's
            # answer (Q), the result (R) -- are read from the sub-compilation's
            # recorded AppCut and Lam authorities; its upstream commands are
            # emitted now, the rest when the consumer connects the answer. A
            # NEUTRAL captured computation (a variable) has an empty fragment:
            # the capture is a retyping of its [P | Q | R] bundle and the
            # continuation is an ordinary abstract head.
            _lam_a = _find_lam(t.term, term_env)
            if _lam_a is not None:
                _capture_fragment(t, _lam_a, offset, env)
                return
            _nv = (t.term.name if isinstance(t.term, Var)
                   and t.term.name in env and not _is_handle(env[t.term.name])
                   else None)
            if _nv is not None:
                _port_bind(_nv, env[_nv])
                _keep_ports.add(_nv)
            else:
                # A neutral non-variable operand (e.g. a resumption of a
                # captured value): d pairs its carrier ports with Y, so the
                # variables it is built from are tracked and the operand's
                # own binders connect to them by identity.
                for _fn, _fty in _ordered_free_vars(t.term):
                    if _fn in env and not _is_handle(env[_fn]):
                        _port_bind(_fn, env[_fn])
            try:
                _a = go(t.term, offset, env)
            finally:
                _keep_ports.discard(_nv)
            if _nv is not None:
                _neutral_capture_source[id(t)] = _nv
            occ = _cur_occ[0]
            y_ty = Ten(t.p, Arrow(t.q, t.r))
            _fout = _a.output_frame
            _canon_y = canonical_frame(y_ty)
            if (_fout is None or _fout.n_qubits != _canon_y.n_qubits
                    or not same_ordered_codes(_fout.codes, _canon_y.codes)):
                raise TypeCheckError(
                    f"Capture: the captured computation's recorded egress "
                    f"({_fout}) is not the [P|Q|R] carrier of {y_ty}; capture "
                    f"retypes that carrier and does not re-encode")
            _frame_override[occ] = _dc_replace(_fout, logical=y_ty,
                                               label="capture")
            if _a.input_frame is not None:
                _frame_in_override[occ] = _a.input_frame
            _placement_sink[occ] = tuple(_a.ingress_wires)
            _egress_sink[occ] = tuple(_a.egress_wires)
            if explain:
                log.append(f"Capture(P={t.p}, Q={t.q}, R={t.r}): neutral "
                           f"computation retyped at offset {offset}, no gates")
            return

        if isinstance(t, HandleFamily):
            _emit_handle_family(t, offset, env)
            return

        # Full source language: Var, Pair, LetPair
        if isinstance(t, Var):
            # Var: §4.1 — identity on ⟦A⟧, no gates.
            #
            # env stores lists of PHYSICAL wire positions (stable across perm changes).
            # Use inverse(p) to find each wire's CURRENT logical position,
            # then route to [offset..offset+w) if needed.
            _hv = term_env.get(t.name)
            if _hv is not None and _is_handled_tree(_hv) and t.name in env:
                # A handled interface used as a VALUE (passed on, returned,
                # destructured): materialize the provider(s) on the
                # interface carrier, exporting the extras.
                bundle = _materialize_handled_tree(_hv, offset, env)
                term_env.pop(t.name, None)
                env[t.name] = list(bundle)
                if explain:
                    log.append(f"Var '{t.name}': handled interface "
                               f"materialized on {bundle}")
                return
            if t.name in env and _is_handle(env[t.name]):
                key = tuple(env[t.name])
                if key in value_records:
                    _sub, _art = value_records.pop(key)
                    layout = _export_result_tree(_sub, _art, offset, env)
                else:
                    fc = fragments.get(key)
                    if fc is None:
                        raise ProvenanceError(
                            f"Var '{t.name}': handle {key} names no retained value")
                    pending_fragments.remove(fc)
                    fragments.pop(key, None)
                    _oc = _operand_carrier[0]
                    _operand_carrier[0] = None
                    ctx_fs = _context_factor(fc, "export")
                    layout = _realize_handle(fc, offset, env, carrier=_oc)
                    _publish_realized_value(_cur_occ[0], fc, ctx_fs, layout,
                                            _oc, Arrow(fc.dom, fc.cod))
                env[t.name] = list(layout)
                _route_wires_to(list(layout), offset,
                                f"Var '{t.name}' (exported carrier)")
                # gates were emitted here (the forced computation): not a
                # gate-free routing of a binding, so no RoutingOnly
                # certificate; the frame default describes the carrier.
                if explain:
                    log.append(f"Var '{t.name}': retained value exported on "
                               f"{layout}")
                return
            if t.name in env:
                phys_list = env[t.name]
                var_width = len(phys_list)
                if t.name in ports and t.name not in _keep_ports:
                    _port_consume_all(t.name)   # used as a value: ports gone
                # A Var does not CONSUME the slot at `offset`; it BINDS a
                # context resource and routes it there. So its input boundary
                # arrives on the binder's wires, not on whatever the slot was
                # naming at entry. The emitter that knows this records it.
                _placement_sink[_cur_occ[0]] = tuple(phys_list)
                # ... and it is the ONLY thing that knows this occurrence
                # merely routed that binding, so it issues the certificate.
                # A consumer must never infer this from zero commands or a
                # changed permutation.
                _routing_sink[_cur_occ[0]] = dict(
                    name=t.name, wires=tuple(phys_list),
                    owner_id=_binder_ids.get(t.name),
                    ingress_wires=tuple(phys_list),
                    egress_wires=tuple(phys_list))
                if var_width > 0:
                    inv_p = inverse(p)
                    curr_positions = [inv_p.new_to_old[ph] for ph in phys_list]
                    target = list(range(offset, offset + var_width))
                    if curr_positions != target:
                        step = _var_route_perm(curr_positions, offset)
                        p = compose(step, p)
                        if explain:
                            log.append(f"Var '{t.name}': route {curr_positions} -> [{offset},{offset+var_width})")
                    else:
                        if explain:
                            log.append(f"Var '{t.name}': identity at [{offset},{offset+var_width})")
                else:
                    if explain:
                        log.append(f"Var '{t.name}': zero-width, identity")
            else:
                if explain:
                    log.append(f"Var '{t.name}' (unbound): identity on {width(t.ty)} wires at offset {offset}")
            return

        if isinstance(t, Pair):
            # Tensor introduction: (fst, snd) : A ⊗ B
            # Compile fst and snd in parallel.
            # Use CODOMAIN width for offset: fst's output occupies
            # [offset..offset+w_cod_fst), snd starts after.
            # This is critical for Lam/Apply terms where cod_w != dom_w.
            #
            # Propagate is_value: if this Pair is a value (e.g. function argument),
            # its children are also values. This defers Lam body compilation.
            _, fst_cod = type_of(t.fst)
            fst_w = width(fst_cod)

            def _component(sub, off):
                # A lambda placed as a component is a function VALUE: the
                # one representation the emitter has for one is a retained
                # fragment, realized here on free wires (never a body drawn
                # onto whatever lines sit at the slot). A deferred Pair of
                # Lams (an application's value argument) keeps its path.
                if isinstance(sub, Lam) and not is_value:
                    fc_v = _retain_lambda_handle(
                        sub, env, where="Pair (lambda component)",
                        label=f"lambda '{sub.name}'")
                    _hv = f"%value{_cur_occ[0]}:{off}"
                    return go(Var(_hv, type_of(sub)[1]), off,
                              {**env, _hv: list(fc_v.carrier)})
                return go(sub, off, env, is_value=is_value)

            _a_fst = _component(t.fst, offset)
            _a_snd = _component(t.snd, offset + fst_w)

            # ---- Emit(Pair(R1,R2)) = Par(Emit(R1), Emit(R2)) -------------
            #
            # The selected boundary is the ORDERED product of the two
            # immediate children's own selected charts -- fst then snd -- on
            # each polarity independently, reparted through this Pair's own
            # recorded offsets. The exact Artifact objects returned by go()
            # above are the ones consumed; neither child is recompiled and
            # neither chart is rebuilt from a Frame, a type or a width.
            #
            # A Unit child is a genuine dimension-1 factor on zero wires. It
            # is kept, not dropped: 1 x 4 and 4 are the same number but not
            # the same chart, and dropping it would lose the factor's
            # identity and provenance.
            _boundary_sink[_cur_occ[0]] = _par_boundary(
                (_a_fst, _a_snd), _cur_occ[0], "par")
            if explain:
                log.append(f"Pair: fst at offset {offset}, snd at offset {offset + fst_w}")
            return

        if isinstance(t, LetPair) and isinstance(t.pair, Var) \
                and t.pair.name in env and _is_handle(env[t.pair.name]) \
                and tuple(env[t.pair.name]) in value_records:
            # Destructuring a mixed result subtree (placed and retained
            # children): project both children from the recorded tree.
            _sub, _art = value_records.pop(tuple(env[t.pair.name]))
            if not isinstance(_sub, TensorResult) or _sub.type != Ten(t.ty_x, t.ty_y):
                raise TypeCheckError(
                    f"LetPair: the result subtree bound to {t.pair.name!r} is "
                    f"not a {_pretty_ty(Ten(t.ty_x, t.ty_y))} tensor")
            new_env = {**env, t.x: _bind_result_component(_sub.left, _art),
                       t.y: _bind_result_component(_sub.right, _art)}
            _prev_ids = _bind_ids(**{t.x: 1, t.y: 1})
            try:
                _a_body = go(t.body, offset, new_env)
            finally:
                _unbind_ids(_prev_ids)
            _elimination_cut(
                _cur_occ[0], _placed_factors(_sub, _art, "letpair:result-tree"),
                set(), t, _a_body, env, "letpair:result-tree")
            return

        if isinstance(t, LetPair) and isinstance(t.pair, Var) \
                and isinstance(term_env.get(t.pair.name), Pair) \
                and _is_handled_tree(term_env.get(t.pair.name)) \
                and t.pair.name in env:
            # Destructuring the client's interface TUPLE: each component is
            # still a handled interface (a call runs its provider, a value
            # use materializes it), so nothing is materialized here -- the
            # binders take the carrier slices and the marker components.
            _tree = term_env[t.pair.name]
            _wl = _handled_tree_width(_tree.fst)
            _wr = _handled_tree_width(_tree.snd)
            if _wl != width(t.ty_x) or _wr != width(t.ty_y):
                raise TypeCheckError(
                    f"LetPair: interface tuple {t.pair.name!r} splits as "
                    f"{_wl}+{_wr} wires, not "
                    f"{width(t.ty_x)}+{width(t.ty_y)}")
            # each component is a handle of its own (distinct identities,
            # whatever its width); the tuple's handle is spent
            new_env = {**env, t.x: list(_new_handle(_wl)),
                       t.y: list(_new_handle(_wr))}
            _had = {nm: (nm in term_env, term_env.get(nm)) for nm in (t.x, t.y)}
            term_env[t.x], term_env[t.y] = _tree.fst, _tree.snd
            term_env.pop(t.pair.name, None)
            _prev_ids = _bind_ids(**{t.x: 1, t.y: 1})
            try:
                _a_body = go(t.body, offset, new_env)
            finally:
                _unbind_ids(_prev_ids)
                for nm, (was, prev) in _had.items():
                    if was:
                        term_env[nm] = prev
                    else:
                        term_env.pop(nm, None)
            _boundary_sink[_cur_occ[0]] = "letpair:handled-interfaces"
            if _a_body.output_frame is not None and \
                    _a_body.output_frame.n_qubits == len(_a_body.egress_wires):
                _frame_override[_cur_occ[0]] = _a_body.output_frame
                _egress_sink[_cur_occ[0]] = tuple(_a_body.egress_wires)
            if explain:
                log.append(f"LetPair (interfaces): {t.x}, {t.y} from "
                           f"{t.pair.name}")
            return

        _pre_pair = None
        if isinstance(t, LetPair) and isinstance(t.pair, Apply) \
                and _spine_base(t.pair) is not None \
                and isinstance(term_env.get(_spine_base(t.pair).name),
                               _HandledIface):
            # A handled call's answer: when the provider issued a result
            # TREE (a lambda component kept as a handle beside placed data),
            # the elimination projects the tree below; a wholly placed
            # answer is eliminated by the ordinary rule on the same artifact.
            _destructured.add(id(t.pair))
            _pre_pair = go(t.pair, offset, env)
            _cr_pre = getattr(_pre_pair, "continuation_result", None)
            if _cr_pre is None or not isinstance(_cr_pre.tree, TensorResult):
                _destructured.discard(id(t.pair))
        if isinstance(t, LetPair) and (
                isinstance(t.pair, (Capture, HandleFamily))
                or (_pre_pair is not None
                    and isinstance(getattr(_pre_pair, "continuation_result", None),
                                   ContinuationResult)
                    and isinstance(_pre_pair.continuation_result.tree,
                                   TensorResult))):
            # Elimination of a continuation node's result (or of a handled
            # call's answer issued as a tree). The producer has
            # already routed its result -- question lines, retained carriers,
            # exported extras -- onto the pair coordinate, and a retained
            # carrier is a dimension-1 layout, not data, so the tensor-splice
            # authority (equal-dimension charts on both polarities) does not
            # describe this cut yet. The elimination records the explicit
            # frame default with its reason and presents the producer's
            # recorded ingress and the body's recorded egress as its own.
            if _pre_pair is None:
                _destructured.add(id(t.pair))
                _a_pair = go(t.pair, offset, env)
            else:
                _a_pair = _pre_pair
            _occ_lp = _cur_occ[0]
            x_width = width(t.ty_x)
            y_width = width(t.ty_y)
            _cr = getattr(_a_pair, "continuation_result", None)
            if _cr is not None:
                # Project the two children of the producer's ISSUED typed
                # result tree: a placed child through its authoritative face
                # (factor identity in the producer's egress chart), a
                # retained child through its typed value record (no carrier).
                _expect = Ten(t.ty_x, t.ty_y)
                if _cr.logical != _expect or \
                        not isinstance(_cr.tree, TensorResult):
                    raise TypeCheckError(
                        f"LetPair: the continuation producer's result is "
                        f"typed {_pretty_ty(_cr.logical)}, not the "
                        f"{_pretty_ty(_expect)} this elimination "
                        f"consumes")
                x_phys = _bind_result_component(_cr.tree.left, _a_pair)
                y_phys = _bind_result_component(_cr.tree.right, _a_pair)
                for nm, ws, w_ in ((t.x, x_phys, x_width), (t.y, y_phys, y_width)):
                    if not _is_handle(ws) and len(ws) != w_:
                        raise ProvenanceError(
                            f"LetPair: component {nm!r} resolves to {len(ws)} "
                            f"wires for a {w_}-wide type")
            else:
                x_phys = [p.new_to_old[offset + i] for i in range(x_width)]
                y_phys = [p.new_to_old[offset + x_width + i]
                          for i in range(y_width)]
            _body_t = t.body
            new_env = {**env, t.x: x_phys, t.y: y_phys}
            _prev_ids = _bind_ids(**{t.x: 1, t.y: 1})
            _prev_ports_xy = (ports.get(t.x), ports.get(t.y))
            _nc = _neutral_capture_source.pop(id(t.pair), None)
            if _nc is not None:
                # neutral d: p and k are VIEWS of the operand's typed ports
                _port_view(t.x, _nc, 0, x_width)
                _port_view(t.y, _nc, x_width, y_width)
            _fq = _forwarded_question.pop(id(t.pair), None)
            if _fq is not None and _fq[0] in ports:
                # a forwarded hole: the question is the context function's
                # own port, so p is a view of it (k stays the retained value)
                _port_view(t.x, _fq[0], _fq[1], x_width)
            try:
                _a_body = go(_body_t, offset, new_env)
            finally:
                _unbind_ids(_prev_ids)
                _port_unbind(t.x, _prev_ports_xy[0])
                _port_unbind(t.y, _prev_ports_xy[1])
            _lbl = ("letpair:capture" if isinstance(t.pair, Capture)
                    else "letpair:handle-family" if isinstance(t.pair, HandleFamily)
                    else "letpair:handled-call")
            _elimination_cut(
                _occ_lp, _chart_factors(_a_pair, "ingress", _lbl),
                {n for n, _ty in _ordered_free_vars(t.pair)}, t, _a_body, env,
                _lbl)
            if explain:
                log.append(f"LetPair ({type(t.pair).__name__}): {t.x} phys="
                           f"{x_phys}, {t.y} phys={y_phys}")
            return

        if isinstance(t, LetPair):
            # LetPair: §4.3 — compile pair, bind x/y to output subranges, compile body.
            #
            # Always compile the pair (even if it's a Var — Var handles its own routing).
            # Bind x and y using PHYSICAL wire positions so env entries remain stable
            # across subsequent perm compositions.
            _view_src = (t.pair.name if isinstance(t.pair, Var)
                         and t.pair.name in ports else None)
            if _view_src is not None:
                _keep_ports.add(_view_src)
            try:
                _a_pair = _pre_pair if _pre_pair is not None \
                    else go(t.pair, offset, env)
            finally:
                _keep_ports.discard(_view_src)

            # After pair: output is at logical [offset..offset+wX+wY).
            # Store physical positions (full list) for perm-stable bindings.
            x_width = width(t.ty_x)
            y_width = width(t.ty_y)
            x_phys = [p.new_to_old[offset + i] for i in range(x_width)]
            y_phys = [p.new_to_old[offset + x_width + i] for i in range(y_width)]
            # r_x^- and r_y^- : the binder schedules AS THE BODY RECEIVES
            # THEM. Recorded here, at binder introduction, which is the
            # derivation site -- not recovered later from occurrence order.
            _rx_in, _ry_in = tuple(x_phys), tuple(y_phys)
            _covered_in = set(_rx_in) | set(_ry_in)
            _comp_in = tuple(w for w in range(len(p.new_to_old))
                             if w not in _covered_in)
            new_env = {**env, t.x: x_phys, t.y: y_phys}
            # The binder introduces the identities; they are restored when
            # its body is done, so the scope is exactly this LetPair's.
            _prev_ids = _bind_ids(**{t.x: 1, t.y: 1})
            _prev_ports_xy = (ports.get(t.x), ports.get(t.y))
            if _view_src is not None:
                _port_view(t.x, _view_src, 0, x_width)
                _port_view(t.y, _view_src, x_width, y_width)

            # Propagate term_env: if the pair's term is a known Pair,
            # bind x and y to its components for later β-reduction.
            pair_term = _resolve_term(t.pair, term_env)
            if isinstance(pair_term, Pair):
                term_env[t.x] = pair_term.fst
                term_env[t.y] = pair_term.snd

            try:
                _a_body = go(t.body, offset, new_env)
            finally:
                _unbind_ids(_prev_ids)
                _port_unbind(t.x, _prev_ports_xy[0])
                _port_unbind(t.y, _prev_ports_xy[1])
            # r_x^+ and r_y^+ : the SAME slot read again, at the body's exit.
            # Recorded independently of the negative side; nothing here reads
            # x_phys/y_phys, which belong to the other polarity.
            _rx_out = tuple(p.new_to_old[offset + i] for i in range(x_width))
            _ry_out = tuple(p.new_to_old[offset + x_width + i]
                            for i in range(y_width))
            _covered_out = set(_rx_out) | set(_ry_out)
            _comp_out = tuple(w for w in range(len(p.new_to_old))
                              if w not in _covered_out)
            _sched = TenPackSchedule(
                r_x_in=_rx_in, r_y_in=_ry_in,
                r_x_out=_rx_out, r_y_out=_ry_out,
                complement_in=_comp_in, complement_out=_comp_out)
            _boundary_sink[_cur_occ[0]] = _letpair_splice(
                _a_pair, _a_body, _sched, offset, x_width + y_width,
                Ten(t.ty_x, t.ty_y))
            if explain:
                log.append(f"LetPair: {t.x} phys={x_phys}, "
                          f"{t.y} phys={y_phys}, body at offset {offset}")
            return

        raise TypeError(f"Unknown term node: {t!r}")

    for _nm in _track_env:
        if env and _nm in env:
            _port_bind(_nm, env[_nm])
    if _fragments_in:
        # THE SCOPE IMPORT: retained values handed into this scope by an
        # enclosing one (a coherent alternative, a retained lambda), each as
        # its own instance of the same record -- the same logical ports and
        # provider identities, this scope's own pending commands, consumption
        # and exports -- with its dependencies: the port tables of the heads
        # it delivers into (as views on this scope's wires) and branch-local
        # proxies of the providers it calls. The value is applied where this
        # scope's derivation applies it; what it still owes at exit is
        # exported by the same record shapes.
        for _pname, _spec in (_fragments_in.get("ports") or {}).items():
            _cells = [None if _sp is None else int(env[_sp[0]][_sp[1]])
                      for _sp in _spec]
            ports[_pname] = (_cells, 0, len(_cells))
            imported_ports.append(_pname)
            imported_ports_init[_pname] = list(_cells)
        for _pid, (_provider, _a, _b, _k, _idx) in (_fragments_in.get("ifaces") or {}).items():
            proxies[_pid] = _HandledIface(_idx, _provider, _a, _b, _k, [None] * (_idx + 1))
        for _alias, _pid in (_fragments_in.get("aliases") or {}).items():
            # an enclosing interface the imported terms name: the alias is a
            # zero-wire handle in the environment and the proxy in the term
            # environment, so a call through it runs the provider here and
            # a retained lambda naming it imports it as an interface
            _pr = proxies[_pid]
            term_env[_alias] = _pr
            env[_alias] = list(_new_handle(width(_pr.a_ty) + width(_pr.b_ty)))
        for _hname, (_tmpl, _ctx_names, _targets, _calls) in (
                _fragments_in.get("records") or {}).items():
            _fr = _tmpl.frag
            _cl = _RetainedFragment(_fr.cmds, _fr.phase, _fr.n, _fr.label)
            _cl.lines = list(_fr.lines)
            _cl.emitted = list(_fr.emitted)
            _cl.phase_done = _fr.phase_done
            _cl.context = _fr.context
            _cl.lineage = _fr.lineage
            _cl.binder_ports = _fr.binder_ports
            _cl.handle_lines = _fr.handle_lines
            _cl.iface_calls = tuple((proxies[_pid], d, c, bp)
                                    for _pid, d, c, bp in _calls)
            for _sl, (_cn, _ci) in _ctx_names.items():
                _cl.live[_sl] = int(env[_cn][_ci])
            _key = tuple(_new_handle(width(_tmpl.dom) + width(_tmpl.cod)))
            _fc_in = _FragCont(_cl, _tmpl.in_lines, _tmpl.out_lines, _tmpl.dom,
                               _tmpl.cod, _key, _tmpl.label,
                               _tmpl.hole_question, _tmpl.hole_answer,
                               dict(_targets))
            fragments[_key] = _fc_in
            pending_fragments.append(_fc_in)
            env[_hname] = list(_key)
    go(term, env=env if env else {})

    # Exports of the scope import, read back by the enclosing scope when
    # this value is connected: a proxied provider's extra (a retained one
    # frozen here, before anything is forced onto a carrier).
    proxy_exports = {}
    for _pid, _prox in proxies.items():
        _ex = _prox.exports[_prox.index]
        if _ex is None:
            continue
        if isinstance(_ex, _FragCont):
            _leaf = f"%proxy:{_pid}"
            _ctx_w = len([l for _n, _ty, ls in _ex.frag.context
                          for l in ls if l in _ex.frag.live])
            _freeze_record(_ex, _leaf, _ctx_w, "scope export")
            proxy_exports[_pid] = ("frozen", _leaf)
        else:
            proxy_exports[_pid] = ("lines", tuple(_ex))

    # A retained value nobody applied is still a real circuit: force each
    # onto its own carrier (the layout an eager lambda value would have).
    for _fc in list(pending_fragments):
        if _is_handle(_fc.carrier):
            raise UnsupportedFrame(
                f"root: the retained {_fc.label} was neither applied nor "
                f"exported; a continuation handle must be consumed")
        _force_fragment_onto_carrier(_fc)
        pending_fragments.remove(_fc)
        fragments.pop(_fc.carrier, None)

    # Never change the decomposition of a branch while its parent
    # is still building controls around it. Factor placed gates once.
    if _CS_COMPILE_DEPTH.get() == 1 and not _ordinary_leaf:
        circ = factor_binary(circ, fixed=materialize, placed=exchanges)
    circ, p, movement = finish_wiring(circ, p, fixed=materialize)
    if explain and materialize:
        log.append(f"Materialize swaps={swaps_for_perm(movement)}")
    if movement != identity(n):
        artifacts = _transport_artifacts(artifacts, movement)
        frame_registry = {a.occurrence: a for a in artifacts}

    if _artifact_sink is not None:
        _artifact_sink["artifacts"] = artifacts
        if exchanges.complete(circ):
            _artifact_sink["placed_exchanges"] = exchanges
        _artifact_sink["port_lineage"] = port_lineage
        _artifact_sink["binder_ports"] = binder_ports
        _artifact_sink["frozen"] = frozen_out
        _artifact_sink["lam_layouts"] = lam_layouts
        _artifact_sink["port_tables"] = dict(ports)
        _artifact_sink["port_views"] = {
            nm: list(ports[nm][0][ports[nm][1]:ports[nm][1] + ports[nm][2]])
            for nm in imported_ports if nm in ports}
        _artifact_sink["proxy_exports"] = proxy_exports
    _root = frame_registry.get(0)
    if _root is None:
        raise TypeCheckError(
            f"no boundary frames recorded for {type(term).__name__}: every "
            f"emitter must record the frames it selected (frames are "
            f"required, never reconstructed downstream)")
    _fin, _fout = _root.input_frame, _root.output_frame

    # At a public (closed, env-free) Lam root the register must equal the
    # selected wA+wB carrier -- the pre-emission check in compile() refuses
    # allocator drift up front, and this re-checks the FINAL frames, so
    # unexplained excess is never legitimized here as a root 'fn_layout'
    # residual. Everything else keeps its certified widening: Apply-rooted
    # beta artifacts' emission-determined function layout (the residual
    # mechanism test_nf1_partS_beta_boundary pins, including the in-carrier
    # beta ports Apply itself records), open-term free-variable context,
    # and the excluded legacy encode/decode ancilla policy. Drift compares
    # against the LARGER carrier: a function-value artifact legitimately
    # has a narrower ingress (e.g. I) than its function-layout register,
    # and widening that narrow side records the in-carrier preparation
    # embedding, not allocator excess.
    if _fin.n_qubits < n or _fout.n_qubits < n:
        from typing_.check import _free_var_width as _fvw_fin
        if (env is None and isinstance(term, Lam) and _fvw_fin(term) == 0
                and not _contains_encode_decode(term)
                and n > max(_fin.n_qubits, _fout.n_qubits)):
            raise TypeCheckError(
                f"public-root register of {n} qubits exceeds the selected "
                f"boundary carrier ({_fin.n_qubits} in / {_fout.n_qubits} "
                f"out) for {type(term).__name__}: unexplained drift is "
                f"refused, not recorded as a root 'fn_layout' residual.")
        if _has_spectator_coordinates(term):
            if _fin.n_qubits < n:
                _fin = with_spectators(_fin, n, residual_name="fn_layout",
                                       role="residual")
            if _fout.n_qubits < n:
                _fout = with_spectators(_fout, n, residual_name="fn_layout",
                                        role="residual")

    # A sub-compile given an `env` works inside a larger PARENT register; the
    # extra coordinates are the outer context, which is explainable and so is
    # recorded as a context port. This is not the unconditional boundary
    # widening that made W tautological: it fires only when an env was
    # actually supplied, so an unexplained allocation at top level still trips.
    if env and (_fin.n_qubits < n or _fout.n_qubits < n):
        if _fin.n_qubits < n:
            _fin = with_spectators(_fin, n, residual_name="context",
                                   role="context")
        if _fout.n_qubits < n:
            _fout = with_spectators(_fout, n, residual_name="context",
                                    role="context")
    # Frame.ports is the single authoritative location; Compiled's fields
    # mirror it rather than being a second, independently-filled copy.
    _pin, _pout = _fin.ports, _fout.ports

    # A PENDING permutation is semantics, not bookkeeping: without it the
    # frames claim identity while the artifact permutes. Under
    # materialize=True the swaps were emitted and p is the identity, so both
    # modes end up truthful.
    _pl = list(p.new_to_old)
    if _pl != list(range(len(_pl))) and len(_pl) == _fout.n_qubits:
        # The INVERSE: new_to_old says which old wire each new wire reads, so
        # transporting a frame forward through the pending permutation uses
        # the inverse map. A symmetric perm (SWAP) hides the difference, which
        # is why TwistTen(Q,Q) passed while TwistTen(Q,Z3) did not.
        _inv = [0] * len(_pl)
        for _j, _o in enumerate(_pl):
            _inv[_o] = _j
        _fout = apply_wire_perm(_fout, _inv)
    # ---- Invariant W (docs/COMPILER_INVARIANTS.md) --------------------------
    # Strictly  q = F_in.n = F_out.n, checked against the FINAL frames (after
    # any declared spectator/context selection), not against the values
    # recorded before emission -- otherwise the check never sees them.
    if not (n == _fin.n_qubits == _fout.n_qubits):
        raise TypeCheckError(
            f"Invariant W violated: register is {n} qubits but the selected "
            f"frames are {_fin.n_qubits} (in) and {_fout.n_qubits} (out) for "
            f"{type(term).__name__}. Either the allocator drifted or the "
            f"emitter's selection is wrong; spectators must be selected "
            f"explicitly (docs/COMPILER_INVARIANTS.md).")

    # The compilation's selected boundary is the ROOT occurrence's, already
    # resolved. A boundary placed in the register survives as it is, except
    # that materialising appends a swap network AFTER the emission, which
    # moves the egress and nothing else. A boundary that defaulted is rebuilt
    # from the FINAL root frames, so it agrees with input_frame/output_frame
    # after the spectator, context and pending-permutation steps above.
    _sel = _root.selected_boundary
    if _sel is not None and _sel.egress.space == "ambient":
        pass          # already in the final circuit's coordinates above
    else:
        _sel = SelectedBoundary.from_frames(
            _fin, _fout,
            origin=(_sel.origin if _sel is not None else "frame-default"),
            space="ambient")
    return Compiled(circuit=circ, perm=p, fixed_outputs=materialize, log=(log if explain else None),
                    input_frame=_fin, output_frame=_fout,
                    input_ports=_pin, output_ports=_pout,
                    global_phase=float(circ.phase),
                    selected_boundary=_sel, root_cut_id=_root.cut_id,
                    factorization=_root.factorization)


