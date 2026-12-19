"""Synthesize exponentials of certified structural involutions.

The change of basis diagonalizes the involution as a sign. Its circuit
depends on the structural witness, independently of the angle. The sign
is a parity of guarded bits, so phase synthesis needs no dense unitary or
extra carrier wire.
"""

from dataclasses import dataclass, field

from pytket.circuit import Circuit, Op, OpType, QControlBox, ToffoliBox

from compile.guarded_basis import Guard, emit_guarded_operation
from lang.terms import CX, H, X, Y, Z, Id, PlusMap, TagPerm, TenTerm, TwistTen
from lang.types import Plus, Unit, flatten_plus, tag_width, width
from typing_.check import TypeCheckError, type_of


@dataclass(frozen=True, slots=True)
class _Gate:
    op: Op
    wires: tuple[int, ...]
    guard: Guard = ()

    def emit(self, circ: Circuit, *, inverse: bool = False) -> None:
        op = self.op.dagger if inverse else self.op
        if self.guard:
            if emit_guarded_operation(circ, op, self.wires, self.guard):
                return
            controls, values = zip(*self.guard)
            circ.add_qcontrolbox(QControlBox(op, len(controls), values), [*controls, *self.wires])
        else:
            circ.add_gate(op, list(self.wires))


@dataclass
class _Spectrum:
    basis: list[_Gate] = field(default_factory=list)
    signs: list[tuple[int, Guard]] = field(default_factory=list)

    def gate(self, kind: OpType, wires: tuple[int, ...], guard: Guard, *args: float) -> None:
        self.basis.append(_Gate(Op.create(kind, list(args)), wires, guard))


def _word(wires: tuple[int, ...], value: int) -> Guard:
    return tuple((w, bool(value & (1 << i)))
                 for i, w in zip(reversed(range(len(wires))), wires, strict=True))


def _union(left: Guard, right: Guard) -> Guard | None:
    assignments = dict(left)
    for wire, bit in right:
        if wire in assignments and assignments[wire] != bit:
            return None
        assignments[wire] = bit
    return tuple(assignments.items())


def _subtract(cube: Guard, other: Guard) -> list[Guard]:
    """Partition the part of cube outside other without listing register words."""
    if _union(cube, other) is None:
        return [cube]
    fixed = dict(cube)
    remainder = []
    prefix = cube
    for wire, bit in other:
        if wire not in fixed:
            remainder.append(prefix + ((wire, not bit),))
            prefix += ((wire, bit),)
    return remainder


def _tag_spectrum(
    spectrum: _Spectrum, pairs: list[tuple[int, int]], wires: tuple[int, ...], guard: Guard,
    first_payload_sign: int | None = None,
    payload_padding: Guard = (),
) -> None:
    if not pairs:
        return

    # Move exchanged codes to pairs (2i, 2i+1). Complete the permutation
    # sparsely on the union of the old and new codes. A common sign bit
    # allows the phase network to use it without crossing a different pair.
    recode = {}
    for i, (left, right) in enumerate(pairs):
        recode[left], recode[right] = 2 * i, 2 * i + 1
    new = set(recode.values())
    recode.update(zip(sorted(new - recode.keys()), sorted(recode.keys() - new), strict=True))

    if first_payload_sign is not None:
        # Payload basis changes already ran on their original tags. Carry
        # their sign predicates into the new tag coordinates. They occupy
        # only singleton labels, disjoint from the paired Hadamards below.
        tag_set = set(wires)
        for i in range(first_payload_sign, len(spectrum.signs)):
            bit, mask = spectrum.signs[i]
            assigned = dict(mask)
            old = 0
            for wire in wires:
                old = (old << 1) | assigned[wire]
            rest = tuple((w, b) for w, b in mask if w not in tag_set)
            spectrum.signs[i] = bit, rest + _word(wires, recode.get(old, old))

    pairs_to_move = [
        (tuple(b for _, b in _word(wires, a)), tuple(b for _, b in _word(wires, b)))
        for a, b in recode.items() if a != b
    ]
    if pairs_to_move:
        spectrum.basis.append(_Gate(ToffoliBox(pairs_to_move), wires, guard))
    pivot = wires[-1]
    for i in range(len(pairs)):
        mask = guard + _word(wires[:-1], i) + payload_padding
        spectrum.gate(OpType.H, (pivot,), mask)
        spectrum.signs.append((pivot, mask))


def _tag_pairs(term: TagPerm, offset: int = 0) -> list[tuple[int, int]]:
    perm = term.perm
    if any(not 0 <= b < len(perm) or perm[b] != a for a, b in enumerate(perm)):
        raise TypeCheckError("ExpInvolution body must be an involution (tag permutation)")
    return [(a + offset, b + offset) for a, b in enumerate(perm) if a < b]


def _sum_spectrum(
    spectrum: _Spectrum, body, ty, tags: tuple[int, ...], payload: tuple[int, ...],
    start: int, guard: Guard, pairs: list[tuple[int, int]],
) -> bool:
    if isinstance(body, Id):
        return True
    if isinstance(ty, Plus):
        if isinstance(body, PlusMap) and body.ty_left == ty.left and body.ty_right == ty.right:
            middle = start + len(flatten_plus(ty.left))
            return (_sum_spectrum(spectrum, body.left, ty.left, tags, payload, start, guard, pairs)
                    and _sum_spectrum(spectrum, body.right, ty.right, tags, payload, middle, guard, pairs))
        if (isinstance(body, TagPerm) and body.ty == ty
                and all(isinstance(leaf, Unit) for leaf in flatten_plus(ty))
                and len(body.perm) <= len(flatten_plus(ty))):
            pairs.extend(_tag_pairs(body, start))
            return True
        return False
    size = width(ty)
    # An occupied tag uses only the leading payload wires of its summand.
    # The involution extends by identity where the unused wires are nonzero.
    padding = tuple((wire, False) for wire in payload[size:])
    return _basis_spectrum(spectrum, body, ty, payload[:size], guard + _word(tags, start) + padding)


def _basis_spectrum(
    spectrum: _Spectrum, body, ty, wires: tuple[int, ...], guard: Guard,
) -> bool:
    if isinstance(body, Id):
        return body.ty == ty
    if isinstance(body, TenTerm):
        left_ty, left_out = type_of(body.f)
        right_ty, right_out = type_of(body.g)
        if left_ty != left_out or right_ty != right_out:
            return False
        split = width(left_ty)
        return (_basis_spectrum(spectrum, body.f, left_ty, wires[:split], guard)
                and _basis_spectrum(spectrum, body.g, right_ty, wires[split:], guard))
    if isinstance(body, PlusMap):
        cut = tag_width(ty)
        tags, payload = wires[:cut], wires[cut:]
        first_payload_sign = len(spectrum.signs)
        pairs: list[tuple[int, int]] = []
        if not _sum_spectrum(spectrum, body, ty, tags, payload, 0, guard, pairs):
            return False
        # The exchanged labels come from Unit leaves. Recode tags across the
        # full register, then diagonalize the exchange only on their codewords.
        padding = tuple((wire, False) for wire in payload)
        _tag_spectrum(spectrum, pairs, tags, guard, first_payload_sign, padding)
        return True
    if isinstance(body, TagPerm):
        if len(body.perm) > 1 << len(wires):
            raise TypeCheckError("ExpInvolution tag permutation exceeds its carrier")
        _tag_spectrum(spectrum, _tag_pairs(body), wires, guard)
        return True
    if isinstance(body, TwistTen) and body.a == body.b:
        half = width(body.a)
        for left, right in zip(wires[:half], wires[half:], strict=True):
            # The CNOT changes coordinates to (a, a xor b). A swap flips
            # a exactly when the second bit is set. H diagonalizes that X.
            spectrum.gate(OpType.CX, (left, right), guard)
            spectrum.gate(OpType.H, (left,), guard)
            spectrum.signs.append((left, guard + ((right, True),)))
        return True
    if isinstance(body, CX):
        control, target = wires[body.i], wires[body.j]
        spectrum.gate(OpType.H, (target,), guard)
        spectrum.signs.append((target, guard + ((control, True),)))
        return True
    if isinstance(body, (X, Y, Z, H)):
        bit = wires[body.i]
        if isinstance(body, Y):
            spectrum.gate(OpType.Sdg, (bit,), guard)
        if isinstance(body, (X, Y)):
            spectrum.gate(OpType.H, (bit,), guard)
        elif isinstance(body, H):
            spectrum.gate(OpType.Ry, (bit,), guard, -0.25)
        spectrum.signs.append((bit, guard))
        return True
    return False


def _phase_gates(signs: list[tuple[int, Guard]], phase: Op) -> list[_Gate]:
    """Compute parity in an active sign bit, phase it, and restore the bit."""
    # An unconditional sign bit can serve for every input, as in a Pauli
    # string. Nonlinear cases choose the first available sign bit instead.
    signs = sorted(signs, key=lambda pair: len(pair[1]))
    flip = Op.create(OpType.X)
    earlier: list[Guard] = []
    gates: list[_Gate] = []
    for i, (pivot, guard) in enumerate(signs):
        sectors = [guard]
        for previous in earlier:
            if not sectors:
                break
            sectors = [part for sector in sectors for part in _subtract(sector, previous)]
        earlier.append(guard)
        for sector in sectors:
            parity = []
            for bit, mask in signs[i + 1:]:
                joint = _union(sector, mask)
                if joint is not None:
                    if bit == pivot or any(w == pivot for w, _ in joint):
                        raise TypeCheckError("structural spectrum has overlapping sign controls")
                    parity.append(_Gate(flip, (pivot,), joint + ((bit, True),)))
            gates.extend(parity)
            gates.append(_Gate(phase, (pivot,), sector))
            gates.extend(reversed(parity))
    return gates


def _structural_spectrum(body, wires: tuple[int, ...]) -> _Spectrum | None:
    dom, cod = type_of(body)
    if dom != cod or len(wires) != width(dom):
        return None
    spectrum = _Spectrum()
    if not _basis_spectrum(spectrum, body, dom, wires, ()):
        return None
    return spectrum


def _emit_spectrum(circ: Circuit, spectrum: _Spectrum, angle: float) -> None:
    # The planner takes an unconditional pivot first. All parity then
    # reaches a single phase gate on every input, including when other
    # signs contribute conditionally. Rz(-2a) absorbs exp(iπa) U1(-2a).
    unconditional = any(not guard for _, guard in spectrum.signs)
    phase_op = OpType.Rz if unconditional else OpType.U1
    phase = _phase_gates(spectrum.signs, Op.create(phase_op, [-2 * angle]))
    if not unconditional:
        circ.add_phase(angle)
    for gate in spectrum.basis:
        gate.emit(circ)
    for gate in phase:
        gate.emit(circ)
    for gate in reversed(spectrum.basis):
        gate.emit(circ, inverse=True)


def emit_structural_exponential(circ: Circuit, body, wires: tuple[int, ...], angle: float) -> bool:
    """Emit exp(i*pi*angle*body) from its structural certificate if available."""
    spectrum = _structural_spectrum(body, wires)
    if spectrum is None:
        return False
    _emit_spectrum(circ, spectrum, angle)
    return True


def certified_small_exponential(body, generator, angle: float) -> Circuit | None:
    """Use the structural spectrum only if it describes the whole realized generator."""
    import numpy as np

    size = width(type_of(body)[0])
    if not 1 <= size <= 3 or generator.shape != (1 << size, 1 << size):
        return None
    spectrum = _structural_spectrum(body, tuple(range(size)))
    if spectrum is None:
        return None

    # The small compiler's choice off the legal code space can differ from
    # the structural extension. Compare the diagonalization in its actual
    # ordered physical register before using this plan at any angle.
    basis = Circuit(size)
    for gate in spectrum.basis:
        gate.emit(basis)
    change = basis.get_unitary()
    signs = []
    for word in range(1 << size):
        bits = tuple((word >> (size - 1 - w)) & 1 for w in range(size))
        parity = sum(bits[pivot] for pivot, guard in spectrum.signs
                     if all(bits[w] == value for w, value in guard))
        signs.append(1 if parity % 2 == 0 else -1)
    if not np.allclose(change @ generator @ change.conj().T,
                       np.diag(signs), rtol=0, atol=1e-12):
        return None

    candidate = Circuit(size)
    _emit_spectrum(candidate, spectrum, angle)
    return candidate
