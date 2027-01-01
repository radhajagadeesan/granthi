"""Joint synthesis of closed Pauli conjugations, before gate lowering.

A scope denotes U D U† in matrix order. Recover U from a typed scope or
an explicit adjoint pair. Work only on full qubit products, retaining every
scalar. All generated operations use logical indices on the same carrier.
"""
from dataclasses import dataclass
from math import isfinite, pi, tau

from lang.analysis import fold_nodes, type_fact
from lang.terms import (
    CX, ExpInvolution, GlobalPhase, H, Id, Inverse, RepresentationScope, Ry, Rz,
    Seq, TenTerm, X, Y, Z, balanced_seq,
)
from lang.types import Q, flatten_tensor, width
from typing_.check import type_of


_ROTATIONS = (ExpInvolution, GlobalPhase, X, Y, Z)


@type_fact
def _qubits(ty):
    return all(isinstance(t, Q) for t in flatten_tensor(ty))


def _tensor_children(t):
    return (t.f, t.g) if isinstance(t, TenTerm) else ()


def _word(t, children):
    """Relative masks for P(x,z) = i^|x & z| X^x Z^z. Bit j is wire j."""
    if isinstance(t, Id):
        return 0, 0
    if isinstance(t, (X, Y, Z)):
        bit = 1 << t.i
        return (0 if isinstance(t, Z) else bit, 0 if isinstance(t, X) else bit)
    if isinstance(t, TenTerm):
        left, right = children
        if left is not None and right is not None:
            shift = width(type_of(t.f)[0])
            return left[0] | (right[0] << shift), left[1] | (right[1] << shift)
    return None


def _spine(term, ty):
    pending = [term]
    while pending:
        t = pending.pop()
        if isinstance(t, Seq):
            pending.extend((t.g, t.f))
        elif not isinstance(t, Id) or t.ty != ty:
            yield t


def _rotations(legs, ty):
    """Return signed Pauli exponents in radians, or decline the entire scope."""
    rows = []
    for t in legs:
        if not isinstance(t, _ROTATIONS) or type_of(t) != (ty, ty):
            return None
        if isinstance(t, (X, Y, Z)):
            # P = -i exp(i pi P/2). Keep -i even inside a controlled arm.
            rows.extend(((0, 0, -pi / 2), (*_word(t, ()), pi / 2)))
        elif isinstance(t, GlobalPhase) and isfinite(t.theta):
            rows.append((0, 0, t.theta))
        elif isinstance(t, ExpInvolution):
            masks = fold_nodes(t.body, _tensor_children, _word)
            # Leave large, unreduced angles to the original angle policy.
            if masks is None or not isfinite(t.theta) or abs(t.theta) > tau:
                return None
            rows.append((*masks, t.theta))
        else:
            return None
    return rows


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass
class _Block:
    """Commuting Pauli generators with the same flip mask and Y parity."""
    x: int
    odd: int
    angles: dict[int, float]  # Z mask -> exponent

    def commutes(self, other):
        # The symplectic product must vanish for every cross pair.
        parity = (next(iter(self.angles)) & other.x).bit_count() % 2
        return (all((z & other.x).bit_count() % 2 == parity for z in self.angles)
                and all((z & self.x).bit_count() % 2 == parity for z in other.angles))

    def commutes_with_sign(self, mask, values):
        """Sign is negative on (word & mask) == values, positive elsewhere."""
        if not self.x & mask:
            return True
        # A fixed bit outside the flips can disable this whole generator.
        # Pair Fourier coefficients with and without Z on that bit. They
        # must cancel exactly on the sector in which the sign is negative.
        for k in _bits(mask & ~self.x):
            bit = 1 << k
            s = 1 if values & bit else -1
            if all(self.angles.get(z ^ bit) == s * a for z, a in self.angles.items()):
                return True
        return False


def _blocks(rows):
    result = []
    for x, z, theta in rows:
        if not x and not z:  # A preparation scalar cancels with its adjoint.
            continue
        odd = (x & z).bit_count() % 2
        if (not result or (result[-1].x, result[-1].odd) != (x, odd)
                or z in result[-1].angles):
            result.append(_Block(x, odd, {}))
        result[-1].angles[z] = theta
    return result


def _gray_rank(mask):
    """Inverse reflected Gray code. Sort only the masks actually present."""
    shift = 1
    while mask >> shift:
        mask ^= mask >> shift
        shift *= 2
    return mask


def _parities(ty, pivot, angles, gate):
    """Change just the differing parity bits, then restore the accumulator."""
    gates = []
    previous = 0
    for mask in sorted(angles, key=_gray_rank):
        gates.extend(CX(i, pivot, ty) for i in _bits(previous ^ mask))
        # The backend's native rotation parameters are half-turns.
        gates.append(gate(-2 * angles[mask] / pi, pivot, ty))
        previous = mask
    gates.extend(CX(i, pivot, ty) for i in _bits(previous))
    return gates


def _synthesize(ty, block, factor=1):
    x = block.x
    if not x:
        by_pivot = {}
        for z, a in block.angles.items():
            pivot = next(_bits(z))
            by_pivot.setdefault(pivot, {})[z ^ (1 << pivot)] = factor * a
        return [g for i, terms in by_pivot.items() for g in _parities(ty, i, terms, Rz)]

    # Writing the other flipped bits relative to the pivot leaves one X
    # or Y. Each extra pair of Y factors contributes i² = -1.
    pivot, *others = _bits(x)
    basis = [CX(pivot, i, ty) for i in others]
    if not block.odd:
        basis.append(H(pivot, ty))
    angles = {}
    for z, a in block.angles.items():
        sign = -1 if (x & z).bit_count() & 2 else 1
        angles[z & ~(1 << pivot)] = sign * factor * a
    gates = _parities(ty, pivot, angles, Ry if block.odd else Rz)
    return [*basis, *gates, *reversed(basis)]


def _reflection(ty, block, inside):
    """Replace a conditional Ry by Ry times a commuting column sign."""
    target = block.x
    if not block.odd or target.bit_count() != 1 or len(block.angles) != 2:
        return None
    a = block.angles.get(target)
    if not a:
        return None
    (other,) = block.angles.keys() - {target}
    control = other ^ target
    b = block.angles[other]
    if control.bit_count() != 1 or abs(a) != abs(b):
        return None
    i, j = next(_bits(control)), next(_bits(target))
    active = control if b == -a else 0
    for column in (target, 0):
        if all(g.commutes_with_sign(control | target, active | column) for g in inside):
            # Ry(t) Z = Ry(alpha) X Ry(-alpha), alpha = t/2 - pi/2.
            # Negating the other column adds pi to alpha.
            alpha = -2 * a / pi + (-0.5 if column else 0.5)
            gates = [Ry(-alpha, j, ty), CX(i, j, ty)]
            if not active:
                gates.append(X(j, ty))
            return [*gates, Ry(alpha, j, ty)]
    return None


def _through(block, centre, inner):
    """Return +1 or -1 for a proved conjugation character, else None.

    Scalar multiples of Paulis contribute their joint commutation sign.
    Other rotations must commute individually. No numerical tolerance can
    witness a sign. The processed inner preparation need only commute with
    this block, even if its own factors do not commute with each other.
    """
    if not all(block.commutes(g) for g in inner):
        return None
    sx = sz = 0
    for g in centre:
        if g.commutes(block):
            continue
        for z, a in g.angles.items():
            if abs(a) == pi / 2:
                sx ^= g.x
                sz ^= z
            elif not block.commutes(_Block(g.x, g.odd, {z: a})):
                return None
    signs = {((z & sx).bit_count() + (block.x & sz).bit_count()) % 2
             for z in block.angles}
    if len(signs) != 1:
        return None
    return -1 if 1 in signs else 1


def _conjugate(ty, preparation, centre):
    """Move each rotation through the already processed inner conjugation."""
    action = _blocks(centre)
    after = [GlobalPhase(a, ty) for x, z, a in centre if not (x or z)]
    for block in action:
        after.extend(_synthesize(ty, block))
    before = []
    inner = []
    for block in _blocks(preparation):
        sign = _through(block, action, inner)
        if sign == -1:
            after.extend(_synthesize(ty, block, factor=2))
        elif sign is None:
            gates = _reflection(ty, block, [*action, *inner])
            if gates is None:
                gates = _synthesize(ty, block)
            before.append(Inverse(balanced_seq(gates)))
            after.extend(gates)
        # For +1 the pair cancels. Always use the original generator
        # as the proof for outer layers, independently of the synthesis.
        inner.append(block)
    return balanced_seq([*reversed(before), *after] or [Id(ty)])


def _candidate(ty, prep, body):
    centre = _rotations(body, ty)
    if not centre or not _qubits(ty):
        return None
    if isinstance(prep, Inverse):
        rows = _rotations(_spine(prep.body, ty), ty)
        if rows is not None:
            rows = [(x, z, -a) for x, z, a in reversed(rows)]
    else:
        rows = _rotations(_spine(prep, ty), ty)
    if not rows:
        return None
    return _conjugate(ty, rows, centre)


def _inlined(steps, i, direction):
    """Find the matching sequence on the other side of a known inverse.

    The action must be nonempty. Every leaf, including an identity inside
    the sealed operand, is checked at the same nominal type.
    """
    t = steps[i]
    j = i + direction
    if not 0 <= j < len(steps) or not isinstance(steps[j], _ROTATIONS):
        return None
    ty = type_of(t)[0]
    prep = list(_spine(t.body, ty))
    if not prep or not all(isinstance(p, _ROTATIONS) for p in prep):
        return None
    first = prep[0] if direction == 1 else prep[-1]
    while 0 <= j < len(steps) and isinstance(steps[j], _ROTATIONS):
        if steps[j] == first:
            break
        j += direction
    if abs(j - i) < 2:
        return None
    start = j if direction == 1 else j + 1 - len(prep)
    if start < 0 or steps[start:start + len(prep)] != prep:
        return None
    if direction == 1:
        return i, start + len(prep), _candidate(ty, t.body, steps[i + 1:j])
    return start, i + 1, _candidate(ty, t, steps[j + 1:i])


def rewrite_pauli_scopes(legs):
    """Use explicit scope evidence, including the spine left by inlining over."""
    if not any(isinstance(t, (Inverse, RepresentationScope)) for t in legs):
        return None
    steps = [t for t in legs if not isinstance(t, Id)]
    out = []
    consumed = 0
    for i, t in enumerate(steps):
        if i < consumed:
            continue
        if isinstance(t, RepresentationScope):
            ty = type_of(t)[0]
            prep = t.forward.body if isinstance(t.forward, Inverse) else Inverse(t.forward)
            start, end = i, i + 1
            replacement = _candidate(ty, prep, _spine(t.body, ty))
        elif isinstance(t, Inverse) and isinstance(t.body, (Seq, ExpInvolution)):
            match = _inlined(steps, i, 1) or _inlined(steps, i, -1)
            if match is None:
                continue
            start, end, replacement = match
        else:
            continue
        if replacement is not None and start >= consumed:
            out.extend(steps[consumed:start])
            out.append(replacement)
            consumed = end
    return balanced_seq(out + steps[consumed:]) if consumed else None
