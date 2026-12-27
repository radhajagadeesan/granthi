"""Exact ordered basis codes for independent factors on known wires.

A placement gives an injective map on each factor. Disjointness makes their
product injective without enumerating it. The factor order is semantic.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import prod
from operator import index

from lang.analysis import facts, remember


def _scatter(code, wires, width):
    out = 0
    for w in reversed(wires):
        out |= (code & 1) << (width - 1 - w)
        code >>= 1
    return out


def _gather(code, wires, width):
    out = 0
    for w in wires:
        out = (out << 1) | ((code >> (width - 1 - w)) & 1)
    return out


def code_count(codes):
    """Cardinality as a Python integer, including layouts too large for len()."""
    if type(codes) is tuple:
        return len(codes)
    if isinstance(codes, _Codes):
        return codes.__len__()
    if isinstance(codes, range):
        if codes.step > 0:
            return max(0, (codes.stop - codes.start + codes.step - 1) // codes.step)
        return max(0, (codes.start - codes.stop - codes.step - 1) // -codes.step)
    return len(codes)


class _Codes(Sequence):
    """A read-only sequence with an exact structural equality fast path."""

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self._code(j) for j in range(*i.indices(code_count(self))))
        i = index(i)
        if i < 0:
            i += code_count(self)
        if not 0 <= i < code_count(self):
            raise IndexError(i)
        return self._code(i)

    def __bool__(self):
        return code_count(self) > 0

    def __iter__(self):
        return (self._code(i) for i in range(code_count(self)))

    def __contains__(self, value):
        # Sequence membership compares by equality, not by __index__. Keep
        # that behavior for values with other equality implementations.
        if type(value) in (int, bool):
            return self._contains_code(value)
        return super().__contains__(value)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, Sequence):
            return NotImplemented
        if code_count(self) != code_count(other):
            return False
        if (isinstance(self, OrderedCodes) and isinstance(other, OrderedCodes)
                and self.width == other.width
                and self._bits is not None and other._bits is not None):
            return self.fixed == other.fixed and self._bits == other._bits
        if type(self) is type(other) and self._key() == other._key():
            return True
        if (isinstance(self, OrderedCodes) and isinstance(other, range)
                and other == range(1 << self.width) and self.is_bit_placement()):
            # An identity projection is often a range. Compare the schedule
            # instead of enumerating every word before a reordered join.
            return self.wire_order() == tuple(range(self.width))
        if isinstance(self, OrderedCodes) and isinstance(other, OrderedCodes):
            if self.is_bit_placement() and other.is_bit_placement():
                return False  # their ordinal bits or fixed bits differ
        return all(a == b for a, b in zip(self, other))

    def __repr__(self):
        return f"{type(self).__name__}(size={code_count(self)}, start={self[:6]})"


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class OrderedCodes(_Codes):
    width: int
    factors: tuple
    fixed: int = 0
    _size: int = field(init=False, repr=False)
    _factor_mask: int = field(init=False, repr=False)
    # Ordinal bit -> physical wire, only for immutable binary products.
    _bits: tuple | None = field(init=False, repr=False)

    def __post_init__(self):
        if not 0 <= self.fixed < (1 << self.width):
            raise ValueError("fixed code is outside its register")
        used = set()
        binary = type(self.factors) is tuple
        for part in self.factors:
            codes, wires = part
            binary = (binary and type(part) is tuple and type(codes) is tuple
                      and codes == (0, 1) and type(wires) is tuple and len(wires) == 1
                      and type(wires[0]) is int)
            if not valid_codes(codes, len(wires)):
                raise ValueError("factor is not an injective code list on its wires")
            for wire in wires:
                if not 0 <= wire < self.width or wire in used:
                    raise ValueError("code factors overlap or leave the register")
                if self.fixed & (1 << (self.width - 1 - wire)):
                    raise ValueError("fixed code overlaps a factor")
                used.add(wire)
        bits = tuple(ws[0] for _, ws in self.factors) if binary else None
        object.__setattr__(self, "_bits", bits)
        size = 1 << len(bits) if binary else prod(code_count(c) for c, _ in self.factors)
        object.__setattr__(self, "_size", size)
        object.__setattr__(self, "_factor_mask", sum(1 << (self.width - 1 - w) for w in used))

    def __len__(self):
        return self._size

    def _key(self):
        # Bit positions are relative to the LSB of a code word.
        return (self.fixed, tuple((c, tuple(self.width - 1 - w for w in ws))
                                  for c, ws in self.factors))

    def _code(self, i):
        out = self.fixed
        for codes, wires in reversed(self.factors):
            i, j = divmod(i, code_count(codes))
            out |= _scatter(codes[j], wires, self.width)
        return out

    def _contains_code(self, value):
        if (value & ~self._factor_mask) != self.fixed:
            return False
        return all(_gather(value, wires, self.width) in codes for codes, wires in self.factors)

    def place(self, wires, width, fixed=0):
        if (len(wires) != self.width or len(set(wires)) != len(wires)
                or any(not 0 <= w < width for w in wires)):
            raise ValueError("code placement must be injective and fill the source width")
        if self._bits is not None:
            return _binary_layout(width, tuple(wires[w] for w in self._bits),
                                  fixed | (_scatter(self.fixed, wires, width) if self.fixed else 0))
        return OrderedCodes(width,
                            tuple((c, tuple(wires[w] for w in ws))
                                  for c, ws in self.factors),
                            fixed | _scatter(self.fixed, wires, width))

    def restrict(self, wires):
        """Project onto an issued cut if all factor wires sit inside it."""
        at = {w: i for i, w in enumerate(wires)}
        if any(w not in at for _, ws in self.factors for w in ws):
            return None
        return OrderedCodes(len(wires),
                            tuple((c, tuple(at[w] for w in ws))
                                  for c, ws in self.factors),
                            _gather(self.fixed, wires, self.width))

    def is_bit_placement(self):
        return self._bits is not None or all(
            c == (0, 1) and len(ws) == 1 for c, ws in self.factors)

    def wire_order(self):
        if self.fixed or len(self.factors) != self.width or not self.is_bit_placement():
            return None
        out = [0] * self.width
        for old, (_, (new,)) in enumerate(self.factors):
            out[new] = old
        return tuple(out)

    def index(self, value, start=0, stop=None):
        try:
            value = index(value)
        except TypeError:
            raise ValueError(f"{value!r} is not a code in this layout") from None
        if not 0 <= value < (1 << self.width):
            raise ValueError(f"{value!r} is not a code in this layout")
        label, rebuilt = 0, self.fixed
        for codes, wires in self.factors:
            local = _gather(value, wires, self.width)
            label = label * code_count(codes) + codes.index(local)
            rebuilt |= _scatter(local, wires, self.width)
        lo, hi, _ = slice(start, stop).indices(code_count(self))
        if value != rebuilt or not lo <= label < hi:
            raise ValueError(f"{value!r} is not a code in this layout")
        return label


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class TaggedCodes(_Codes):
    """An ordered disjoint sum of payload codes under distinct tags."""

    tag_bits: int
    payload_bits: int
    branches: tuple  # (child codes, child width) in tag order

    def __post_init__(self):
        if len(self.branches) > (1 << self.tag_bits) or any(
            not 0 <= w <= self.payload_bits or not valid_codes(c, w)
            for c, w in self.branches
        ):
            raise ValueError("invalid tagged code layout")

    @property
    def width(self):
        return self.tag_bits + self.payload_bits

    def __len__(self):
        return sum(code_count(c) for c, _ in self.branches)

    def _key(self):
        return self.tag_bits, self.payload_bits, self.branches

    def _code(self, i):
        for tag, (codes, width) in enumerate(self.branches):
            if i < code_count(codes):
                return (tag << self.payload_bits) | (codes[i] << (self.payload_bits - width))
            i -= code_count(codes)
        raise IndexError(i)

    def _contains_code(self, value):
        if not self.branches:
            return False
        tag, payload = divmod(value, 1 << self.payload_bits)
        if not 0 <= tag < len(self.branches):
            return False
        codes, width = self.branches[tag]
        local, padding = divmod(payload, 1 << (self.payload_bits - width))
        return not padding and local in codes

    def index(self, value, start=0, stop=None):
        try:
            value = index(value)
        except TypeError:
            raise ValueError(f"{value!r} is not a tagged code") from None
        if not 0 <= value < (1 << self.width):
            raise ValueError(f"{value!r} is not a tagged code")
        tag, payload = divmod(value, 1 << self.payload_bits)
        if tag >= len(self.branches):
            raise ValueError(f"{value!r} carries an unused tag")
        codes, width = self.branches[tag]
        local, padding = divmod(payload, 1 << (self.payload_bits - width))
        if padding:
            raise ValueError(f"{value!r} carries nonzero padding")
        label = sum(code_count(c) for c, _ in self.branches[:tag]) + codes.index(local)
        lo, hi, _ = slice(start, stop).indices(code_count(self))
        if not lo <= label < hi:
            raise ValueError(f"{value!r} lies outside the requested interval")
        return label


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class UnitFibres(_Codes):
    """The multiplicities of an identity projection."""

    size: int

    def __len__(self):
        return self.size

    def _key(self):
        return self.size

    def _code(self, i):
        return 1

    def _contains_code(self, value):
        return self.size > 0 and value == 1


def valid_codes(codes, width):
    """Validate explicit codes, or read the proof supplied by a layout."""
    if type(codes) is not tuple and isinstance(codes, (OrderedCodes, TaggedCodes)):
        return codes.width <= width
    # Cache only successful proofs for built-in immutable small tables.
    # False and 0 compare equal, so value-based lookup before validation
    # could admit a malformed table. Keep a strong identity key instead.
    table = (facts(valid_codes) if type(codes) is tuple
             and type(width) is int and len(codes) <= 256 else None)
    if table is not None and (id(codes), width) in table:
        return True
    if not (all(type(c) is int and 0 <= c < (1 << width) for c in codes)
            and len(set(codes)) == code_count(codes)):
        return False
    if table is not None:
        remember(table, (id(codes), width), codes)
    return True


def same_ordered_codes(left, right):
    """Compare exact code sequences, using structural equality when available."""
    if isinstance(left, _Codes):
        return left == right
    if isinstance(right, _Codes):
        return right == left
    if type(left) is type(right) and type(left) in (tuple, list, range):
        return left == right
    return (code_count(left) == code_count(right)
            and all(a == b for a, b in zip(left, right)))


def place_codes(codes, wires, width, fixed=0):
    wires = tuple(wires)
    if isinstance(codes, OrderedCodes) and codes.width == len(wires):
        return codes.place(wires, width, fixed)
    if isinstance(codes, TaggedCodes) and codes.width == len(wires):
        return OrderedCodes(width, ((codes, wires),), fixed)
    return tuple(_scatter(c, wires, width) | fixed for c in codes)


def _binary_layout(width, positions, fixed=0):
    """Intern one checked placement, independent of the tensor bracketing.

    A hit certifies the numerical layout only. A cut still checks its
    own factor identities, projections and support. Do not retain mutable
    inputs or let bool/int equality bypass the constructor's checks.
    """
    table = facts(_binary_layout)
    if (table is None or type(width) is not int or type(fixed) is not int
            or not all(type(w) is int for w in positions)):
        return OrderedCodes(width, tuple(((0, 1), (w,)) for w in positions), fixed)
    key = width, positions, fixed
    found = table.get(key)
    if found is None:
        found = OrderedCodes(width, tuple(((0, 1), (w,)) for w in positions), fixed)
        remember(table, key, found, limit=256)
    return found


def _binary_product(parts, width):
    """Compose checked ordinal maps directly, including holes and constants."""
    bits, fixed = [], 0
    for codes, wires in parts:
        if isinstance(codes, OrderedCodes) and codes._bits is not None and codes.width == len(wires):
            bits.extend(wires[i] for i in codes._bits)
            if codes.fixed:
                fixed |= _scatter(codes.fixed, wires, width)
        elif type(codes) is tuple and len(codes) == 1:
            fixed |= _scatter(codes[0], wires, width)
        elif (type(codes) is tuple and len(codes) == 1 << len(wires)
              and all(i == c for i, c in enumerate(codes))):
            bits.extend(wires)
        else:
            return None
    return _binary_layout(width, tuple(bits), fixed)


def product_codes(parts, width):
    """Construct the lexicographic product on disjoint ordered placements."""
    parts = tuple((codes, tuple(wires)) for codes, wires in parts)
    placements = tuple(w for _, wires in parts for w in wires)
    if len(set(placements)) != len(placements) or any(
        not 0 <= w < width for w in placements
    ):
        raise ValueError("product placements overlap or leave the register")
    if any(not valid_codes(c, len(wires)) for c, wires in parts):
        raise ValueError("invalid tensor factor codes")
    if not any(type(c) is not tuple and isinstance(c, (OrderedCodes, TaggedCodes))
               for c, _ in parts):
        if prod(code_count(c) for c, _ in parts) <= 256:
            # Keys include the exact physical order, all holes and every
            # factor's ordered alphabet. All codes have passed validation.
            table = facts(product_codes)
            if (table is not None and type(width) is int
                    and all(type(c) is tuple for c, _ in parts)
                    and all(type(w) is int for w in placements)):
                key = width, parts
                if key in table:
                    return table[key]
            else:
                table = None
            out = (0,)
            for codes, wires in parts:
                placed = place_codes(codes, wires, width)
                out = tuple(a | b for a in out for b in placed)
            if table is not None:
                remember(table, key, out, limit=256)
            return out
    binary = _binary_product(parts, width)
    if binary is not None:
        return binary
    factors = []
    fixed = 0
    for codes, wires in parts:
        if isinstance(codes, OrderedCodes) and codes.width == len(wires):
            # Placements were checked in bulk above. Relabel directly into
            # the final descriptor, avoiding a temporary validated product.
            factors.extend((c, tuple(wires[w] for w in ws))
                           for c, ws in codes.factors)
            fixed |= _scatter(codes.fixed, wires, width)
        elif code_count(codes) == 1:
            fixed |= _scatter(codes[0], wires, width)
        elif (not isinstance(codes, TaggedCodes) and code_count(codes) == (1 << len(wires))
              and all(i == c for i, c in enumerate(codes))):
            factors.extend(((0, 1), (w,)) for w in wires)
        else:
            factors.append((codes, wires))
    return _placed_product(width, tuple(factors), fixed)


def _placed_product(width, factors, fixed):
    """Share only the checked numerical product, never ownership or routes.

    Key on the exact ordered positions and keep the component tuples alive
    in the value. Nested and mutable tables use ordinary validation.
    """
    table = facts(_placed_product)
    if (table is None or type(width) is not int or type(fixed) is not int
            or len(factors) > 256 or any(
                type(c) is not tuple or type(ws) is not tuple or
                any(type(w) is not int for w in ws) for c, ws in factors)):
        return OrderedCodes(width, factors, fixed)
    key = width, fixed, tuple((id(c), ws) for c, ws in factors)
    found = table.get(key)
    if found is None:
        found = OrderedCodes(width, factors, fixed)
        remember(table, key, found, limit=256)
    return found


def tensor_codes(left, left_width, right, right_width):
    width = left_width + right_width
    return product_codes(((left, range(left_width)),
                          (right, range(left_width, width))), width)


def concat_codes(parts):
    """Tensor factors in their given order on adjacent wires."""
    placed, width = [], 0
    for codes, factor_width in parts:
        placed.append((codes, range(width, width + factor_width)))
        width += factor_width
    return product_codes(placed, width)


def identity_projection(codes):
    labels, sizes = range(code_count(codes)), UnitFibres(code_count(codes))
    if isinstance(codes, (OrderedCodes, TaggedCodes)):
        return labels, sizes
    return tuple(labels), tuple(sizes)


def tagged_codes(tag_bits, payload_bits, branches):
    layout = TaggedCodes(tag_bits, payload_bits, tuple(branches))
    return tuple(layout) if code_count(layout) <= 256 else layout


def inverse_order(new_to_old):
    if sorted(new_to_old) != list(range(len(new_to_old))):
        raise ValueError("wire order is not a permutation")
    inverse = [0] * len(new_to_old)
    for new, old in enumerate(new_to_old):
        inverse[old] = new
    return tuple(inverse)


def wire_codes(new_to_old):
    inverse = inverse_order(new_to_old)
    return _binary_layout(len(inverse), tuple(inverse))


def permute_codes(codes, new_to_old):
    inverse = inverse_order(new_to_old)
    if all(i == w for i, w in enumerate(inverse)):
        return codes
    return place_codes(codes, inverse, len(new_to_old))
