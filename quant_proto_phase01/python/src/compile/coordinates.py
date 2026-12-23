"""Bulk register operations. Preserve order and multiplicity of requests."""


def remaining(order, *occupied):
    """Stable difference. Build the membership index once per boundary."""
    used = set().union(*occupied)
    return tuple(w for w in order if w not in used)


def index_by_wire(order):
    """Same first-occurrence convention as sequence.index."""
    positions = {}
    for i, w in enumerate(order):
        positions.setdefault(w, i)
    return positions


def locate(order, requested):
    """Translate a batch of physical names into local coordinates."""
    at = index_by_wire(order)
    try:
        return tuple(at[w] for w in requested)
    except KeyError as error:
        raise ValueError(f"{error.args[0]!r} is not in register") from None
