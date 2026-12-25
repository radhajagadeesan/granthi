"""Compare indexed guard scheduling with the direct pairwise definitions."""
import random

from pytket.circuit import OpType

from compile.cutgraph import Command, Lowering, _ordered_pairs


def _gate(number, line, guard):
    return Command(("gate", OpType.X, ()), [line], guard, number)


def _compatible(left, right):
    a = {(line, occurrence): bit for line, bit, occurrence in left}
    b = {(line, occurrence): bit for line, bit, occurrence in right}
    return all(a[k] == b[k] for k in a.keys() & b.keys())


def _scan_pairs(seq, reads):
    for j, right in enumerate(seq):
        for i, left in enumerate(seq[:j]):
            if left is not right and reads[i] & reads[j]:
                continue
            if _compatible(left.guard, right.guard):
                yield i, j


def _scan_hoist(order):
    """Greedily merge the first reachable complementary pair, then restart."""
    def lines(c):
        return set(c.phys) | {line for line, _, _ in c.guard}

    for i, left in enumerate(order):
        if not left.guard:
            continue
        line, bit, occ = left.guard[-1]
        other = left.guard[:-1] + [(line, 1 - bit, occ)]
        for j in range(i + 1, len(order)):
            right = order[j]
            if (right.op, right.phys, right.guard) == (left.op, left.phys, other):
                order[i] = Command(left.op, left.phys, left.guard[:-1], left.seq)
                del order[j]
                return _scan_hoist(order)
            if lines(left) & lines(right) and (
                _compatible(right.guard, other) or _compatible(right.guard, left.guard)
            ):
                break
    return order


def test_guard_index_matches_pairwise_definition():
    rng = random.Random(357)
    low = Lowering()
    x, y, z = (low.fresh() for _ in range(3))
    tests = [(x, 0), (x, 1), (y, 2), (z, 3)]
    for _ in range(100):
        seq = []
        for i in range(rng.randrange(6, 35)):
            if seq and rng.random() < 0.1:
                seq.append(rng.choice(seq))  # repeated command incidence
                continue
            guards = [(q, rng.randrange(2), occ)
                      for q, occ in rng.sample(tests, rng.randrange(5))]
            seq.append(_gate(i, rng.choice([x, y, z]), guards))
        reads = [{o for q, _, o in c.guard if q is x and x not in c.phys} for c in seq]
        assert sorted(_ordered_pairs(seq, reads)) == sorted(_scan_pairs(seq, reads))


def test_long_chain_excludes_alternatives_but_retains_distant_self_loop():
    low = Lowering()
    data = low.fresh()
    tags = [low.fresh() for _ in range(12)]
    commands = [_gate(i, data, [(q, (i >> k) & 1, 5) for k, q in enumerate(tags)])
                for i in range(4096)]
    seq = commands + [commands[0], commands[2048], commands[-1]]
    assert sorted(_ordered_pairs(seq, [set()] * len(seq))) == [
        (0, 4096), (2048, 4097), (4095, 4098)
    ]


def test_supply_reverses_only_the_applicable_incidence():
    low = Lowering()
    data, tag, ph = low.fresh(), low.fresh(), low.placeholder("answer")
    choice = [(tag, 1, 3)]
    body = _gate(0, ph, [])
    same = _gate(1, data, choice)
    other = _gate(2, data, [(tag, 0, 3)])
    low.commands = [body, same, other]
    ph.bound = data
    ph.timeline.append(body)
    data.timeline.extend([("bind", ph), same, other, ("supply", ph, choice)])
    assert low._command_dependencies([data]) == {0: {2}, 1: {0}, 2: set()}


def test_hoist_matches_ordered_scan_with_intervening_commands():
    rng = random.Random(483)
    low = Lowering()
    tags = [low.fresh(), low.fresh()]
    data = [low.fresh(), low.fresh()]
    for _ in range(100):
        order = []
        for i in range(25):
            if order and rng.random() < .4:
                left = rng.choice(order)
                if left.guard:
                    q, bit, occ = left.guard[-1]
                    guard = left.guard[:-1] + [(q, 1-bit, occ)]
                    order.append(_gate(i, left.phys[0], guard))
                    continue
            guard = [(q, rng.randrange(2), rng.randrange(2))
                     for q in tags[:rng.randrange(3)]]
            order.append(_gate(i, rng.choice(data), guard))
        assert low.hoist_common(order.copy()) == _scan_hoist(order.copy())


def test_earlier_match_becomes_possible_after_nested_merge():
    low = Lowering()
    x, a, b, unrelated = (low.fresh() for _ in range(4))
    first = _gate(0, x, [(a, 0, 1)])
    gap = _gate(1, unrelated, [])
    order = [first, gap] + [
        _gate(i+2, x, [(a, 1, 1), (b, i, 2)]) for i in (0, 1)
    ]
    assert low.hoist_common(order) == [_gate(0, x, []), gap]


def test_distinct_decisions_and_raw_guard_lines_stay_distinct():
    low = Lowering()
    x, a, alias = low.fresh(), low.fresh(), low.placeholder("alias")
    alias.bound = a
    for other, occ in [(a, 2), (alias, 1)]:
        seq = [_gate(0, x, [(a, 0, 1)]), _gate(1, x, [(other, 1, occ)])]
        assert list(_ordered_pairs(seq, [set(), set()])) == [(0, 1)]
        assert low.hoist_common(seq.copy()) == seq


def test_hoist_does_not_rebuild_keys_for_unrelated_commands(monkeypatch):
    low = Lowering()
    tag = low.fresh()
    calls = 0
    key = low._cmd_key

    def count(cmd, resolve):
        nonlocal calls
        calls += 1
        return key(cmd, resolve)

    monkeypatch.setattr(low, "_cmd_key", count)
    prefix = [_gate(i, low.fresh(), [(tag, 0, 1)]) for i in range(32)]
    order = prefix.copy()
    for i in range(256):
        data = low.fresh()
        order.extend(_gate(len(prefix) + 2*i + b, data, [(tag, b, 1)]) for b in (0, 1))
    result = low.hoist_common(order)
    assert result[:len(prefix)] == prefix
    assert len(result) == len(prefix) + 256
    assert all(not cmd.guard for cmd in result[len(prefix):])
    assert calls <= len(prefix) + 512


def test_intervening_touch_blocks_a_match_only_in_a_compatible_sector():
    low = Lowering()
    x, a, b = (low.fresh() for _ in range(3))
    left, right = [_gate(i * 2, x, [(a, 0, 1), (b, i, 2)]) for i in (0, 1)]
    for line in (x, a, b):
        barrier = _gate(1, line, [])
        order = [left, barrier, right]
        assert low.hoist_common(order.copy()) == order
    exclusive = Command(("gate", OpType.Z, ()), [x], [(a, 1, 1)], 1)
    assert low.hoist_common([left, exclusive, right]) == [
        _gate(0, x, [(a, 0, 1)]), exclusive
    ]


def test_prepare_same_gate_on_opposite_sides_of_pending_call():
    """The second delivery prepares the pending Z before it runs.
    The two identical X gates straddle Z, even though consecutive in
    recording order. Merging them loses a relative minus sign."""
    low = Lowering()
    tag, target = low.fresh(), low.fresh()
    pending = low.placeholder("answer")
    zero, one = [(tag, 0, 1)], [(tag, 1, 1)]
    z = low._record(Command(("gate", OpType.Z, ()), [pending], []))
    low._bind_line(pending, target, zero)
    left, right = [low._record(_gate(i, target, g))
                   for i, g in enumerate((zero, one), 1)]
    target.timeline.append(("supply", pending, one))
    assert low.schedule([tag, target]) == [right, z, left]


def test_post_schedule_hoist_checks_resolved_touches():
    low = Lowering()
    tag, target = low.fresh(), low.fresh()
    alias = low.placeholder("answer")
    alias.bound = target
    left, right = [_gate(2*i, target, [(tag, i, 1)]) for i in (0, 1)]
    barrier = Command(("gate", OpType.Z, ()), [alias], [], 1)
    order = [left, barrier, right]
    assert low.hoist_common(order.copy()) == order


def test_nested_join_exports_displaced_lines_and_supplier():
    """A guarded delivery exchanges the supplier and a live bystander.
    Both later calls must see the common placement after leaving the case."""
    from compile.cutgraph import Data, Sector
    from lang.types import Q
    low = Lowering()
    parent = Sector()
    tag, old, new, other = (low.fresh() for _ in range(4))
    ph = low.placeholder("previous question")
    low.bind_placeholder(ph, old, parent)
    arms = [Sector([(tag, i, 1)], parent=parent) for i in (0, 1)]
    for arm in arms:
        low.bind_placeholder(ph, new, arm)
    result = low.join_alternatives(arms, [Data([other])] * 2, Q(), parent)
    assert low.qline(parent, result.lines[0]) is other
    assert low.qline(parent, ph) is old
    assert low.qline(parent, new) is old
    assert low.qline(parent, old) is new
