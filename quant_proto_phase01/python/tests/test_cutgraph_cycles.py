import pytest
from pytket.circuit import OpType

from compile.cutgraph import CutGraphRefusal, Lowering, Sector


def test_cut_rejects_a_direct_wire_loop():
    low = Lowering()
    answer = low.placeholder("answer")

    with pytest.raises(CutGraphRefusal, match="cyclic wire connection: answer <- answer"):
        low.bind_placeholder(answer, answer, Sector())


def test_cut_rejects_a_wire_loop_through_another_port():
    low = Lowering()
    sector = Sector()
    question = low.placeholder("question")
    answer = low.placeholder("answer")
    low.bind_placeholder(question, answer, sector)

    with pytest.raises(CutGraphRefusal, match="answer <- question <- answer"):
        low.bind_placeholder(answer, question, sector)

    data = low.fresh("data")
    low.bind_placeholder(answer, data, sector)
    assert low.resolve(question) is data


def test_a_repeated_alias_does_not_close_a_wire_loop():
    low = Lowering()
    sector = Sector()
    question = low.placeholder("question")
    answer = low.placeholder("answer")
    low.bind_placeholder(question, answer, sector)
    low.bind_placeholder(question, answer, sector)

    data = low.fresh("data")
    low.bind_placeholder(answer, data, sector)
    assert low.resolve(question) is data


def test_cut_rejects_a_connection_between_ports_of_one_gate():
    low = Lowering()
    sector = Sector()
    data = low.fresh("data")
    answer = low.placeholder("answer")
    low.emit(("gate", OpType.CX, ()), [data, answer], sector)

    with pytest.raises(CutGraphRefusal, match="cut data -> answer: .*command 0 -> command 0"):
        low.bind_placeholder(answer, data, sector)


@pytest.mark.parametrize("guard_bits", [None, (1, 1), (0, 1)])
def test_cycle_check_respects_coherent_guards(guard_bits):
    low = Lowering()
    root = Sector()
    x, y = low.fresh("x"), low.fresh("y")
    a, b = low.placeholder("a"), low.placeholder("b")
    roots = [x, y]
    if guard_bits is None:
        left = right = root
    else:
        tag = low.fresh("tag")
        roots.append(tag)
        left, right = (Sector(((tag, bit),), parent=root) for bit in guard_bits)

    low.emit(("gate", OpType.CX, ()), [x, b], left)
    low.emit(("gate", OpType.CX, ()), [y, a], right)
    low.bind_placeholder(a, x, root)

    witness = "command 0 -> command 1 -> command 0"
    if guard_bits is None:
        with pytest.raises(CutGraphRefusal, match=f"cut y -> b: .*{witness}"):
            low.bind_placeholder(b, y, root)
        assert b.bound is None
    else:
        low.bind_placeholder(b, y, root)
        if guard_bits == (1, 1):
            with pytest.raises(CutGraphRefusal, match=witness):
                low.schedule(roots)
        else:
            assert [cmd.seq for cmd in low.schedule(roots)] == [0, 1]


@pytest.mark.parametrize("bit", [0, 1])
def test_wire_cycle_requires_compatible_guards(bit):
    low = Lowering()
    root = Sector()
    tag = low.fresh("tag")
    a, b = low.placeholder("a"), low.placeholder("b")
    low.bind_placeholder(a, b, Sector(((tag, 0),), parent=root))
    other = Sector(((tag, bit),), parent=root)

    if bit == 0:
        with pytest.raises(CutGraphRefusal, match="b <- a <- b"):
            low.bind_placeholder(b, a, other)
    else:
        low.bind_placeholder(b, a, other)
