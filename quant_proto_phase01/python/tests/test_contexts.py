"""Held arguments can cross a local edit only as untouched originals."""
from dataclasses import replace
import numpy as np
import pytest
from pytket import Circuit

from compile.to_pytket import compile as lower
from compile.sum_regions import _ground_block
from lang.terms import (Apply, ExpInvolution, Id, Lam, LetPair, Pair, Seq,
                        TagPerm, TwistPlus, Var)
from lang.types import Arrow, Plus, Q, Ten
from typing_.check import TypeCheckError, type_of
from typing_.contexts import producer, register, derive

q = Q()
op = Arrow(q, q)
arg = Ten(q, op)
use = Apply(Lam("p", arg, q, LetPair(
    "x", "f", q, op, Var("p", arg), Apply(Var("f", op), Var("x", q)))), Id(arg))


def stage(flip):
    return [((i,), ((i//2) ^ flip,), use) for i in range(4)]


def join(x=1, f=Id(Plus(q, q))):
    return [((0, x), (), f), ((3-x, 3), (), f)]


def program(*rows):
    return producer((q,)*4, (op, op), rows)


def seal(t):
    dom, cod = type_of(t)
    s, bank = dom.left, dom.right
    return Lam("b", bank, Arrow(s, cod), Lam("s", s, cod,
               Seq(Pair(Var("s", s), Var("b", bank)), t)))


def test_incomparable_local_contexts():
    # uv, uv, vu, vu. A single shared ordering of the bank is impossible.
    coin = ExpInvolution(.36, TwistPlus(q, q), Plus(q, q))
    p = program(stage(0), join(f=coin), stage(1))
    d = derive(p)
    assert d.views[1] == register([Ten(Plus(q, q), op)]*2)
    assert not any(d.residual)
    for rw in (False, True):
        result = lower(seal(p), rewrite=rw)
        assert result.circuit.n_qubits == 10


def test_regroup_alone_is_erased():
    a = lower(seal(program(stage(0), stage(1))))
    b = lower(seal(program(stage(0), join(), stage(1))))
    assert a.circuit == b.circuit and a.physical_perm == b.physical_perm


def test_types_and_cardinality_do_not_identify_variables():
    with pytest.raises(TypeCheckError, match="different original"):
        program(stage(0), join(2), stage(1))


def test_proof_is_rechecked_at_type_inference():
    t = program(stage(0), join(), stage(1))
    bad = tuple((m, a) for m, a, _ in join(2))
    with pytest.raises(TypeCheckError, match="different original"):
        type_of(replace(t, proof=(t.proof[0], bad, t.proof[2])))


def test_no_repeated_use_or_missing_alternative():
    with pytest.raises(TypeCheckError, match="unavailable"):
        program(stage(0), stage(0))
    with pytest.raises(TypeCheckError, match="partition"):
        program(stage(0), join()[:1])


def test_no_free_or_copied_input_in_map():
    bad = Apply(Lam("x", q, q, Var("z", q)), Id(q))
    with pytest.raises(TypeCheckError, match="free variable"):
        producer([q], [op], [[((0,), (), bad)]])
    bad = Apply(Lam("x", q, Ten(q,q), Pair(Var("x", q), Var("x", q))), Id(q))
    with pytest.raises(TypeCheckError, match="nonlinear"):
        producer([q], [op], [[((0,), (), bad)]])


@pytest.mark.parametrize("d", (3, 5, 6))
def test_ragged_local_edit_preserves_the_phase_on_every_sibling(d):
    reg = register([q]*d)
    p = list(range(2*d))
    p[1], p[-1] = p[-1], p[1]
    theta = -.41
    commands, phase = _ground_block(ExpInvolution(theta, TagPerm(tuple(p), reg), reg))
    circuit = Circuit((2*d-1).bit_length())
    for command in commands:
        circuit.add_gate(command.op, command.qubits)
    circuit.add_phase(phase)
    want = np.eye(1 << circuit.n_qubits, dtype=complex)
    eye = np.eye(2*d)
    want[:2*d, :2*d] = np.cos(theta)*eye + 1j*np.sin(theta)*eye[:, p]
    np.testing.assert_allclose(circuit.get_unitary(), want, atol=1e-11)


def test_not_a_coercion_on_an_independent_sum():
    t = program(stage(0), stage(1))
    alien = register([Ten(q, Ten(op, op))]*4)
    with pytest.raises(TypeCheckError, match="matching interfaces"):
        type_of(Seq(Id(alien), t))
    with pytest.raises(TypeCheckError, match="missing argument use"):
        type_of(program(stage(0)))


def test_ground_identity_can_retain_a_consumed_data_cell():
    # Id here packs the original argument with the state. It must get
    # its argument even though the map has no operations.
    t = producer((q, q), (q,), [[((0,), (0,), Id(Ten(q,q))),
                                 ((1,), (0,), Id(Ten(q,q)))]])
    assert lower(seal(t)).circuit.n_qubits == 6
