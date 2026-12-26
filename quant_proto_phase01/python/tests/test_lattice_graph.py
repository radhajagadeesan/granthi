"""Compare a single open compiled term to two independent references."""
from time import perf_counter
from dataclasses import replace
import numpy as np
from lang.terms import ExpInvolution, TagPerm
import pytest
from operation_lattice import Slot, subsets, walk
from operation_lattice.matrix import synth, Edge as MatrixEdge
from operation_lattice._coins import as_term
from ._lattice import read, explicit_permutation, haar


def mask(s):
    return sum(1<<i for i in s)


def final_order(edges):
    # Track lane numbering alone, before any input or coin is known.
    lanes={}
    for v in sorted({mask(e.source) for e in edges}):
        ids=[l for j,e in enumerate(edges) if mask(e.target)==v for l in lanes.pop(j)]
        if not v:
            ids=list(range(sum(e.memory for e in edges if not e.source)))
        for j,e in enumerate(edges):
            if mask(e.source)==v:
                lanes[j],ids=ids[:e.memory],ids[e.memory:]
        assert not ids
    return [l for j in sorted(lanes) for l in lanes[j]]


def operator(slots,edges,coins):
    # Row and column order in operation_lattice.matrix.synth is (state, lab_0,...,lab_n).
    mats=[MatrixEdge(mask(e.source),mask(e.target),2*e.memory,2*e.memory,
                     np.kron(np.eye(e.memory),explicit_permutation([1,0])))
          for e in edges]
    return synth([(2,2)]*len(slots),mats,coins)


def trial(n, reverse=False, dense=False):
    slots=tuple(Slot(i) for i in range(n))
    edges=subsets(slots)
    order=final_order(edges)
    coins={}
    size=len(order)
    def edit(s,ids,reg):
        r=mask(s)
        d=len(ids)
        if dense:
            u=haar(np.random.default_rng(1400+r),2*d)
            term=as_term(u)
        else:
            # Swap the outermost two ports conditioned on the previous reply.
            # In particular, this is not a unitary on the address alone.
            p=list(range(2*d))
            p[1],p[-1]=p[-1],p[1]
            angle=.23+.011*r
            u=np.eye(2*d)*np.cos(angle)+1j*np.sin(angle)*np.eye(2*d)[:,p]
            term=ExpInvolution(angle,TagPerm(tuple(p),reg),reg)
        if len(s)==n:
            u = u @ np.kron(np.eye(size)[:,order],np.eye(2))
        coins[r]=u
        return term
    start=perf_counter()
    t=walk(slots,edges,edit,reverse=reverse)
    ref=operator(slots,edges,coins)
    a=read(t,len(ref),materialize=reverse,rewrite=not reverse)
    err=np.max(abs(a-ref))
    print("full",n,"vertices",len(coins),"edges",len(edges),"ports",size,
          "dense",dense,"reverse",reverse,"columns",len(a),"err",err,
          "s",round(perf_counter()-start,2),flush=True)
    assert len(coins)==2**n and len(edges)==n*2**(n-1) and err<1e-10
    return a


@pytest.mark.parametrize("n", (2,3,4))
def test_every_subset(n):
    a = trial(n)
    b = trial(n, reverse=True)
    np.testing.assert_allclose(a, b, atol=1e-10)


@pytest.mark.parametrize("n", (2,3))
def test_full_coins(n):
    trial(n,dense=True)


def test_restricted_orders_and_invalid_charts():
    from lang.terms import Id
    bank = tuple(Slot(i) for i in range(3))
    # The three orders satisfying 0 before 1. Lanes have unequal multiplicities.
    edges = subsets(bank, enabled=lambda s,i: i!=1 or 0 in s)
    assert sorted(e.memory for e in edges if not e.source)==[1,2]
    p=walk(bank,edges,lambda s,ids,reg: Id(reg))
    a=read(p,48)
    np.testing.assert_allclose(a.conj().T@a, np.eye(48), atol=1e-10)
    with pytest.raises(ValueError,match="unbalanced"):
        walk(bank,edges[:-1]+(replace(edges[-1],memory=4),),lambda s,ids,reg: Id(reg))
    with pytest.raises(ValueError,match="fresh"):
        walk(bank,(replace(edges[0],use=(0,0)),),lambda s,ids,reg: Id(reg))
    with pytest.raises(ValueError,match="complete order"):
        subsets(bank,enabled=lambda s,i: i!=1)


def test_infer_carried_state_from_slots_and_enabled_orders():
    from lang.terms import Id
    from lang.types import Arrow, Q, Ten, Plus
    from typing_.check import type_of

    q = Q()
    qq = Ten(q, q)
    slots = Slot("f", Arrow(q, qq)), Slot("g", Arrow(qq, q))

    def run(**options):
        return walk(slots, subsets(slots, **options), lambda used, ids, reg: Id(reg))

    # Either order. Inputs: state[0:2], F replies, G reply.
    # Outputs: final state, F question, G questions. In FG, wire 0
    # bypasses both calls. In GF, G needs the entire initial pair.
    p = run()
    dom, cod = type_of(p)
    assert dom.left == cod == Plus(qq, qq)
    expected = np.zeros((64, 64))
    expected[:32, :32] = explicit_permutation([0, 4, 1, 2, 3])
    expected[32:, 32:] = explicit_permutation([2, 3, 4, 0, 1])
    for rw in (False, True):
        np.testing.assert_allclose(read(p, 64, rewrite=rw), expected, atol=1e-12)

    # F before G. Its output already supplies both of G's input factors.
    p = run(enabled=lambda s, i: i == 0 or 0 in s)
    dom, cod = type_of(p)
    assert dom.left == cod == q
    np.testing.assert_allclose(read(p, 16), explicit_permutation([3, 0, 1, 2]), atol=1e-12)


def test_same_width_does_not_make_ground_types_interchangeable():
    from lang.terms import Id
    from lang.types import Arrow, Plus, Q, Unit, semantic_dim
    from typing_.check import type_of

    q, bit = Q(), Plus(Unit(), Unit())
    slots = Slot("f", Arrow(bit, q)), Slot("g", Arrow(q, bit))
    p = walk(slots, subsets(slots), lambda used, ids, reg: Id(reg))
    # Two choices of order, each requiring one qubit and one bit.
    dom, cod = type_of(p)
    assert dom.left == cod and semantic_dim(cod) == 8
    assert p.slots == (slots[0].ty, slots[1].ty)
    a = read(p, 32)
    np.testing.assert_allclose(a.conj().T @ a, np.eye(32), atol=1e-12)


def test_all_two_slot_widths_through_two_qubits():
    """Independent reference by substitution of free wire indices, in both orders."""
    from itertools import product
    from lang.terms import Id
    from lang.types import Arrow, Q, Ten, Unit, width
    from typing_.check import type_of

    words = (Unit(), Q(), Ten(Q(), Q()))
    for widths in product(range(3), repeat=4):
        asks, replies = widths[::2], widths[1::2]
        slots = tuple(Slot(k, Arrow(words[asks[k]], words[replies[k]])) for k in (0, 1))
        p = walk(slots, subsets(slots), lambda used, ids, reg: Id(reg))
        # Each slot may be first. The second can use the first reply.
        initial = max(*asks, sum(asks) - min(replies))
        assert width(type_of(p)[0].left) == 1 + initial
        n = 1 << (initial + sum(replies))
        expected = np.zeros((2*n, 2*n))
        for label, order in enumerate(((0, 1), (1, 0))):
            state = list(range(initial))
            questions = [None, None]
            for k in order:
                cut = len(state) - asks[k]
                questions[k] = state[cut:]
                start = initial + sum(replies[:k])
                state = state[:cut] + list(range(start, start + replies[k]))
            block = slice(label*n, (label+1)*n)
            expected[block, block] = explicit_permutation(state + questions[0] + questions[1])
        for rw, mat in product((False, True), repeat=2):
            actual = read(p, 2*n, rewrite=rw, materialize=mat)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0,
                                       err_msg=str((widths, rw, mat)))
