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
