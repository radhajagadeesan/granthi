"""Small dense synthesis of the signed operator. Semantics experiment, not a type checker.

Each entry of ports is (positive dimension, negative dimension).
An edge goes from the set of already consumed slots to a strict superset.
Edges have port multiplicity, so two edges can have the same endpoints.
External slots use canonical increasing order. Each edge is a legal primitive
by hypothesis. Squareness alone cannot certify a higher-order implementation.
"""
from dataclasses import dataclass
from math import prod

import numpy as np

@dataclass
class Edge:
    tail: int
    head: int
    p: int
    q: int
    op: np.ndarray

def unitary(u):
    n,m=u.shape
    assert n==m
    return float(np.max(abs(u.conj().T@u-np.eye(n))))

def synth(ports,edges,coins):
    """Fold over subsets. Do not enumerate or keep a record of the paths."""
    n=len(ports)
    first, last = 0, (1<<n)-1
    assert n>0
    def dims(k):
        return [d[k>>i & 1] for i,d in enumerate(ports)]
    for e in edges:
        assert 0<=e.tail<e.head<=last and (e.tail & e.head)==e.tail
        assert e.tail in coins and e.head in coins
    size=coins[first].shape[1]*prod(dims(first))
    blocks={}
    for k in sorted(coins):
        legs=dims(k)
        v=coins[k]
        assert unitary(v)<1e-10
        incoming=[blocks.pop(i) for i,e in enumerate(edges) if e.head==k]
        if k==first:
            a=np.eye(size).reshape((v.shape[1],*legs,size))
        else:
            a=np.concatenate(incoming,axis=0)
        # All incident alternatives share the same types of unused arguments.
        b=(v@a.reshape(a.shape[0],-1)).reshape((v.shape[0],*legs,size))
        if k==last:
            assert not blocks and b.size==size**2
            return b.reshape(size,size)
        start=0
        for i,e in enumerate(edges):
            if e.tail!=k: continue
            active=[j for j in range(n) if (e.head^k)>>j & 1]
            other=[j for j in range(n) if j not in active]
            perm=[0]+[j+1 for j in active+other]+[n+1]
            sector=b[start:start+e.p].transpose(perm)
            start+=e.p
            assert unitary(e.op)<1e-10
            moved=e.p*prod(legs[j] for j in active)
            assert moved==e.op.shape[1]==e.q*prod(ports[j][1] for j in active)
            result=e.op@sector.reshape(moved,-1)
            out_shape=(e.q,*(dims(e.head)[j] for j in active+other),size)
            blocks[i]=result.reshape(out_shape).transpose(np.argsort(perm))
        assert start==len(v)
    raise ValueError('no terminal coin')
