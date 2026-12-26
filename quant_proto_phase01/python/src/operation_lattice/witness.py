"""Construct local coins from a supplied unitary QC-QC witness.

This layer works with ordinary QC-QC lab ports only. It gives the same
subset graph as the staged bank. Higher-order consumers enter separately
in operation_lattice.walk and never pass through this calculation.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import prod, lcm, ceil
import numpy as np
from ._flow import minimum
from .matrix import Edge, synth

TOL = 1e-9


def require(test, why):
    if not test:
        raise ValueError(why)


def equal(a, b):
    return a.shape == b.shape and np.max(abs(a-b)) < TOL


def bits(k, n):
    return [j for j in range(n) if k & (1<<j)]


def labels(k, n):
    return [0]+[a for j in bits(k,n) for a in [1+2*j,2+2*j]]


def purify(w):
    require(equal(w,w.conj().T), "non-Hermitian edge")
    v,r = np.linalg.eigh(w)
    require(min(v)>-TOL, "nonpositive edge")
    return r[:,v>TOL]*np.sqrt(v[v>TOL])


def square(n, ports, past, keys, ranks):
    # Rescale flows by the interface ratio already determined at each vertex.
    # An integer amount of flow on an edge represents rate[e] memory words.
    # A common multiple suffices. The old exact uniform sizing is the case
    # of a common register dimension.
    ratios = [Fraction(prod(ports[i][1] for i in bits(k,n)),
                       ports[j][0]*prod(ports[i][0] for i in bits(k,n)))
              for k,j in keys]
    step = lcm(*(r.denominator for r in ratios))
    weights = [int(r*step) for r in ratios]
    pairs = [(k,k|(1<<j)) for k,j in keys]
    vertices = sorted({v for e in pairs for v in e})
    require(vertices and vertices[0]==0 and vertices[-1]==2**n-1 and
            {a for a,b in pairs} == set(vertices[:-1]) and
            {b for a,b in pairs} == set(vertices[1:]), "incomplete support")
    index = {v:i for i,v in enumerate(vertices)}
    total, flow, _ = minimum(len(index),[(index[a],index[b]) for a,b in pairs],
                             [ceil(Fraction(r,w)) for r,w in zip(ranks,weights)])
    # Pad along a single complete path to meet the external divisibility.
    block = lcm(step,past)//step
    pad = (-total)%block
    v = 0
    while v!=vertices[-1]:
        i = next(i for i,(a,b) in enumerate(pairs) if a==v)
        flow[i] += pad
        v = pairs[i][1]
    return [(w*f) for w,f in zip(weights,flow)],(total+pad)*step//past


@dataclass
class Presentation:
    ports: tuple
    ranks: dict
    memory: dict
    aux: int
    coins: dict
    target: np.ndarray

    def matrix(self):
        edges = []
        for (k,j),m in self.memory.items():
            i,o = self.ports[j]
            op = np.eye(m*i*o).reshape(m,i,o,-1).transpose(0,2,1,3).reshape(m*i*o,-1)
            edges.append(Edge(k,k|(1<<j),m*i,m*o,op))
        return synth([(o,i) for i,o in self.ports],edges,self.coins)


def present(ports, past, future, matrices, pure):
    """ports[j]=(input,output). Choi axes P,I0,O0,...,F in slot order.
    matrices[(mask,j)] has axes P,(Ii,Oi for consumed i),Ij on each side.
    Zero-weight edges can be omitted. Use unnormalised entangled pairs.
    """
    ports = tuple(ports)
    n = len(ports)
    sink = (1<<n)-1
    dims = [past]+[d for io in ports for d in io]+[future]
    require(n>0 and min(dims)>0 and tuple(pure.shape)==tuple(dims), "wrong dimensions")
    size = past*prod(o for i,o in ports)
    require(size==future*prod(i for i,o in ports), "unequal signed boundary")
    order = [2*n+1,*range(1,2*n,2),0,*range(2,2*n+1,2)]
    goal = pure.transpose(order).reshape(size,size)
    require(equal(goal.conj().T@goal,np.eye(size)), "signed boundary is not unitary")
    factors = {}
    for k,j in sorted(matrices):
        require(0<=k<sink and 0<=j<n and not k&(1<<j), "invalid position")
        dim = prod(dims[a] for a in labels(k,n))*ports[j][0]
        w = matrices[k,j]
        require(w.shape==(dim,dim), "wrong edge shape")
        f = purify(w)
        if f.shape[1]:
            factors[k,j] = f
    ranks = {key:f.shape[1] for key,f in factors.items()}
    keys = list(factors)
    memory,aux = square(n,ports,past,keys,list(ranks.values()))
    mem = dict(zip(keys,memory))
    inc, out = {}, {}
    for (k,j),m in mem.items():
        i,o = ports[j]
        f = factors[k,j]
        names = labels(k,n)
        z = [dims[a] for a in names]
        f = np.pad(f,((0,0),(0,m-f.shape[1])))
        out.setdefault(k,[]).append(f.reshape(-1,i,m).transpose(0,2,1).reshape(-1,m*i))
        h = k|(1<<j)
        physical = names+[1+2*j,2+2*j]
        axes = [physical.index(a) for a in labels(h,n)]+[len(physical),len(physical)+1]
        incoming = np.kron(f,np.eye(o)).reshape(*z,i,o,m,o).transpose(axes)
        inc.setdefault(h,[]).append(incoming.reshape(-1,m*o))
    inc[0] = [np.eye(past,aux*past)]
    out[sink] = [np.pad(pure.reshape(-1,future),((0,0),(0,(aux-1)*future)))]
    coins = {}
    for k in sorted(inc):
        a,b = (np.concatenate(side[k],axis=1) for side in [inc,out])
        require(a.shape==b.shape, "unbalanced ports")
        # The row vectors of a and b have equal Gram matrices precisely
        # when an extension exists. Compute it without a huge Gram matrix.
        u,_,vh = np.linalg.svd(a.conj().T@b)
        coin = (u@vh).T
        require(equal(a@coin.T,b) and equal(coin.conj().T@coin,np.eye(len(coin))),
                "witness balance fails at subset "+str(k))
        coins[k]=coin
    return Presentation(ports,ranks,mem,aux,coins,goal)


def final_order(edges):
    def mask(s):
        return sum(1 << i for i in s)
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


def as_program(w):
    '''Specialize the typed lattice to one common lab word.
    Supply each actual function on its own edge, once per alternative.'''
    from .bank import walk, Slot, Edge, client, q
    from lang.types import Arrow
    from typing_.contexts import product
    from ._coins import word_term
    size=w.ports[0][0]
    if size<2 or size&(size-1) or any(pair!=(size,size) for pair in w.ports):
        raise ValueError("this bridge takes uniform nonempty qubit word labs")
    data=product((q,)*(size.bit_length()-1))
    op=Arrow(data,data)
    slots=tuple(Slot(i,op) for i in range(len(w.ports)))
    edges=tuple(Edge(frozenset(i for i in range(len(slots)) if k&(1<<i)),
                     (j,),client(slots,(j,),payload=data),m) for (k,j),m in w.memory.items())
    def edit(s,ids,reg):
        u=w.coins[sum(1<<i for i in s)]
        if len(s)==len(slots):
            u=u@np.kron(np.eye(len(ids))[final_order(edges)],np.eye(size))
        return word_term(u,data)
    return walk(slots,edges,edit,payload=data)
