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


def _units(n, ports, keys):
    """Split memory into a count of lanes and a typed factor on each lane.

    A lane at K carries step * prod(o/i for positions in K) dimensions.
    Dividing by the next input dimension yields the bypass memory. After
    application that same memory times the output dimension gives exactly
    the lane size at the next vertex, independent of predecessor.
    """
    ratios = [Fraction(prod(ports[i][1] for i in bits(k,n)),
                       ports[j][0]*prod(ports[i][0] for i in bits(k,n)))
              for k,j in keys]
    step = lcm(*(r.denominator for r in ratios))
    weights = [int(r*step) for r in ratios]
    return step, weights


def square(n, ports, past, keys, ranks):
    step, weights = _units(n, ports, keys)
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


def as_program(w):
    """Translate a supplied presentation to one typed open walk.

    Each edge consumes its own lab type. A vertex has a common register
    determined by its consumed positions, even if its incident lab types
    and memory dimensions differ.
    """
    from lang.types import flatten_plus
    from .bank import walk, Edge
    from ._coins import word_term
    from ._ports import atoms, crossing, slot, word, coordinates

    n = len(w.ports)
    slots = tuple(slot(j, dims) for j, dims in enumerate(w.ports))
    initial, units = _units(n, w.ports, w.memory)
    edges = []
    incoming, outgoing = {}, {}
    for ((k, j), m), unit in zip(w.memory.items(), units, strict=True):
        count, remainder = divmod(m, unit)
        require(count > 0 and not remainder, "inconsistent memory flow")
        h = k | (1 << j)
        i, o = w.ports[j]
        for v, d, side in ((k, i, outgoing), (h, o, incoming)):
            side.setdefault(v, []).extend([coordinates(unit, d)] * count)
        action = crossing(slots, j, atoms(word(unit)))
        edges.append(Edge(frozenset(bits(k, n)), (j,), action, count))

    def indices(blocks, arrivals=None):
        # Give each lane its original offset *before* undoing the final
        # lane permutation. Moving unnumbered blocks loses their identity.
        offsets = np.arange(len(blocks))[:, None] * len(blocks[0])
        indices = np.stack(blocks) + offsets
        if arrivals is not None:
            indices = indices[np.argsort(arrivals)]
        return indices.ravel()

    def local(u, reg):
        ports = flatten_plus(reg)
        require(all(t == ports[0] for t in ports), "inconsistent local port types")
        return word_term(u, ports[0])

    def edit(used, ids, reg):
        k = sum(1 << j for j in used)
        u = w.coins[k]
        if k:
            u = u[:, indices(incoming[k])]
        return local(u[indices(outgoing[k]), :], reg)

    def finish(arrivals, reg):
        sink = (1 << n) - 1
        return local(w.coins[sink][:, indices(incoming[sink], arrivals)], reg)

    return walk(slots, edges, edit, payload=word(initial), finish=finish)
