"""Input witnesses are constructed without the subset fold or its circuit."""
from itertools import permutations, product
from math import prod

import numpy as np
import pytest
from pytket import Circuit

from compile.sum_regions import _ground_block
from lang.types import Q, Ten, semantic_dim, width
from typing_.check import type_of
from operation_lattice._ports import word as local_word
from operation_lattice._coins import as_term, word_term
from operation_lattice.witness import as_program, present
from ._lattice import haar, read


def square(x):
    return x@x.conj().T


def switch(d=2):
    # P=(order, target). First lab gets target, second gets previous reply.
    w={}
    vec=np.zeros((2*d,d,d,d,d,2*d),complex)
    for i in (0,1):
        a = np.eye(2*d)[:,d*i:d*i+d]
        w[0,i] = square(a.reshape(-1,1))
        w[1<<i,1-i] = square(np.outer(a,np.eye(d)).reshape(-1,1))
        for x,y,z in product(range(d),repeat=3):
            v=[x,y,y,z]
            if i:
                v=v[2:]+v[:2]
            vec[d*i+x,*v,d*i+z]=1
    return ((d,d),)*2,2*d,2*d,w,vec


def word_switch():
    return switch(4)


def orders(n):
    """Choi factors directly from the ordered calls, without using fold.
    A complex change of basis on each external end tests transposes."""
    seqs=list(permutations(range(n)))
    dim=2*len(seqs)
    rng=np.random.default_rng(752+n)
    before,after=haar(rng,dim),haar(rng,dim)
    factors={}
    pure=np.zeros((dim,)+(2,)*(2*n)+(dim,),complex)
    for label,seq in enumerate(seqs):
        for t,j in enumerate(seq):
            done=seq[:t]
            v=np.zeros((dim,)+(2,)*(2*t+1),complex)
            for xs in product(range(2),repeat=t+1):
                legs={h:xs[r:r+2] for r,h in enumerate(done)}
                coords=sum((legs[h] for h in sorted(done)),())+(xs[-1],)
                v[(slice(None),)+coords]=before[2*label+xs[0]]
            k=sum(1<<h for h in done)
            factors.setdefault((k,j),[]).append(v.ravel())
        for xs in product(range(2),repeat=n+1):
            legs={h:xs[r:r+2] for r,h in enumerate(seq)}
            coords=sum((legs[h] for h in range(n)),())
            pure[(slice(None),)+coords+(slice(None),)] += np.outer(
                before[2*label+xs[0]],after[:,2*label+xs[-1]])
    w={e:square(np.stack(v,axis=1)) for e,v in factors.items()}
    return ((2,2),)*n,dim,dim,w,pure


def one():
    return orders(1)


def three():
    return orders(3)


def parallel():
    # P=(x0,x1). Same open operation in two orders. Each order alone
    # has weight 1/2. Clean return requires coherent recombination.
    w={}
    vec=np.zeros((4,2,2,2,2,4),complex)
    for i in (0,1):
        a,b=np.zeros((4,2,2)),np.zeros((4,2,2,2,2))
        for x,y in product(range(2),repeat=2):
            l,r=(x,y) if not i else (y,x)
            a[2*x+y,l,r]=1
            for o in (0,1):
                b[2*x+y,l,o,r,o]=1
        w[0,i] = square(a.reshape(-1,2))/2
        w[1<<i,1-i] = square(b.reshape(-1,2))/2
    for x,y,o,p in product(range(2),repeat=4):
        vec[2*x+y,x,o,y,p,2*o+p]=1
    return ((2,2),)*2,4,4,w,vec


def unequal():
    # One lab has no outgoing qubit, the next no incoming qubit.
    pure=np.eye(2).reshape(2,2,1,1,1,1)*np.eye(2).reshape(1,1,1,1,2,2)
    first=square(np.eye(2).reshape(-1,1))
    return ((2,1),(1,2)),2,2,{(0,0):first,(1,1):first},pure


def test_purified_witnesses():
    for build in (one,switch,parallel,unequal,word_switch,three):
        w=present(*build())
        u=w.matrix()
        n=len(w.target)
        err=np.max(abs(u[:,:n]-np.vstack([w.target,np.zeros((len(u)-n,n))])))
        print(build.__name__,"aux",w.aux,"memory",list(w.memory.values()),
              "clean-input columns",n,"err",err,flush=True)
        assert err<1e-10
        if build==parallel:
            assert w.aux==2
        t = as_program(w)
        for rw in (False, True):
            a = read(t, len(u), rewrite=rw, materialize=rw)
            np.testing.assert_allclose(a, u, atol=1e-10, rtol=0)
    args=switch()
    args[3][0,0]*=.5
    try:
        present(*args)
    except ValueError as e:
        assert "balance fails" in str(e)
        print("unbalanced witness rejected")
    else:
        raise AssertionError("invalid witness accepted")


def test_arbitrary_ground_coins():
    for d, word in [(2,False),(4,False),(6,False),(8,False),(8,True)]:
        u=haar(np.random.default_rng(d),d)
        commands,p=_ground_block(word_term(u,Ten(Q(),Q())) if word else as_term(u))
        c=Circuit((d-1).bit_length())
        for cmd in commands:
            c.add_gate(cmd.op,cmd.qubits)
        c.add_phase(p)
        expected=np.eye(1<<c.n_qubits,dtype=complex)
        expected[:d,:d]=u
        err=np.max(abs(c.get_unitary()-expected))
        print("Haar",d,"two-qubit payload",word,"including inactive labels",err,flush=True)
        assert err<1e-10


def variable_ports(dims, size, both):
    """One or both orders on a register. Each call replaces its least
    significant input digit, leaving the higher digits untouched."""
    n = len(dims)
    if both:
        assert n == 2
    orders = list(permutations(range(n))) if both else [tuple(range(n))]
    past = size * len(orders)
    future = past * prod(o for i,o in dims) // prod(i for i,o in dims)
    z = [r for io in dims for r in io]
    pure = np.zeros((past, *z, future), complex)
    partial = {}
    for rank, order in enumerate(orders):
        for initial in range(size):
            for replies in product(*(range(o) for i,o in dims)):
                p = rank*size+initial
                state, dim = initial, size
                asked = {}
                for j in order:
                    i,o = dims[j]
                    memory, x = divmod(state,i)
                    assert dim % i == 0
                    dim //= i
                    prefix = tuple(sorted(asked))
                    key = sum(1 << h for h in prefix), j
                    inputs = [a for h in prefix for a in (asked[h], replies[h])]
                    axes = [r for h in prefix for r in dims[h]]
                    if key not in partial:
                        partial[key] = np.zeros((past,*axes,i,dim), complex)
                    partial[key][(p,*inputs,x,memory)] = 1
                    asked[j] = x
                    state, dim = memory*o + replies[j], dim*o
                main = [a for h in range(n) for a in (asked[h], replies[h])]
                pure[(p,*main,rank*dim+state)] = 1
    # Interference on both external faces distinguishes ordering and phases.
    u = haar(np.random.default_rng(889),past)
    v = haar(np.random.default_rng(232),future)
    pure = np.tensordot(u, pure, axes=1) @ v
    partial = {k:np.tensordot(u,a,axes=1) for k,a in partial.items()}
    return dims,past,future,{k:square(a.reshape(-1,a.shape[-1])) for k,a in partial.items()},pure


@pytest.mark.parametrize("dims,size,both", [
    (((2, 2), (4, 4)), 4, True),  # One of the operations has a bystander.
    (((1, 2), (2, 1)), 2, True),  # The middle state is unit in one order.
    (((2, 4),), 2, False),        # Different external past and future.
    (((2, 4), (4, 1)), 2, False),
    (((2, 1), (2, 4)), 4, True),  # Unequal memory multiplicities at a join.
    (((1, 1),), 1, False),        # No physical wires.
    (((1, 1), (1, 1)), 1, True),  # All information is in the label.
    (((2, 2), (3, 3)), 6, True),  # Both digit order and padding matter.
    (((3, 2), (2, 3)), 3, False),
    (((2, 3), (3, 1)), 2, False),
])
def test_variable_ports(dims, size, both):
    w = present(*variable_ports(dims, size, both))
    check_variable_ports(w)


def test_unequal_join_before_last_call():
    # Both orders reach {0,1} through different memories. The previous
    # external output is now the input of a third, once-only operation.
    dims, past, middle, edges, first_two = variable_ports(((1, 2), (2, 1)), 2, True)
    edges[3, 2] = square(first_two.reshape(-1, 1))
    future = 2
    pure = first_two[..., None, None] * np.eye(future)
    w = present(dims + ((middle, future),), past, future, edges, pure)
    assert w.memory[1, 1] != w.memory[2, 0]
    check_variable_ports(w)


def check_variable_ports(w):
    p = as_program(w)
    assert [(semantic_dim(t.dom), semantic_dim(t.cod)) for t in p.slots] == list(w.ports)
    expected = w.matrix()
    n = len(w.target)
    np.testing.assert_allclose(expected[:n, :n], w.target, atol=1e-10, rtol=0)
    np.testing.assert_allclose(expected[n:, :n], 0, atol=1e-10, rtol=0)
    for rw, mat in ((False, False), (True, True)):
        got = read(p, len(expected), rewrite=rw, materialize=mat)
        np.testing.assert_allclose(got, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("d", [1, 3])
def test_uneven_register_padding(d):
    # Three labels with a scalar or a three-level payload. The fourth
    # label may be another live branch and must keep even its phase.
    u = haar(np.random.default_rng(82), 3*d)
    coin = word_term(u, local_word(d))
    cmds, phase = _ground_block(coin)
    circuit = Circuit(width(type_of(coin)[0]))
    for cmd in cmds:
        circuit.add_gate(cmd.op, cmd.qubits)
    circuit.add_phase(phase)
    codes = [i * (1 << (d-1).bit_length()) + j for i in range(3) for j in range(d)]
    expected = np.eye(1 << circuit.n_qubits, dtype=complex)
    expected[np.ix_(codes, codes)] = u
    np.testing.assert_allclose(circuit.get_unitary(), expected, atol=1e-10, rtol=0)
