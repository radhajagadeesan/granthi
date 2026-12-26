"""Input witnesses are constructed without the subset fold or its circuit."""
from itertools import permutations, product

import numpy as np
import pytest
from pytket import Circuit

from compile.sum_regions import _ground_block
from lang.types import Q, Ten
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
        if build == unequal:
            with pytest.raises(ValueError, match="uniform nonempty qubit word"):
                as_program(w)
        else:
            t=as_program(w)
            for rw in (False,True):
                a=read(t,len(u),rewrite=rw,materialize=rw)
                err=np.max(abs(a-u))
                print("compiled",build.__name__,rw,"all columns",len(a),err,flush=True)
                assert err<1e-10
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
