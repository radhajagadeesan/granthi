"""Regression for paths of unequal length and non-nested local joins."""
from functools import reduce
from math import pi
import itertools

import numpy as np
import pytest

from compile.to_pytket import compile as lower
from lang.terms import Apply, H, Id, Lam, S, Seq, T, Var, X, Y, Z
from lang.types import Arrow, Q
from operation_lattice import Slot, client, seal
from typing_.contexts import producer
from ._lattice import compute, polarity, read

q=Q()
L=Arrow(q,q)
K=Arrow(L,L)


def paths(slots, orders, moves):
    """Port-local applications. A tuple of indices is a joint call."""
    def step(args):
        if len(args)==1:
            return client(slots,args)
        if len(args)==2:
            return client(slots,args,lambda x,k,a: Apply(Apply(k,a),x))
        return client(slots,args,lambda x,k,a,d: Apply(Apply(k,d),Apply(a,x)))
    done = [0]*len(orders)
    used = [0]*len(orders)
    rows = []
    from lang.terms import TwistPlus, ExpInvolution
    from lang.types import Plus
    for meeting in (*moves, None):
        rank = meeting[0] if meeting else len(slots)
        while True:
            steps = []
            for i, path in enumerate(orders):
                j = done[i]
                if j == len(path) or used[i]+len(path[j])>rank:
                    steps.append(((i,), (), Id(q)))
                    continue
                args = path[j]
                steps.append(((i,), args, step(args)))
                used[i] += len(args)
                done[i] += 1
            if not any(take for _,take,_ in steps):
                break
            rows.append(steps)
        if meeting:
            _, a, b, theta = meeting
            if used[a]!=rank or used[b]!=rank:
                raise ValueError("join inside an atomic call")
            m = ExpInvolution(theta, TwistPlus(q,q), Plus(q,q))
            rows.append([((a,b),(),m)]+[((i,),(),Id(q)) for i in range(len(done))
                                        if i not in (a,b)])
    if any(k!=len(p) for k,p in zip(done,orders)) or any(k!=len(slots) for k in used):
        raise ValueError("incomplete traversal")
    return producer((q,)*len(orders), tuple(s.ty for s in slots), rows)


WORDS=[(0,1,2,3,4,5),(1,0,3,4,5,2),(3,0,1,2,4,5),(1,2,0,3,5,4)]
COINS=[(2,0,1,.31),(3,1,2,-.47),(4,2,3,.27)]


def test_incomparable():
    slots=(Slot("u"),Slot("v"))
    words=((0,1),(0,1),(1,0),(1,0))
    moves=((1,0,1,.41),(1,2,3,-.27))
    orders=[[(j,) for j in word] for word in words]
    p=paths(slots,orders,moves)
    expected=oracle(words,moves,False)
    for rw in (False,True):
        a=read(p,len(expected),rewrite=rw)
        np.testing.assert_allclose(a,expected,atol=1e-10)


def signed_third(skip=-1):
    """Independent extension of check_lattices.symbolic to the third table.
    U,V,B,D just exchange the target with their answer. A call of K on
    A plugs K's question into A and returns A's answer to K. The joint
    call applies A to the target first, then supplies D to K.
    """
    a=np.eye(1024,dtype=complex).reshape(4,256,1024)
    def route(p,indices):
        a[p]=a[p].reshape((2,)*8+(1024,)).transpose((*indices,8)).reshape(256,1024)
    def call(p,j):
        idx=list(range(8))
        idx[0],idx[j]=j,0
        route(p,idx)
    ka=[4,1,2,5,0,3,6,7]
    kad=[4,1,2,7,5,0,6,3]
    call(0,1); call(1,2); call(2,6); call(3,1)
    if skip!=0: mix(a,0,3,.31)
    call(0,2); call(1,1); call(2,1); call(3,6)
    if skip!=1: mix(a,0,1,pi/7)
    route(0,ka); call(1,6); call(2,2); call(3,2)
    if skip!=2: mix(a,1,2,-pi/5)
    call(1,7); route(2,kad); route(3,ka)
    call(0,6); route(1,ka)
    call(0,7); call(3,7)
    return a.reshape(1024,1024)


def supplied(slots,late=False):
    def gate(g):
        return Lam('t',q,q,Seq(Var('t',q),g(0,q)))
    if slots[2].ty==L:
        return [gate(g) for g in (X,H,Z,S,T,Y)]
    f=Var('f',L)
    x=Var('x',q)
    term=Seq(Apply(f,x),Z(0,q)) if late else Apply(f,Seq(x,Z(0,q)))
    k=Lam('f',L,L,Lam('x',q,q,term))
    return [gate(X),gate(Z),k,gate(H),gate(S),gate(T)]


def plug(slots,operator,opts,late=False):
    # Contract the open circuit with the actual compiled cells via their
    # signed ports. No permutation or conjugation of the answer is allowed.
    values=[]
    for cell,term in zip(slots,supplied(slots,late),strict=True):
        c=lower(term,**opts)
        assert c.circuit.n_qubits == len(polarity(cell.ty))
        pos=[j for j,s in enumerate(polarity(cell.ty)) if s>0]
        neg=[j for j,s in enumerate(polarity(cell.ty)) if s<0]
        def indices(loc):
            return [sum(b << (c.circuit.n_qubits-1-i) for b,i in zip(bits,loc))
                    for bits in itertools.product((0,1),repeat=len(loc))]
        m=c.logical_unitary()[np.ix_(indices(pos),indices(neg))]
        np.testing.assert_allclose(m.conj().T@m,np.eye(len(m)),atol=1e-10,rtol=0)
        values.append(m)
    bank=reduce(np.kron,values)
    return np.einsum('ojia,aj->oi',operator.reshape(8,len(bank),8,len(bank)),bank)


def mix(a, i, j, t):
    c, s = np.cos(t), 1j*np.sin(t)
    a[i], a[j] = c*a[i] + s*a[j], s*a[i] + c*a[j]


_x = np.eye(2)[::-1]
_z = np.diag([1,-1])
_h = (_x + _z)/np.sqrt(2)
_s = np.diag([1,1j])
OPS = [_x,_h,_z,_s,np.diag([1,np.exp(1j*np.pi/4)]),1j*_x@_z]


def oracle(words, moves, closed):
    n = len(words[0])
    d = 2 if closed else 2**(1+n)
    dim = d*len(words)
    a = np.eye(dim,dtype=complex).reshape(len(words),d,dim)
    for k in range(n+1):
        for depth,i,j,t in moves:
            if depth != k:
                continue
            assert sorted(words[i][:k]) == sorted(words[j][:k])
            c,s = np.cos(t),1j*np.sin(t)
            a[i],a[j] = c*a[i]+s*a[j],s*a[i]+c*a[j]
        if k == n:
            break
        for i,w in enumerate(words):
            if closed:
                a[i] = OPS[w[k] % len(OPS)] @ a[i]
            else:
                a[i] = a[i].reshape((2,)*(n+1)+(dim,)).swapaxes(0,w[k]+1).reshape(d,dim).copy()
    return a.reshape(dim,dim)


def third():
    X,Z,H,S=_x,_z,_h,_s
    a=np.eye(8,dtype=complex).reshape(4,2,8)
    d=np.diag([1,np.exp(1j*np.pi/4)])
    # Per-edge propagation at each rank. A long edge waits while
    # other paths make the calls that it bundled together.
    groups=[(X,Z,S,X),(Z,X,X,S),(H@Z,S,Z,Z),
            (None,d,d@Z@H,H@Z),(S,H@Z,None,None),(d,None,None,d)]
    for k,ops in enumerate(groups):
        if k==1: mix(a,0,3,.31)
        if k==2: mix(a,0,1,np.pi/7)
        if k==3: mix(a,1,2,-np.pi/5)
        for i,op in enumerate(ops):
            if op is not None: a[i]=op@a[i]
    return a.reshape(8,8)


@pytest.mark.parametrize("name",["six","third"])
def test_overlapping(name):
    if name=="six":
        slots=tuple(Slot(i) for i in range(6))
        orders=[[(j,) for j in word] for word in WORDS]
        p=paths(slots,orders,COINS)
    else:
        names="uvkabd"
        slots=tuple(Slot(s,K if s=="k" else L) for s in names)
        words=("u v ka b d","v u b d ka","b u v kad","u b v ka d")
        orders=[[tuple(names.index(s) for s in op) for op in word.split()] for word in words]
        p=paths(slots,orders,((1,0,3,.31),(2,0,1,pi/7),(3,1,2,-pi/5)))
    expected=signed_third() if name=='third' else oracle(WORDS,COINS,False)
    known=third() if name=='third' else oracle(WORDS,COINS,True)
    signs=sum([polarity(x.ty) for x in slots],[])
    l=len(signs)
    src=list(range(l,l+3))+[i for i,x in enumerate(signs) if x>0]
    dst=list(range(l+3,l+6))+[i for i,x in enumerate(signs) if x<0]
    for rw,mat in itertools.product([False,True],repeat=2):
        opts=dict(rewrite=rw,materialize=mat)
        b=lower(seal(p),**opts)
        a=compute(b,src,dst)
        err=np.max(abs(a-expected))
        assert err<1e-10, (name,opts,err)
        for late in ([False,True] if name=='third' else [False]):
            direct=lower(seal(p,supplied(slots,late)),**opts)
            d=compute(direct,[0,1,2],[3,4,5])
            e=np.max(abs(d-plug(slots,a,opts,late)))
            f=np.max(abs(d-known))
            print(name,opts,'open',len(a),err,'late',late,'supplied vs plug',e,'vs original',f,flush=True)
            assert e<1e-10 and (f>.1 if late else f<1e-10)
