"""After a coherent join, supply a callback that uses another bank member.
The callback receives an operation. Its placement changes interference."""
import numpy as np
from lang.terms import ExpInvolution, TwistPlus, Z, H, X, S, Apply, Id, Lam, Var, Seq
from lang.types import Arrow
from compile.to_pytket import compile as lower
from operation_lattice import Slot, Edge, walk, client, seal
from ._lattice import read, compute, explicit_permutation
from lang.types import Q
import pytest

q = Q()
L = Arrow(q,q)


def typ(r):
    return L if not r else Arrow(Arrow(typ(r-1),q),q)


def use(slots,r,before):
    def body(x,k,g):
        def visit(d,h):
            if d==0:
                return Apply(h,Apply(g,x)) if before else Apply(g,Apply(h,x))
            inner=Var("h"+str(d),typ(d-1))
            return Apply(h,Lam(inner.name,inner.ty,q,visit(d-1,inner)))
        return visit(r,k)
    return client(slots,(2,3),body)


def family(r):
    slots=(Slot("u"),Slot("v"),Slot("k",typ(r)),Slot("g"))
    def edge(s,i):
        return Edge(frozenset(s),(i,),client(slots,(i,)))
    edges=[edge([],0),edge([],1),edge([0],1),edge([1],0)]
    edges.extend(Edge(frozenset((0,1)),(2,3),use(slots,r,flag)) for flag in [True,False])
    def edit(s,ids,reg):
        if len(ids)==1:
            return Id(reg)
        return ExpInvolution(ANGLES[len(s)],TwistPlus(q,q),reg)
    return walk(slots,edges,edit)


ANGLES={0:.25,2:-.52,4:.38}


def mix(k):
    return np.eye(2)*np.cos(ANGLES[k])+1j*np.eye(2)[::-1]*np.sin(ANGLES[k])


def signed(r):
    # Basis order on entry: x, u!, v!, H!, K1!, ..., Kr!, g!
    # On exit: result, u?, v?, H?, callback1!, ..., callbackr!, g?
    n=r+5
    dim=1<<n
    c=lambda k:np.kron(mix(k),np.eye(dim))
    def block(a,b):
        y,z=explicit_permutation(a),explicit_permutation(b)
        o=np.zeros_like(y)
        return np.block([[y,o],[o,z]])
    uv=block([2,0,1,*range(3,n)],[1,2,0,*range(3,n)])
    gs=block([n-2,1,2,n-1,*range(3,n-2),0],
             [n-2,1,2,0,n-1,*range(4,n-2),3])
    return c(4)@gs@c(2)@uv@c(0)


def supply(r,inner_z):
    def gate(g):
        return Lam("x",q,q,Seq(Var("x",q),g))
    k=gate(Seq(H(0,q),Z(0,q)) if inner_z else H(0,q))
    for i in range(r):
        v=Var("arg"+str(i),Arrow(typ(i),q))
        res=Apply(v,k)
        if not i and not inner_z:
            res=Seq(res,Z(0,q))
        k=Lam(v.name,v.ty,q,res)
    return [gate(H(0,q)),gate(S(0,q)),k,gate(X(0,q))]


def reference(inner_z):
    x=np.eye(2)[::-1]
    z=np.diag([1,-1])
    h=np.array([[1,1],[1,-1]])/np.sqrt(2)
    s=np.diag([1,1j])
    c=lambda k:np.kron(mix(k),np.eye(2))
    def block(a,b):
        o=np.zeros_like(a)
        return np.block([[a,o],[o,b]])
    op=block(z@h@x,x@z@h if inner_z else z@x@h)
    return c(4)@op@c(2)@block(s@h,h@s)@c(0)


@pytest.mark.parametrize("r",(1,2,3))
def test_callbacks(r):
    t=family(r)
    ref=signed(r)
    for rw in [False,True]:
        a=read(t,len(ref),rewrite=rw,materialize=rw)
        err=np.max(abs(a-ref))
        assert err<1e-10,err
        closed=[]
        for inner_z in (False,True):
            b=lower(seal(t,supply(r,inner_z)),rewrite=rw,materialize=rw)
            m=compute(b,[0,1],[2,3])
            err=max(err,np.max(abs(m-reference(inner_z))))
            assert err<1e-10,err
            closed.append(m)
        gap=np.max(abs(closed[0]-closed[1]))
        assert gap>.2
        print("callback",r,"rewrite",rw,"open",len(a),"error",err,"move Z",gap,flush=True)
