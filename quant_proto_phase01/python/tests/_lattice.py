"""Propagate the actual compiled commands on every legal column.
Merge coinciding paths at each gate. Check phases and all idle outputs."""
import numpy as np
from lang.types import Ten, Arrow, Plus, Q, width, flatten_plus, payload_width
from typing_.check import type_of
from operation_lattice import seal
from compile.to_pytket import compile as lower


def compute(b, src, dst, count=None, *, charts=None):
    n = b.circuit.n_qubits
    assert n < 63 and sorted(src+dst) == list(range(n))
    assert all(a == y for a,y in b.circuit.implicit_qubit_permutation().items())
    m = len(src)
    assert len(dst) == m
    count = count or 1 << m
    before, after = charts if charts is not None else (range(count), range(count))
    assert len(before) == len(after) == count

    def words(indices, chart):
        v = np.asarray(chart, dtype=np.int64)
        return sum((((v >> (m-1-i)) & 1) << (n-1-q) for i,q in enumerate(indices)),
                   np.zeros(count, dtype=np.int64))

    states = words(src, before)
    # Leave qubits in the emitted order and use the declared wiring on exit.
    a = np.eye(count,dtype=complex)*np.exp(1j*np.pi*float(b.circuit.phase))
    for cmd in b.circuit:
        loc = [n-1-q.index[0] for q in cmd.qubits]
        code = sum(((states >> q) & 1) << (len(loc)-i-1) for i,q in enumerate(loc))
        u = cmd.op.get_unitary()
        mask = sum(1 << q for q in loc)
        basis = np.arange(len(u))
        bits = sum((basis >> (len(loc)-t-1) & 1) << q for t,q in enumerate(loc))
        if (np.count_nonzero(abs(u)>1e-13,axis=0) == 1).all():
            i = np.argmax(abs(u),axis=0)[code]
            states = (states & ~mask) | bits[i]
            phases = u[i,code]
            if not (phases == 1).all():
                a *= phases[:,None]
            continue
        i,j = np.where(abs(u[:,code])>1e-13)
        states, inv = np.unique((states[j] & ~mask) | bits[i],return_inverse=True)
        out = np.zeros((len(states),count),complex)
        np.add.at(out,inv,u[i,code[j],None]*a[j])
        a = out
    labels = {w:i for i,w in enumerate(words([b.physical_perm.new_to_old[j] for j in dst], after))}
    matrix = np.zeros((count,count),complex)
    for w, row in zip(states,a):
        if w in labels:
            matrix[labels[w]] = row
        else:
            assert np.linalg.norm(row) < 1e-10, ("leakage",w)
    return matrix


def polarity(ty, sign=1):
    if isinstance(ty, Arrow):
        return polarity(ty.dom,-sign)+polarity(ty.cod,sign)
    if isinstance(ty, Ten):
        return polarity(ty.left,sign)+polarity(ty.right,sign)
    return [sign]*width(ty)


def signed_data(t, sign, wanted):
    if isinstance(t, Arrow):
        return signed_data(t.dom, -sign, wanted) + signed_data(t.cod, sign, wanted)
    if isinstance(t, Ten):
        return signed_data(t.left, sign, wanted) + signed_data(t.right, sign, wanted)
    return [t] if sign == wanted else []


def basis(t):
    # Derive legal words independently from the sum and tensor grammar.
    if isinstance(t, Ten):
        return codes([t.left, t.right])
    if isinstance(t, Plus):
        return [(j << payload_width(t)) | x
                for j, leaf in enumerate(flatten_plus(t)) for x in basis(leaf)]
    return [0, 1] if isinstance(t, Q) else [0]


def codes(types):
    acc = [0]
    for t in types:
        acc = [(x << width(t)) | y for x in acc for y in basis(t)]
    return acc


def read(p, count, *, rewrite=True, materialize=False):
    dom, cod = type_of(p)
    signs = sum((polarity(t) for t in p.slots), [])
    start = len(signs)
    end = start + width(dom.left)
    src = list(range(start, end)) + [i for i,x in enumerate(signs) if x > 0]
    dst = list(range(end, end + width(cod))) + [i for i,x in enumerate(signs) if x < 0]
    before = codes([dom.left] + signed_data(dom.right, 1, 1))
    after = codes([cod] + signed_data(dom.right, 1, -1))
    b = lower(seal(p), rewrite=rewrite, materialize=materialize)
    return compute(b, src, dst, count, charts=(before, after))


def explicit_permutation(order):
    """List input axes in the desired output order, all qubits."""
    return np.eye(2**len(order)).reshape((2,)*len(order)+(-1,)).transpose(
        list(order)+[len(order)]).reshape(2**len(order),-1)

def haar(rng,n):
    z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    u,r=np.linalg.qr(z)
    return u*(r.diagonal()/abs(r.diagonal()))
