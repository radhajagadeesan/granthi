"""Synthesize arbitrary *ground* local unitaries in the existing term IR.
No op in the bank is inspected or given as a matrix here."""
import numpy as np
from lang.terms import balanced_seq as chain, Id, Rz, Ry, GlobalPhase, TagPerm, NPlusMap, ExpInvolution
from typing_.contexts import register
from lang.types import Q, semantic_dim, width

q = Q()


def qubit(g):
    phase = np.angle(np.linalg.det(g))/2
    a,b = np.exp(-1j*phase)*g[:,0]
    u,v = np.angle([a,b])
    theta = 2*np.arctan2(abs(b),abs(a))
    # Granthi emits Rz and Ry in half-turns, GlobalPhase in radians.
    return chain([Rz(float((-u-v)/np.pi),0,q),Ry(float(theta/np.pi),0,q),
                  Rz(float((v-u)/np.pi),0,q),GlobalPhase(float(phase),q)])


def givens(u):
    size = len(u)
    a = np.array(u,complex,copy=True)
    rotations = []
    for i in range(size-1):
        for j in range(size-1,i,-1):
            x,y = a[[i,j],i]
            if abs(y)<1e-13:
                continue
            r = np.array([[x.conjugate(),y.conjugate()],[-y,x]]) / np.hypot(abs(x),abs(y))
            a[[i,j]] = r @ a[[i,j]]
            rotations.append((i,j,r.conj().T))
    return a, rotations


def as_term(u):
    size = len(u)
    if size==0 or size%2 or u.shape!=(size,size) or np.linalg.norm(
            u.conj().T@u-np.eye(size))>1e-9:
        raise ValueError("need a unitary on a sum of qubit ports")
    if size==2:
        return qubit(u)
    ports = (q,)*(size//2)
    reg = register(ports)
    a, rotations = givens(u)
    stages = [NPlusMap(ports,tuple(qubit(np.diag(np.diag(a)[k:k+2]))
                                   for k in range(0,size,2)))]
    for i,j,g in reversed(rotations):
        order = [i,j]+[k for k in range(size) if k!=i and k!=j]
        if (i,j)!=(0,1):
            stages.append(TagPerm(tuple(map(int,np.argsort(order))),reg))
        stages.append(NPlusMap(ports,(qubit(g),)+(Id(q),)*(len(ports)-1)))
        if (i,j)!=(0,1):
            stages.append(TagPerm(tuple(order),reg))
    return chain(stages)


def word_term(u, payload):
    """Synthesize on the legal coordinates of a sum of equal local payloads.

    On basis 0,1 a transposition reverses Y and Z rotations. Two opposite
    half rotations with this swap between and after them give the desired
    rotation on that pair and identity on every other pair.
    """
    from compile.frames import canonical_frame

    bits = width(payload)
    size = len(u)
    dim = semantic_dim(payload)
    if payload == q:
        return as_term(u)
    if (not size or size % dim or u.shape != (size, size)
            or np.linalg.norm(u.conj().T @ u - np.eye(size)) > 1e-9):
        raise ValueError("need a unitary on complete local ports")
    ports = (payload,) * (size // dim)
    reg = register(ports)
    if size == 1:
        return GlobalPhase(float(np.angle(u[0, 0])), reg)
    if dim != 1 << bits:
        # Restore every inactive payload word by identity. Idle *labels*
        # are separately protected when this coin is embedded in its sum.
        codes = list(canonical_frame(reg).codes)
        size = len(ports) << bits
        padded = np.eye(size, dtype=complex)
        padded[np.ix_(codes, codes)] = u
        u = padded
    swap = TagPerm((1,0),reg)
    def on_first(f):
        return f if len(ports)==1 else NPlusMap(ports,(f,)+(Id(payload),)*(len(ports)-1))
    def rotate(gate, angle):
        a = float(angle/(2*np.pi))
        if abs(a)<1e-15:
            return []
        if not bits:
            # A pure label register has no payload bit. Phase its two
            # alternatives directly. Conjugating Rx by Rz gives Ry.
            def phases(x, y, rest=0.):
                return NPlusMap(ports, tuple(GlobalPhase(z, payload)
                                for z in (x, y) + (rest,) * (size - 2)))
            if gate is Rz:
                return [phases(-angle/2, angle/2)]
            quarter = np.pi / 4
            return [phases(quarter, -quarter), ExpInvolution(-angle/2, swap, reg),
                    phases(-quarter, quarter, angle/2)]
        return [on_first(gate(a,bits-1,payload)),swap,
                on_first(gate(-a,bits-1,payload)),swap]
    def pair(i,j,steps):
        if not steps:
            return []
        if (i,j)==(0,1):
            return steps
        order = [i,j]+[k for k in range(size) if k!=i and k!=j]
        return [TagPerm(tuple(map(int,np.argsort(order))),reg),*steps,TagPerm(tuple(order),reg)]
    a,rotations = givens(u)
    phases = np.angle(np.diag(a))
    avg = np.mean(phases)
    stages = [GlobalPhase(float(avg),payload) if len(ports)==1 else
              NPlusMap(ports,(GlobalPhase(float(avg),payload),)*len(ports))]
    for j in range(1,size):
        stages.extend(pair(0,j,rotate(Rz,2*(phases[j]-avg))))
    for i,j,g in reversed(rotations):
        x,y = g[:,0]
        u,v = np.angle([x,y])
        stages.extend(pair(i,j,rotate(Rz,-u-v)+
                           rotate(Ry,2*np.arctan2(abs(y),abs(x)))+
                           rotate(Rz,v-u)))
    return chain(stages)
