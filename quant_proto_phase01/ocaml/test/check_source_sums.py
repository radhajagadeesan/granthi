"""All legal input columns of the PPX examples, including returning questions."""
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np

root = next(p for p in Path.cwd().resolve().parents
            if (p / "ocaml/bridge.py").is_file() and (p / "python/src").is_dir())
sys.path.insert(0, str(root / "ocaml"))
from bridge import parse_term
from compile.to_pytket import compile as lower


def word(*bits):
    return sum(bit << i for i, bit in enumerate(reversed(bits)))


def permutation(name):
    # Source questions travel back out, result questions travel in.
    if name == "offer":
        for x, a in product(range(2), repeat=2):
            yield word(0,x,0,a, 0,0,0,0), word(0,0,x,0, 0,a,0,0)
            for b in range(2):
                yield word(1,x,0,a, 0,0,b,0), word(0,0,b,0, 1,x,0,a)
    elif name == "finish":
        for x in range(2):
            yield word(0,x,0,0, 0,0), word(0,0,0,0, 0,x)
            for a in range(2):
                yield word(1,x,0,a, 0,0), word(0,0,x,0, 1,a)
    elif name in ("together", "direct", "composed"):
        for t,x,a in product(range(2), repeat=3):
            yield word(t,x,0,a, 0,0), word(0,0,x,0, t,a)
    elif name == "order":
        for t,x,a,b in product(range(2), repeat=4):
            result = (b,0,x,0,0,0,t,a) if t else (x,0,a,0,0,0,t,b)
            yield word(0,a,0,b,t,x,0,0), word(*result)
    elif name == "distribute":
        for t,x,a,b in product(range(2), repeat=4):
            yield word(t,x,0,a,0,0,b,0), word(0,0,b,0,t,x,0,a)
    elif name == "identity":
        for t,a,b in product(range(2), repeat=3):
            yield word(t,0,a,0,b,0), word(0,b,0,t,0,a)
    else:
        raise ValueError(name)


def reference(name, n):
    if name in ("first", "closed", "nested"):
        gates = [np.array([[1,1],[1,-1]]) / np.sqrt(2), np.diag([1,-1])]
        if name == "nested":
            gates.append(np.eye(2)[::-1])
        inputs = [i << (n//2) for i in range(2*len(gates))]
        columns = np.zeros((1<<n, len(inputs)), complex)
        for i,g in enumerate(gates):
            columns[2*i:2*i+2,2*i:2*i+2] = g
        return inputs, columns
    inputs, outputs = zip(*permutation(name))
    return list(inputs), np.eye(1<<n)[:,outputs]


def check_lattice(terms):
    """Use the exact PPX match as the initial local edit. Compare with
    independently typed Source composition for all 16 open columns."""
    from lang.terms import Apply, Id
    from typing_.check import type_of
    from operation_lattice import Slot, seal, subsets, walk

    slots = (Slot("f"), Slot("g"))
    def coin(s, ids, reg):
        return Id(reg) if s else Apply(terms["first"], Id(reg))
    program = seal(walk(slots, subsets(slots), coin))
    assert type_of(program)[1].dom.left == type_of(terms["order"])[1].dom
    for rw, mat in product((False,True), repeat=2):
        opts = dict(rewrite=rw, materialize=mat)
        graph = lower(program, **opts)
        order = lower(terms["order"], **opts)
        cols = [word(0,a,0,b,t,x,0,0)
                for a,b,t,x in product(range(2), repeat=4)]
        _, edit = reference("first", 4)
        want = order.logical_unitary()[:,cols] @ np.kron(np.eye(4), edit[:4,:])
        np.testing.assert_allclose(graph.logical_unitary()[:,cols], want, atol=1e-10)
    print("Source match in lattice: 64 signed columns across four configurations")


def check():
    expected = {"offer", "finish", "together", "direct", "composed", "first",
                "closed", "order", "nested", "distribute", "identity"}
    terms = {}
    total = 0
    for line in sys.stdin:
        name, data = line.split("\t")
        expected.remove(name)
        terms[name] = parse_term(json.loads(data))
        for rw,mat in product((False,True), repeat=2):
            c = lower(terms[name], rewrite=rw, materialize=mat)
            inputs, want = reference(name, c.circuit.n_qubits)
            np.testing.assert_allclose(c.logical_unitary()[:,inputs], want, atol=1e-10,
                err_msg=f"{name}, rewrite={rw}, materialize={mat}")
            total += len(inputs)
    assert not expected, expected
    check_lattice(terms)
    print(f"Source sum matches: {total} signed columns across four configurations")


if __name__ == "__main__":
    check()
