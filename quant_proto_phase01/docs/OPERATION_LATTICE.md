# Traversing a bank of linear arguments

The Python [staging library](../python/src/operation_lattice/bank.py)
constructs a single open Granthi term. Give it a tensor of arguments,
a graph of allowed calls and a local operation at each vertex. It checks
which arguments remain available before allowing alternatives to mix.

## Two orders

Run this example with `quant_proto_phase01/python/src` on `PYTHONPATH`.

```python
from compile.to_pytket import compile as lower
from lang.terms import Id
from operation_lattice import Slot, seal, subsets, walk

slots = (Slot("f"), Slot("g"))
edges = subsets(slots)
program = walk(slots, edges, lambda used, ports, ty: Id(ty))
term = seal(program)
block = lower(term)
```

Each slot defaults to a linear function `Q ⊸ Q`. The open term takes
the pair of functions and then a target in one of two ports, of type
`Q ⊕ Q`. With identity local operations the left port computes `g(f(x))`
and the right computes `f(g(x))`. Both functions remain arguments to the
term. Use `seal(program, supplied)` to supply actual terms in bank order.

The [bridge test](../ocaml/test/check_source_sums.py) replaces the first
identity with a compiled [Source match](../ocaml/test/source_sum_programs.ml).
It compares the traversal to the two orders written out directly in
`let%source`. The graph generator lives in Python. No graph syntax is
required in the PPX.

## General construction

A vertex is the set of **positions already used**. At the source the set
is empty. Each edge consumes fresh positions. The target of the final
edge on every path is the entire bank. A vertex can have its own local
operation on the sum of incoming ground ports. The callback
`coin(used, ports, ty)` returns an endomorphism of that sum. The order of
the outgoing edges determines how the result is divided among them.

- `subsets(slots)` generates all single-position choices. Its full graph
  has 2ⁿ vertices and n! order ports. At rank k, a vertex has k!(n−k)!
  ports. This default can grow factorially.
- `enabled(used, i)` restricts the choices. For example, to require the
  first operation before the second, pass
  `enabled=lambda used, i: i != 1 or 0 in used`. The default multiplicity
  of each edge is the number of prefixes reaching its source times the
  number of suffixes leaving its target. Explicit multiplicities must
  balance at every internal vertex.
- Supply `Edge(source, use, action, memory)` directly for parallel edges
  or a joint client. `source` is a frozenset of positions, `use` an
  ordered tuple of fresh positions and `memory` the positive number of
  copies of this edge. Each copy can also carry a tensor past the call.
  `client(slots, use, build)` binds the ground input and the indicated
  arguments, in that order. The client returns a ground port.

The [context checker](../python/src/typing_/contexts.py) starts with one
bank outside the sum. Untouched arguments pass through by identity.
Two ports may mix when they still hold the same original positions.
Equal widths or equal types alone cannot certify this. Grouping only
changes the local typing of this producer. It gives no inverse
distributor on an independently supplied sum. See the
[sum interface](PROGRAMMING_GUIDE.md#mapping-a-sum).

## Inferring the state from the operation types

A slot `f : A ⊸ B` can change the carried state. With the remaining
factors `M`, crossing its edge takes `M ⊗ A` to `M ⊗ B`. The crossing
splits out the argument of `f`, calls it once and pairs the result with
`M`. No wire counts are needed from the caller.

```python
from lang.terms import Id
from lang.types import Arrow, Q, Ten
from operation_lattice import Slot, subsets, walk

q = Q()
qq = Ten(q, q)
slots = (Slot("f", Arrow(q, qq)), Slot("g", Arrow(qq, q)))
both = subsets(slots)
fg = subsets(slots, enabled=lambda used, j: j == 0 or 0 in used)
either_order = walk(slots, both, lambda used, ports, ty: Id(ty))
only_fg = walk(slots, fg, lambda used, ports, ty: Id(ty))
```

With both orders enabled, each starting alternative needs a pair because
`g` can run first. In the order `f` then `g`, one qubit bypasses both
calls. With only that order enabled, a single initial qubit suffices.
These are open terms. Neither individual rectangular slot in this example
is a closed unitary between its own input and output spaces.

For ground domains and codomains, `subsets` splits tensors into factors,
ignores units and keeps a sum as one exact type. At a vertex K, count the
outputs of used positions and subtract their inputs, separately for each
factor. Adding this change to the initial counts must supply the input
of every enabled next call. Taking the maximum deficit over all edges
and zero gives the least initial count for each factor. Sorting the
factors after a call gives every path to K the same type. A supplied
`payload` requests application to the whole indicated argument. Supply
`make` or explicit edges to specify another use of the slots.

## Higher-order slots and numerical witnesses

Slot types are built from ground data, tensor and linear arrow. For example,
after the first two calls a client may still own a callback `k` of type
`((Q ⊸ Q) ⊸ Q) ⊸ Q` and `g` of type `Q ⊸ Q`. After a local mixing step
the two outgoing clients can compute `k (λh. h (g x))` and
`k (λh. g (h x))`. The [callback tests](../python/tests/test_lattice_callbacks.py)
check the open interfaces and concrete arguments through three levels
of nesting.

For ordinary operation ports, [witness.present](../python/src/operation_lattice/witness.py)
takes a supplied unitary QC-QC witness with positive edge matrices and
a pure boundary tensor. It checks dimensions, positivity and local balance,
allocates auxiliary memory and constructs local unitaries by numerical
linear algebra. It does not infer a witness from a unitary.

`witness.as_program` builds one open `walk` with the declared input and
output dimensions of every lab. The signed boundary must be unitary, so
the past dimension times the product of lab output dimensions equals the
future dimension times the product of lab input dimensions. A local coin
must balance the full incident spaces, including memory.

For dimensions `i[j]` and `o[j]`, one copy of the state at K has dimension
`D(K) = c × product(o[j] / i[j] for j in K)`. Choose the least positive
integer c making `D(K) / i[j]` integral on every active edge. This quotient
is the memory carried past j on one copy. Multiplying it by `o[j]` gives
the state dimension at the next vertex. Dividing each allocated edge
memory by its per-copy memory gives the multiplicity used by `walk`.
The construction and the numerical allocation use the same calculation.

Numerical dimensions use tensors of prime-dimensional ground digits,
with unit for dimension one. This convention keeps factor permutations
explicit. It is only a choice of encoding for a numerical witness.
Supplied typed slots in `subsets` keep their original types. A terminal
coin in incoming-edge order can use `walk(..., finish=...)`. The callback
`finish(arrivals, reg)` receives the incoming lane numbers and returns an
endomorphism on the public register in sorted lane order.

The [witness tests](../python/tests/test_lattice_witness.py) compare
compiled operators including phases, check clean auxiliary return, and
exercise unequal ports, internal joins and unused labels. Dense witness
matrices and local unitary synthesis limit the practical instance size.

## Replay

From `quant_proto_phase01` with the project dependencies active, run

```sh
(cd ocaml && dune runtest)
(cd python && PYTHONPATH=src python -m pytest -q tests/test_contexts.py tests/test_lattice_*.py)
```
