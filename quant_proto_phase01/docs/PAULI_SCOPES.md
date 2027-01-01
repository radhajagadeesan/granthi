# Joint synthesis of Pauli conjugations

A client can express a reflection by changing basis, applying signs and
undoing the change of basis. The inverse is valuable information. Once
the compiler has emitted three separate gate sequences, it can be hard
to see that two rotations cancel or that a cheaper basis would give
exactly the same reflection. Keep the scope intact until the local action
is known.

## Where the pass lives

1. Specialize the client. In particular, an application of `over` can
   expose a closed operation and the evidence for its inverse.
2. Let the existing rewrite pipeline cancel inverse pairs, join scopes
   and choose routing. These steps can eliminate the entire scope.
3. At the end of `normalize_run` in
   [rewrite_protocol.py](../python/src/compile/rewrite_protocol.py),
   [pauli_scopes.py](../python/src/compile/pauli_scopes.py) takes a
   **typed** sequence and proposes a replacement on the same logical
   qubits. It accepts a `RepresentationScope` or the corresponding
   explicit sequence with an `Inverse` on either side and an exact
   match for its operand on the other side. It does not infer an
   adjoint from a sample of states.
4. Check the input and output types and both layout frames. Lower with
   the normal emitter. With `rewrite=True` the existing whole-program
   cost comparison chooses between the rewritten and unrewritten
   circuits. It compares CX + TK1, then decomposed command counts,
   retaining the incumbent on a tie. This gives no per-scope minimum
   or guarantee about CX alone. `rewrite=False` bypasses the rule.

There is no new Source syntax, primitive or workspace request. The rule
depends on the closed operations, independently of the caller, data
structure, physical wire assignment and names of generated terms.

## Algebra and checks

All products below use matrix order. Write the scope as $U D U^\dagger$,
so a view that runs first is $U^\dagger$. For a given layout the proof
must hold on the **entire register** and must keep the phase, since a
surrounding coherent choice can observe it.

### 1. Move a rotation through the inner action

Let $G=\exp(i H)$ be one block of the preparation. Its inner action
is $A=V D V^\dagger$, where $V$ comprises the blocks already processed.
If $A H A^\dagger=s H$ for $s$ equal to $+1$ or $-1$, then

$$
G A G^\dagger = \exp(i(1-s)H) A .
$$

Thus the pair cancels or a single block with doubled angles suffices.
The implementation proves this using the **original** inner blocks.
It requires every generator of $H$ to commute with the blocks of $V$.
In $D$, an exponential at exactly $\pm\pi/2$ is a Pauli times a scalar.
Collect the joint commutation sign of these factors. All other
exponentials must commute individually. Every term of $H$ must give the
same sign. A nearby floating-point angle cannot certify this identity.

With no such proof the compiler retains the conjugation. It can still
choose a cheaper implementation for the two sides or share their
internal parity computations.

### 2. Change a preparation only inside its scope

For a column sign $S$ with $S A S^\dagger=A$,

$$
(G S) A (G S)^\dagger = G A G^\dagger .
$$

A single-control $R_y(t)$ arises from $Y_j(a+b Z_i)$ with $b=\pm a$.
On the active sector, multiplying a column by $-1$ gives a reflection.
For the second column, $R_y(t) Z=R_y(\alpha)X R_y(-\alpha)$ where
$\alpha=t/2-\pi/2$ in radians. This costs one CX. The other column
shifts $\alpha$ by $\pi$. An X on the target implements negative control
in combination with the CX.

The sign must commute with every original inner block and the centre.
A block qualifies if it flips none of the bits tested by the sign, or
if an unflipped tested bit disables the generator on the sign sector.
For the latter check the paired coefficients with and without Z on
that bit must cancel exactly there. Otherwise the compiler keeps the
ordinary rotation. The standalone replacement $G\mapsto G S$ would
in general change a program.

### 3. Share the parity calculation

Represent $P(x,z)=i^{|x\cap z|} X^x Z^z$ by two bit masks. Two words
commute precisely when $x\cdot z'+z\cdot x'=0$ modulo two. Adjacent
words with the same flip mask $x$ and the same parity of the number
of Y factors commute. The pass groups them until a mask repeats or the
condition fails. It never sorts across such a boundary.

For a nonempty flip mask, CXs from one pivot to the other flipped bits
leave a single X or Y at the pivot and Z controls elsewhere. Each pair
of Y factors contributes a minus sign. A Hadamard turns X into Z for
synthesis. Pure Z words are grouped by a common pivot. Visit just the
occupied control masks in reflected Gray order. Toggle the differences
into the pivot, rotate, then restore the accumulator after the last
mask. Undo the common basis change once. The emitter uses half-turns
for Ry and Rz and radians for global phases. Preparation scalars cancel
with their adjoints. Scalars in the central action survive.

## What the rule covers

The recognizer accepts qubit products with closed Pauli exponentials
over tensor products of I, X, Y and Z, elementary X, Y, Z, and scalar
phases. It leaves unsupported bodies, open operations, unmatched
returns, sum encodings and unreduced Pauli angles beyond one full turn
to the existing pipeline. Missing a candidate is safe. The analysis
uses masks and lists of actual terms. A dense phase polynomial can
still have exponentially many terms. Checking commutation against
all earlier blocks can take quadratic time in the number of blocks.

## Worked example and regression tests

For one non-leaf level of a complete binary backtracking tree with
one-hot height flags, four Pauli rotations cost 12 CX independently.
The branch split costs two. Running both preparations costs 28 CX.
The height rotation changes sign across the edit, so one doubled
rotation suffices. Two changes of coordinates and four parity updates
cost six CX. On the sector where the split's extra sign acts, the
height rotation is disabled. The split and its return therefore cost
one CX each. The sum is **eight CX per level** for this program.
No test of tree shape appears in the pass.

At depth five, the same original one-hot program now costs 40 CX on
11 qubits. Its packed counterpart costs 112 CX on six qubits. The
packed phase polynomials still cost 92 CX, with 20 for preparations.
Both results use symbolic output wiring and zero extra work qubits.
These measurements illustrate the law for two layouts.

Run `pytest -q python/tests/test_pauli_scopes.py` with the compiler's
usual Python environment. The tests compare complete operators,
including scalars, against independently constructed Pauli matrices.
They cover both scope orientations, coherent control, layout changes,
near-sign angles, a noncommuting column sign and failure to prove an
adjoint. The separate backtracking replay checks the application with
the original Source files.
