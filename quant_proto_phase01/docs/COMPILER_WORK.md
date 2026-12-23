# When the compiler may share work

A program may use a term twice. The compiler may compute the term's intrinsic properties once. Each occurrence still gets its own binding, wires, decisions, phase, obligations and evidence. This distinction applies to both ordinary and higher-order compilation.

## Choosing a representation for a pass

| The result depends on | How to compute it | What is shared |
|---|---|---|
| An immutable type or term and immediate child facts | `fold_nodes` or the OCaml `Rep.shared_fold` | One result per node in Python and per distinct type in the OCaml fold. Every edge still contributes to the parent, including repeated edges. |
| Identical types decoded separately | Child-first constructor keys in `lang.types.type_key` | Numerical layout and expression, with exact association and polarity. The logical owner and label belong to the caller. |
| Syntax alone, with nonuniform recursion | `node_fact` on the recursive operation | A complete result after successful analysis. This includes negative answers. |
| Syntax in a lexical environment | Pass immutable context explicitly to `node_fact` | Only identical contexts. For example, the width of an application depends on the set of retained heads. |
| A boundary's physical order | `compile.coordinates` and `compile.code_layout` | An inverse index per translation, ordered factors and placements. Boundary validation still checks owners and support. |
| A live connection, projection or decision | Query the current graph at the point of use | No cached decision over mutable connections. A compiled ordinary leaf may share an instruction template within one lowering. Each placement emits that template separately. |
| A proposed circuit | Exact local additive prices or a complete gate histogram | Only an exact price for the stated objective. Order, depth and phase checks still need their own evidence. |

The analysis tables belong to the outer `analysis_scope`. Subcompilations, including competing implementations, can read the same immutable facts. The tables are released in a finally block, including on failure. A standalone fold has its own temporary table. A key based on object identity always retains the subject. Never retain a parsed tree in a process-global registry. Bridge case evidence belongs to the sequence that was decoded.

## Cost of the bookkeeping

For a finite acyclic syntax graph with V distinct nodes and E edges, the Python bottom-up fold visits V nodes and combines E child results. This bounds visits, assuming the stated child enumeration and ordinary dictionary operations. It excludes the cost of combination, big integers, generated terms, the sizes of any stored facts and outputs that enumerate occurrences. There can be multiple distinct contexts for one term. A transformation that allocates a genuinely new term may require new analysis.

The OCaml fold has a different bound. `Rep.indexed_fold` computes one
result per distinct constructor and ordered child IDs, after mapping variable
labels. This is the exact persistent key for the lifetime of a fold. The
bridge maps all variables to Q, while `Rep.shared_fold` retains their labels.
Rebuilding an equal type may require walking its children again. No call to
the result function is repeated for an existing key.

A shallow structural hash alone cannot distribute copies of a type over an
identity table. Keep just the latest physical shortcut per hash and test
physical equality before using it. Each root also gets a private table of
saved subgraphs. A miss at a binary node charges one visit plus the work of
its children. Save the node when the total reaches a block of 256 and then
charge zero to its parent. Hits also charge zero. This keeps an alternating
shared graph from expanding into a tree even if every shortcut collides.

For a single acyclic root, each saved node accounts for fewer than two
blocks of binary visits, because both children returned less than a block.
The root leaves less than a block of uncharged work. Each physical node is
saved at most once in that root. The bound counts visits, excluding the
costs of hash lookups and callbacks. The block size trades traversal work
for temporary storage and has no effect on emitted rows. The temporary
table ends with the root so copies in other annotations cannot lengthen
its collision chains.

A sum combines the leaf count and maximum payload of its maximal connected sum **before** rounding the number of tag wires. Tensor and arrow store distinct width and tag information. Cardinality is separate, so a span query need never construct a basis-sized integer or a list of basis states. An untagged wide product can build its ordered bit descriptor directly and retain the original tensor expression. Mixed products preserve the grouping used by the existing frame checks.

For a register of n wires and k lookups, building a reverse index and translating the batch takes expected O(n + k) time. The index records the first occurrence and a request can repeat a wire. Injectivity checks remain at boundaries that require them. Rebuilding a set inside the loop, or searching from the beginning for every wire, can cost O(nk).

## Ask only for what the consumer needs

* The case certificate knows the maximum number of legs of a sealed encoder. Stop as soon as the number of pending subtrees and known legs exceeds that arity, even on a left comb.
* For a coherent join, an ordinary tensor of two frames cannot itself be a projection. A pair can return a projection only by reconstituting a parent that is itself a projection. Use this predicate to decide whether joining the children is legal. Ask for a full joint chart only when the connection requires it. Open faces are observed afresh.
* A full permutation of independent bits certifies the split of a tensor. Separate physical positions by their semantic bit of origin, keeping the order within each factor. An unproved or correlated table still takes the explicit check.
* Read liveness before constructing a replacement route. An unchanged proposal needs no emitted route.
* For a closed inverse use the backend's block composition. A placement map is sufficient. Do not enumerate a wide DAG solely to attach it. Preserve phase and routing. To score a circuit, a complete histogram of parameter-free gates proves its additive price. Any uncounted gate goes through the ordinary scorer. A partial histogram cannot select a winner.
* Clean workspace planning may return early only when no eligible group can exist. A single CX alone has no alternative. Do not move tests across writes or across unrelated controls.

## How to review a new pass

1. Write down the exact input to a fact, including any lexical context. If a supply, owner or branch can change the answer, recompute at the occurrence or use an explicitly versioned immutable input.
2. Give the pass a visit-count test on a shared graph with unequal parents and a test on a long spine. Exercise two contexts on the same syntax and two different wire orders on the same codes.
3. If the operation is a structural query, make the test fail on basis enumeration, full chart construction or recursive subtree hashing. Include a case requiring the more general path.
4. Run `python python/audit_reuse.py` from `quant_proto_phase01`. Review added loops, code materializations and backend command reads. The scan is syntactic. A hit can be justified, and an empty category does not prove a complexity bound.
5. Run `python -m pytest -q tests/test_compiler_reuse.py tests/test_layout_sharing.py` from the Python directory with the usual environment, then run the full suites. Compare compile time separately from parsing, circuit listing, simulation and verification.

## Limits

The compiler still has operations whose output or proof is an explicit table. Nonfactorable placements, general alignment permutations, some primitive code-space proofs, full artifact validation and serialization can all scale with the number of legal words. Identity comparison has symbolic paths and an exact sequence fallback. Producing a complete ordered command list, optimizing a circuit or requesting dense matrices can dominate compilation in other configurations. A bounded table for numerical proofs limits that table's entry count. It does not bound the whole compiler's memory. These invariants protect specific analyses and representations and imply no general linear-time bound on compilation.
