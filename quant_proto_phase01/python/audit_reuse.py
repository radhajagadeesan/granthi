"""Static review queue for repeated work. Run from any directory.

python python/audit_reuse.py [path/to/quant_proto_phase01]
This is a syntactic inventory. A finding is a request to inspect the code.
"""
import ast
from collections import Counter
from pathlib import Path
import sys


def scan(root):
    counts = Counter()
    files = sorted((root / "python/src").rglob("*.py")) + [root / "ocaml/bridge.py"]
    for file in files:
        tree = ast.parse(file.read_bytes())
        comp = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        parents = {child: node for node in ast.walk(tree)
                   for child in ast.iter_child_nodes(node)}

        def enclosing(n):
            while n in parents:
                n = parents[n]
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return n.name
            return "<module>"

        def mark(kind, node):
            counts[kind] += 1
            print(f"{kind}\t{file.relative_to(root)}:{node.lineno}\t{enclosing(node)}")

        def call_name(node):
            if isinstance(node, ast.Call):
                return getattr(node.func, "id", getattr(node.func, "attr", ""))
            return ""

        for node in ast.walk(tree):
            if isinstance(node, comp):
                # Only the body and filters execute per element. Ignore the
                # initial iterable. A .index may itself be a compact lookup.
                body = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
                body += [f for gen in node.generators for f in gen.ifs]
                for expr in body:
                    for child in ast.walk(expr):
                        if call_name(child) == "index":
                            mark("index-in-comprehension", child)
                        if isinstance(child, ast.Compare):
                            for op, rhs in zip(child.ops, child.comparators):
                                if (isinstance(op, (ast.In, ast.NotIn))
                                        and call_name(rhs) in ("set", "frozenset", "list", "tuple")):
                                    mark("rebuilt-membership", child)
            name = call_name(node)
            if name == "get_commands":
                mark("ordered-list", node)
            elif (name == "pop" and len(node.args) == 1
                  and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0):
                mark("front-pop", node)
            elif (name in ("tuple", "list", "set") and node.args
                  and getattr(node.args[0], "attr", "") == "codes"):
                mark("expand-codes", node)
    print(f"# {len(files)} files", *sorted(counts.items()))
    return counts


if __name__ == "__main__":
    scan(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
