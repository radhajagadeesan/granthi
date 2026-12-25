"""The bridge shares only types and keeps standalone Source dumps readable."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ocaml"))
from bridge import handle_compile, parse_term  # noqa: E402


def envelope(body, rows):
    return {"format": "granthi.types.v1", "types": rows, "term": body}


def repack(tree):
    """Independent reference encoder from the original fixture grammar."""
    rows = []

    def visit(node):
        if isinstance(node, list):
            return [visit(x) for x in node]
        if not isinstance(node, dict):
            return node
        op = node.get("node")
        if op in ("Q", "Unit", "I"):
            row = ["Unit" if op == "I" else op]
        elif op in ("Ten", "Plus"):
            row = [op, visit(node["left"]), visit(node["right"])]
        elif op == "Arrow":
            row = [op, visit(node["dom"]), visit(node["cod"])]
        else:
            return {k: visit(v) for k, v in node.items()}
        if row not in rows:
            rows.append(row)
        return rows.index(row)

    return envelope(visit(tree), rows)


def test_fixture_corpus_decodes_identically():
    fixtures = sorted(Path(__file__).with_name("fixtures").glob("*.json"))
    assert fixtures
    for path in fixtures:
        term = json.loads(path.read_bytes())
        assert parse_term(repack(term)) == parse_term(term), path.name


def test_sharing_is_local_and_does_not_identify_term_occurrences():
    leaf = {"node": "Id", "ty": 1}
    pair = parse_term(envelope({"node": "Pair", "fst": leaf, "snd": leaf},
                               [["Q"], ["Ten", 0, 0]]))
    assert pair.fst is not pair.snd
    assert pair.fst.ty is pair.snd.ty
    assert pair.fst.ty.left is pair.fst.ty.right
    other = parse_term(envelope(leaf, [["Unit"], ["Plus", 0, 0]]))
    assert other.ty != pair.fst.ty


def test_implicit_gate_width_reads_shared_annotations():
    q = {"node": "Q"}
    t = {"node": "Ten", "left": q, "right": q}
    term = {"node": "ExpInvolution", "theta": 0.5, "body": {"node": "Id", "ty": t}}
    assert parse_term(repack(term)) == parse_term(term)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("rewrite", [False, True])
def test_bridge_response_including_frames_and_phase(materialize, rewrite):
    q = {"node": "Q"}
    term = {"node": "Seq", "f": {"node": "TwistTen", "a": q, "b": q},
            "g": {"node": "GlobalPhase", "theta": 0.3,
                  "ty": {"node": "Ten", "left": q, "right": q}}}
    opts = dict(type="compile", materialize=materialize, rewrite=rewrite, show_gates=True)
    old = handle_compile(dict(opts, term=term))
    assert old["success"], old
    assert handle_compile(dict(opts, term=repack(term))) == old


@pytest.mark.parametrize("rows", [
    None, ["Q"], [["Q", 0]], [["Unknown"]], [["Ten", 0, 0]],
    [["Arrow", 1, 1], ["Q"]], [["Q"], ["Plus", -1, 0]],
    [["Q"], ["Ten", False, 0]], [["Q"], ["Arrow", 0, 0.0]],
])
def test_malformed_definitions_are_rejected(rows):
    with pytest.raises(ValueError):
        parse_term(envelope({"node": "H", "i": 0}, rows))


@pytest.mark.parametrize("ref", [-1, 1, False, 0.0, "0", {"node": "Q"}])
def test_bad_references_are_rejected(ref):
    with pytest.raises(ValueError):
        parse_term(envelope({"node": "Id", "ty": ref}, [["Q"]]))


def test_format_is_explicit_and_scoped_to_one_operand():
    msg = envelope({"node": "Id", "ty": 0}, [["Q"]])
    with pytest.raises(ValueError):
        parse_term(dict(msg, format="granthi.types.v2"))
    with pytest.raises(ValueError):
        parse_term(envelope(msg, [["Unit"]]))


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("materialize", [False, True])
def test_h_bool_preserves_the_boolean_interface(rewrite, materialize):
    import numpy as np
    from compile.to_pytket import compile as lower
    from lang.types import Plus, Q, Ten, Unit
    from typing_.check import type_of

    bit = Plus(Unit(), Unit())
    gate = {"node": "HBool"}
    pair = {"node": "TenTerm", "f": {"node": "Id", "ty": {"node": "Q"}},
            "g": gate}
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for node, ty, expected in ((gate, bit, h), (pair, Ten(Q(), bit), np.kron(np.eye(2), h))):
        term = parse_term(node)
        assert term == parse_term(repack(node))
        assert type_of(term) == (ty, ty)
        result = lower(term, materialize=materialize, rewrite=rewrite)
        assert result.circuit.n_gates == 1
        assert not result.work_qubits
        np.testing.assert_allclose(result.circuit.get_unitary(), expected, atol=1e-12)
