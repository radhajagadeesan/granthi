"""Census and canonical-carrier gates for sealed ``Source.emit`` fixtures."""

import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures")
DUMPER = os.path.abspath(os.path.join(
    HERE, "..", "..", "ocaml", "test", "dump_release_fixtures.ml"))

sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ocaml"))
from bridge import parse_term  # noqa: E402

from compile.to_pytket import compile, select_frames  # noqa: E402
from lang.types import Unit, width  # noqa: E402
from source_fixture_manifest import (  # noqa: E402
    SEALED_SOURCE_EMIT_FIXTURES,
)
from typing_.check import type_of  # noqa: E402

MODES = (False, True)

# Only direct ``Bridge.term_to_json (Src.emit ...)`` calls count. This excludes
# nearby Linear ``emit`` and Raw ``emit_oterm`` fixtures by construction.
_SOURCE_DUMP = re.compile(
    r'dump\s+\(Filename\.concat\s+dir\s+"([^"]+)\.json"\)\s*'
    r'\(Bridge\.term_to_json\s*\(\s*Src\.emit\b',
    re.MULTILINE,
)


def _fixture_path(name):
    return os.path.join(FIX, name + ".json")


def _fixture(name):
    with open(_fixture_path(name), encoding="utf-8") as f:
        return parse_term(json.load(f))


def _unexplained_root_residuals(result, expected_width):
    """Reject leaked allocation while allowing the canonical root carrier."""
    ports = tuple(result.input_ports or ()) + tuple(result.output_ports or ())
    carrier = tuple(range(expected_width))
    bad = []
    for port in ports:
        name = getattr(port, "name", None)
        wires = tuple(getattr(port, "wires", ()))
        if name == "fn_layout" or any(w not in carrier for w in wires):
            bad.append(port)
        elif name == "ancilla" and not (
                getattr(port, "logical", None) == Unit()
                and wires == carrier):
            bad.append(port)
    return tuple(bad)


def test_manifest_is_unique_and_has_the_expected_release_cardinality():
    assert len(SEALED_SOURCE_EMIT_FIXTURES) == 21
    assert len(set(SEALED_SOURCE_EMIT_FIXTURES)) == 21


def test_manifest_exactly_matches_the_sealed_source_dumper_census():
    with open(DUMPER, encoding="utf-8") as f:
        dumped = tuple(_SOURCE_DUMP.findall(f.read()))
    assert dumped == SEALED_SOURCE_EMIT_FIXTURES


@pytest.mark.parametrize("name", SEALED_SOURCE_EMIT_FIXTURES)
def test_every_manifest_fixture_exists(name):
    assert os.path.isfile(_fixture_path(name)), name


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name", SEALED_SOURCE_EMIT_FIXTURES)
def test_every_sealed_source_fixture_uses_its_complete_type_carrier(
        name, materialize):
    term = _fixture(name)
    _domain, codomain = type_of(term)
    expected = width(codomain)
    selected_in, selected_out = select_frames(term)
    assert selected_in.n_qubits == selected_out.n_qubits == expected

    result = compile(term, materialize=materialize)
    assert result.circuit.n_qubits == expected
    assert result.input_frame.n_qubits == expected
    assert result.output_frame.n_qubits == expected
    assert _unexplained_root_residuals(result, expected) == ()


@pytest.mark.parametrize("materialize", MODES)
@pytest.mark.parametrize("name, expected", (
    ("qswitch_abstract_sealed", 8),
    ("qswitch_partial_fH", 6),
    ("qswitch_hs_specialized", 4),
))
def test_qswitch_abstract_partial_closed_width_table(name, expected,
                                                     materialize):
    term = _fixture(name)
    _domain, codomain = type_of(term)
    selected_in, selected_out = select_frames(term)
    assert width(codomain) == expected
    assert selected_in.n_qubits == selected_out.n_qubits == expected
    result = compile(term, materialize=materialize)
    assert result.circuit.n_qubits == expected
    assert result.input_frame.n_qubits == expected
    assert result.output_frame.n_qubits == expected
    assert _unexplained_root_residuals(result, expected) == ()
