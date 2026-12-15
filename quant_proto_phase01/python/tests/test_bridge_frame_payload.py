"""The compile response includes full boundary frames unless opted out."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ocaml"))
from bridge import handle_compile  # noqa: E402
from compile.frames import Frame  # noqa: E402


@pytest.mark.parametrize("materialize", [False, True])
def test_compile_can_skip_boundary_serialization(monkeypatch, materialize):
    q = {"node": "Q"}
    request = {
        "type": "compile",
        "term": {
            "node": "Seq",
            "f": {"node": "TwistTen", "a": q, "b": q},
            "g": {"node": "GlobalPhase", "theta": 0.3,
                  "ty": {"node": "Ten", "left": q, "right": q}},
        },
        "materialize": materialize,
        "show_gates": True,
    }
    full = handle_compile(request)
    assert full["success"], full
    assert full["input_frame"]["codes"] == [0, 1, 2, 3]
    assert full["output_frame"]["codes"]

    def unexpected_serialization(_frame):
        pytest.fail("the no-frame request serialized a boundary frame")

    monkeypatch.setattr(Frame, "to_json", unexpected_serialization)
    summary = handle_compile({**request, "include_frames": False})
    frame_fields = {"input_frame", "output_frame", "input_ports", "output_ports"}
    assert summary == {field: value for field, value in full.items()
                       if field not in frame_fields}
