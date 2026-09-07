"""NF-0: canonical normal-form feasibility diagnostics.

TEST-ONLY. Nothing here modifies the compiler. It measures whether the
existing pipeline can produce the canonical normal derivations the reference
emitter is defined on.

The reference rule under test:

    the reference emitter is defined on canonical normal derivations; every
    syntactic premise reached by structural recursion is consequently normal,
    and a clause that CONSTRUCTS an auxiliary term first normalizes and
    canonically retypes it before recursive emission.
"""

import json
import os
import sys

import pytest

from lang.types import Unit, Q, Ten, Plus, Arrow
from lang.terms import (Id, Seq, Apply, Lam, Var, Pair, LetPair, TenTerm,
                        PlusMap, NPlusMap, Case, CaseExpr, H as Hg)
from compile.to_pytket import _normalize, _substitute
from typing_.check import type_of

I, q = Unit(), Q()
qq = Arrow(q, q)
FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def _fixture(name):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                    "ocaml"))
    from bridge import parse_term
    with open(os.path.join(FIX, name + ".json")) as f:
        return parse_term(json.load(f))


# ---------------------------------------------------------------------------
# D. The full-NF predicate
# ---------------------------------------------------------------------------

# The NF-0 predicate was incomplete: it fell through on unknown constructors
# (silently classifying them as normal) and its "idempotence" test compared
# only types. Both are superseded by the exhaustive, fail-loud predicate in
# test_nf1_beta_tensor.py, which is imported here so a single definition is
# audited rather than two divergent ones.

sys.path.insert(0, os.path.dirname(__file__))
from test_nf1_beta_tensor import (            # noqa: E402
    first_redex, is_nf_beta_tensor, _kind, UnknownConstructor, nf,
    structurally_equal, binder_census,
)

is_full_nf = is_nf_beta_tensor      # NF_beta_tensor only -- NOT canonical NF


# ---------------------------------------------------------------------------
# C. The normalizer audit, as executable assertions
# ---------------------------------------------------------------------------

def test_python_normalizer_beta_reduces():
    """The paper's rule (A) at the seam: `_normalize` contracts
    Apply(Lam(x, t), e) -> t[e/x], unrestricted (no value premise on e,
    no closedness condition). The redex here reduces to its argument."""
    red = Apply(Lam("p", q, q, Var("p", q)), Id(q))
    got = _normalize(red)
    assert isinstance(got, Id), (
        "_normalize no longer beta-reduces; rule (A) regressed")
    assert first_redex(red) == "root"


def test_python_substitution_is_capture_avoiding():
    """Substituting a replacement with a free `y` into a term that BINDS
    `y` must alpha-rename the binder, never capture: the free `y` of the
    replacement stays free."""
    got = _substitute(Lam("y", q, q, Var("x", q)), "x", Var("y", q))
    assert isinstance(got, Lam) and got.name != "y", (
        "colliding binder was not alpha-renamed")
    assert isinstance(got.body, Var) and got.body.name == "y", (
        "the substituted variable must remain the free `y`")


def test_compiler_normalize_is_idempotent_structurally():
    """Structural idempotence of the COMPILER's _normalize.

    The earlier version compared only `type_of`, which cannot detect a
    changed term at a fixed interface. This compares structure.
    """
    for name in ("curried_select_3_applied_hst", "qswitch_eta_endoQ",
                 "ctrl_ho_closed_plus_map"):
        t = _fixture(name)
        once = _normalize(t)
        twice = _normalize(once)
        assert structurally_equal(twice, once), f"{name}: not idempotent"


def test_normalize_preserves_exact_source_type():
    """Structural source-type equality, not merely equal wire width."""
    for name in ("curried_select_3_applied_hst", "qswitch_eta_endoQ",
                 "ctrl_ho_closed_plus_map"):
        t = _fixture(name)
        assert type_of(_normalize(t)) == type_of(t), f"{name}: type changed"
