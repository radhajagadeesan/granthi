# tests/test_exp_involution.py
"""Tests for ExpSwap and ExpInvolution: exponentials of structural involutions.

These tests verify:
- ExpSwap compiles to XXPhase, YYPhase, ZZPhase gates
- ExpInvolution agrees with the defining unitary on the routed register
- Involution verification works correctly
"""

import pytest
import math
from pytket.circuit import OpType

from lang.types import Q, Ten, Plus, Arrow, width
from lang.terms import (
    TwistTen, TwistPlus, AssocTenL, AssocTenR, Seq, Id,
    ExpSwap, ExpInvolution, H, CX,
)
from typing_.check import type_of, assert_well_typed, TypeCheckError
from compile.to_pytket import compile
from core.perm import identity, WirePerm, is_involution, decompose_involution


class TestExpSwapBasics:
    """Basic tests for ExpSwap term."""

    def test_expswap_construction(self):
        """ExpSwap can be constructed with theta and wire indices."""
        exp = ExpSwap(theta=0.5, i=0, j=1)
        assert exp.theta == 0.5
        assert exp.i == 0
        assert exp.j == 1

    def test_expswap_default_type(self):
        """ExpSwap defaults to 2-qubit type."""
        exp = ExpSwap(theta=0.5)
        assert exp.ty_total == Ten(Q(), Q())

    def test_expswap_type_check_valid(self):
        """Valid ExpSwap passes type checking."""
        exp = ExpSwap(theta=0.5, i=0, j=1, ty_total=Ten(Q(), Q()))
        dom, cod = type_of(exp)
        assert dom == cod == Ten(Q(), Q())

    def test_expswap_type_check_same_index(self):
        """ExpSwap with same indices fails type check."""
        exp = ExpSwap(theta=0.5, i=0, j=0, ty_total=Ten(Q(), Q()))
        with pytest.raises(TypeCheckError):
            type_of(exp)

    def test_expswap_type_check_out_of_range(self):
        """ExpSwap with out of range index fails type check."""
        exp = ExpSwap(theta=0.5, i=0, j=5, ty_total=Ten(Q(), Q()))
        with pytest.raises(TypeCheckError):
            type_of(exp)


class TestExpSwapCompilation:
    """Tests for ExpSwap compilation."""

    def test_expswap_compiles_to_three_gates(self):
        """ExpSwap compiles to XXPhase, YYPhase, ZZPhase."""
        ty = Ten(Q(), Q())
        exp = ExpSwap(theta=0.5, i=0, j=1, ty_total=ty)

        result = compile(exp)
        cmds = list(result.circuit.get_commands())

        # Should have 3 gates: XXPhase, YYPhase, ZZPhase
        assert len(cmds) == 3
        op_names = [c.op.type.name for c in cmds]
        assert "XXPhase" in op_names
        assert "YYPhase" in op_names
        assert "ZZPhase" in op_names

    def test_expswap_parameter_conversion(self):
        """ExpSwap converts theta to pytket's alpha parameter."""
        ty = Ten(Q(), Q())
        theta = 0.5
        exp = ExpSwap(theta=theta, i=0, j=1, ty_total=ty)

        result = compile(exp)
        cmds = list(result.circuit.get_commands())

        # All gates should have the same parameter: alpha = -theta/pi
        # Note: pytket normalizes parameters to [0, 4) range, adding 4 to negatives
        expected_alpha = -theta / math.pi
        # Pytket normalizes to [0, 4) by adding 4 to negative values
        if expected_alpha < 0:
            expected_alpha += 4
        for cmd in cmds:
            actual_alpha = cmd.op.params[0]
            assert abs(actual_alpha - expected_alpha) < 1e-10

    def test_expswap_with_offset(self):
        """ExpSwap respects wire offsets in larger circuits."""
        ty = Ten(Ten(Q(), Q()), Ten(Q(), Q()))  # 4 qubits
        # ExpSwap on wires 2 and 3
        exp = ExpSwap(theta=0.5, i=2, j=3, ty_total=ty)

        result = compile(exp)
        cmds = list(result.circuit.get_commands())

        # All gates should be on wires 2 and 3
        for cmd in cmds:
            qubits = [q.index[0] for q in cmd.qubits]
            assert set(qubits) == {2, 3}


class TestExpInvolutionBasics:
    """Basic tests for ExpInvolution term."""

    def test_exp_involution_construction(self):
        """ExpInvolution can be constructed with theta and body."""
        body = TwistTen(Q(), Q())
        exp = ExpInvolution(theta=0.5, body=body)
        assert exp.theta == 0.5
        assert exp.body == body

    def test_exp_involution_type_check(self):
        """ExpInvolution type is same as body's type."""
        body = TwistTen(Q(), Q())
        exp = ExpInvolution(theta=0.5, body=body)

        dom, cod = type_of(exp)
        body_dom, body_cod = type_of(body)
        assert dom == body_dom
        assert cod == body_cod

    def test_exp_involution_rejects_arrow_body(self):
        """ExpInvolution body type must be first-order — no Arrow types."""
        body = TwistTen(Q(), Q())
        higher_ty = Arrow(Q(), Q())
        with pytest.raises(ValueError, match="first-order"):
            ExpInvolution(theta=0.5, body=body, ty_total=higher_ty)


class TestExpInvolutionCompilation:
    """Tests for ExpInvolution compilation."""

    def test_twistten_is_involution(self):
        """TwistTen(Q,Q) is an involution: SWAP² = I."""
        import numpy as np
        body = TwistTen(Q(), Q())
        result = compile(body, materialize=True)
        U = result.circuit.get_unitary()
        # SWAP² = I
        assert np.allclose(U @ U, np.eye(4), atol=1e-9)

    def test_exp_twistten_compiles(self):
        """The exponential of TwistTen has the full SWAP matrix semantics."""
        import numpy as np
        body = TwistTen(Q(), Q())
        theta = 0.5
        exp = ExpInvolution(theta=theta, body=body)

        result = compile(exp, materialize=True)
        U = result.circuit.get_unitary()

        # TwistTen = SWAP, so exp(iθ·SWAP) = cos(θ)·I + i·sin(θ)·SWAP
        SWAP = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=complex)
        expected = math.cos(theta) * np.eye(4) + 1j * math.sin(theta) * SWAP
        assert np.allclose(U, expected, atol=1e-9)

    def test_exp_twistplus_compiles(self):
        """exp(iθ · TwistPlus) compiles correctly via direct unitary synthesis.

        TwistPlus(Q,Q) = X⊗I on Plus(Q,Q) (2 qubits: 1 tag + 1 payload).
        ExpInvolution compiles the body to get U, verifies U²=I, and emits
        cos(θ)·I + i·sin(θ)·U.
        """
        import numpy as np
        body = TwistPlus(Q(), Q())
        theta = 0.5
        exp = ExpInvolution(theta=theta, body=body)

        result = compile(exp, materialize=True)
        U = result.circuit.get_unitary()

        # TwistPlus(Q,Q) = X⊗I on 2 qubits (tag flip on wire 0, identity on payload)
        X_mat = np.array([[0,1],[1,0]], dtype=complex)
        body_U = np.kron(X_mat, np.eye(2))
        expected = math.cos(theta) * np.eye(4) + 1j * math.sin(theta) * body_U
        assert np.allclose(U, expected, atol=1e-9)

    def test_exp_identity_produces_no_gates(self):
        """exp(iθ · Id) produces no gates (identity has no transpositions)."""
        body = Id(Ten(Q(), Q()))
        exp = ExpInvolution(theta=0.5, body=body)

        result = compile(exp)
        cmds = list(result.circuit.get_commands())

        # Identity permutation has no transpositions
        assert len(cmds) == 0

    def test_exp_twistten_twice_is_identity(self):
        """exp(iθ · TwistTen ; TwistTen) is exp(iθ · Id) = Id."""
        body = Seq(TwistTen(Q(), Q()), TwistTen(Q(), Q()))
        exp = ExpInvolution(theta=0.5, body=body)

        result = compile(exp)
        cmds = list(result.circuit.get_commands())

        # TwistTen twice = identity, which is involution with no transpositions
        assert len(cmds) == 0

    def test_exp_involution_with_non_involution_fails(self):
        """ExpInvolution with non-involutive body fails at compile time."""
        # TwistTen(Q, Ten(Q,Q)) is NOT an involution (it's a 3-cycle [1,2,0])
        body = TwistTen(Q(), Ten(Q(), Q()))
        exp = ExpInvolution(theta=0.5, body=body)

        # This should fail during compilation because the body is not involutive
        with pytest.raises(TypeCheckError) as exc:
            compile(exp)
        assert "involution" in str(exc.value).lower()

    def test_exp_involution_rejects_non_involution(self):
        """ExpInvolution rejects body where U² ≠ I."""
        # SWAP · (H⊗I) is not an involution
        ty = Ten(Q(), Q())
        body = Seq(TwistTen(Q(), Q()), H(0, ty))
        exp = ExpInvolution(theta=0.5, body=body, ty_total=ty)

        with pytest.raises(TypeCheckError) as exc:
            compile(exp)
        assert "involution" in str(exc.value).lower()


class TestDecomposeInvolution:
    """Tests for the decompose_involution helper."""

    def test_identity_decomposes_to_empty(self):
        """Identity permutation has no transpositions."""
        p = identity(4)
        swaps = decompose_involution(p)
        assert swaps == []

    def test_single_swap_decomposes(self):
        """Single swap (0,1) decomposes to [(0,1)]."""
        p = WirePerm([1, 0])
        swaps = decompose_involution(p)
        assert swaps == [(0, 1)]

    def test_two_swaps_decompose(self):
        """Two disjoint swaps decompose correctly."""
        # (0,1)(2,3) permutation: [1, 0, 3, 2]
        p = WirePerm([1, 0, 3, 2])
        swaps = decompose_involution(p)
        assert set(swaps) == {(0, 1), (2, 3)}

    def test_non_involution_raises(self):
        """Non-involutive permutation raises error."""
        # 3-cycle (0,1,2): not an involution
        p = WirePerm([1, 2, 0])
        with pytest.raises(ValueError):
            decompose_involution(p)


class TestExpInvolutionIntegration:
    """Integration tests for exp involutions in circuits."""

    def test_exp_involution_in_sequence(self):
        """ExpInvolution can be used in sequence with gates."""
        import numpy as np
        ty = Ten(Q(), Q())
        theta = 0.5
        prog = Seq(
            H(0, ty),
            ExpInvolution(theta=theta, body=TwistTen(Q(), Q()), ty_total=ty),
            CX(0, 1, ty),
        )

        result = compile(prog, materialize=True)

        # Verify the circuit produces a valid unitary
        U = result.circuit.get_unitary()
        assert U.shape == (4, 4)
        # Unitary check: U†U = I
        assert np.allclose(U @ U.conj().T, np.eye(4), atol=1e-9)


class TestExpInvolutionCompositionLaw:
    """Test exp_i(θ,P) ; exp_i(θ,P) = exp_i(2θ,P) via unitary extraction."""

    @staticmethod
    def matrices_equal_up_to_phase(A, B, tol=1e-9):
        """Check if A = e^{iφ} · B for some phase φ."""
        import numpy as np
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                if abs(B[i, j]) > tol:
                    if abs(A[i, j]) < tol:
                        return False, 0
                    phase = A[i, j] / B[i, j]
                    diff = abs(A - phase * B).max()
                    return diff < tol, phase
        return False, 0

    def test_twist_compiles_to_swap(self):
        """TwistTen(Q,Q) compiles to SWAP (verified by unitary extraction)."""
        import numpy as np
        twist = TwistTen(Q(), Q())
        result = compile(twist, materialize=True)
        U = result.circuit.get_unitary()

        SWAP = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=complex)
        match, _ = self.matrices_equal_up_to_phase(U, SWAP)
        assert match, "TwistTen should compile to SWAP"

    def test_composition_equals_swap_up_to_phase(self):
        """exp_i(π/4, twist) ; exp_i(π/4, twist) = SWAP up to global phase."""
        import numpy as np
        ty = Ten(Q(), Q())
        twist = TwistTen(Q(), Q())
        theta = math.pi / 4

        exp_twist = ExpInvolution(theta=theta, body=twist, ty_total=ty)
        composed = Seq(exp_twist, exp_twist)
        result = compile(composed)
        U = result.circuit.get_unitary()

        SWAP = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=complex)
        match, phase = self.matrices_equal_up_to_phase(U, SWAP)
        assert match, "Composition should equal SWAP up to phase"
        assert abs(abs(phase) - 1.0) < 1e-9, "Phase should have magnitude 1"

    def test_composition_law_pi_4(self):
        """exp_i(π/4) ; exp_i(π/4) = exp_i(π/2) (verified by unitary)."""
        import numpy as np
        ty = Ten(Q(), Q())
        twist = TwistTen(Q(), Q())
        theta = math.pi / 4

        # Compile composition
        exp_twist = ExpInvolution(theta=theta, body=twist, ty_total=ty)
        composed = Seq(exp_twist, exp_twist)
        U_composed = compile(composed).logical_unitary()

        # Compile direct exp_i(2θ)
        exp_double = ExpInvolution(theta=2*theta, body=twist, ty_total=ty)
        U_double = compile(exp_double).logical_unitary()

        match, _ = self.matrices_equal_up_to_phase(U_composed, U_double)
        assert match, "exp(θ);exp(θ) should equal exp(2θ)"

    @pytest.mark.parametrize("theta", [math.pi/8, math.pi/6, math.pi/4, math.pi/3])
    def test_composition_law_various_angles(self, theta):
        """Test composition law for various angles (verified by unitary)."""
        import numpy as np
        ty = Ten(Q(), Q())
        twist = TwistTen(Q(), Q())

        exp_twist = ExpInvolution(theta=theta, body=twist, ty_total=ty)
        composed = Seq(exp_twist, exp_twist)
        U_composed = compile(composed).logical_unitary()

        exp_double = ExpInvolution(theta=2*theta, body=twist, ty_total=ty)
        U_double = compile(exp_double).logical_unitary()

        match, _ = self.matrices_equal_up_to_phase(U_composed, U_double)
        assert match, f"Composition law failed for θ={theta}"


class TestPauliConjugation:
    """Test Pauli operations on qubit encoded as I+I.

    With Option B, Plus(Unit(), Unit()) = 1 wire (just the tag qubit).
    The logical qubit IS the physical tag qubit — no extraction needed.

    NOTE: ExpInvolution(TwistPlus) no longer captures the X gate (since
    wire perm is identity with Option B). These tests are adapted accordingly.
    """

    @staticmethod
    def matrices_equal_up_to_phase(A, B, tol=1e-9):
        import numpy as np
        for i in range(B.shape[0]):
            for j in range(B.shape[1]):
                if abs(B[i,j]) > tol:
                    if abs(A[i,j]) < tol:
                        return False, 0
                    phase = A[i,j] / B[i,j]
                    diff = abs(A - phase * B).max()
                    return diff < tol, phase
        return False, 0

    def test_twist_plus_is_pauli_x(self):
        """TwistPlus(I,I) = Pauli-X on logical qubit (the tag qubit).

        With Option B, Plus(Unit(), Unit()) = 1 wire. TwistPlus emits X gate.
        """
        import numpy as np
        from lang.types import Unit, Plus
        ty = Plus(Unit(), Unit())
        twist = TwistPlus(Unit(), Unit())
        U = compile(twist, materialize=True).circuit.get_unitary()
        expected = np.array([[0,1],[1,0]], dtype=complex)
        match, _ = self.matrices_equal_up_to_phase(U, expected)
        assert match, "TwistPlus(I,I) should be Pauli-X"

    def test_z_gate_on_wire0_is_pauli_z(self):
        """Z[0] on I+I = Pauli-Z on logical qubit (the tag qubit).

        With Option B, the tag qubit is wire 0 (the only wire).
        """
        import numpy as np
        from lang.types import Unit, Plus
        from lang.terms import Z
        ty = Plus(Unit(), Unit())
        Z_gate = Z(0, ty)
        U = compile(Z_gate).circuit.get_unitary()
        expected = np.array([[1,0],[0,-1]], dtype=complex)
        match, _ = self.matrices_equal_up_to_phase(U, expected)
        assert match, "Z[0] should be Pauli-Z"

    def test_conjugation_equals_y(self):
        """exp(iπ/4 · X) ; Z ; exp(-iπ/4 · X) = -Y (Pauli conjugation).

        With direct unitary synthesis, ExpInvolution(TwistPlus) correctly
        produces exp(iθ·X). Conjugating Z by exp(iπ/4·X) rotates Z → -Y.
        """
        import numpy as np
        from lang.types import Unit, Plus
        from lang.terms import Z
        ty = Plus(Unit(), Unit())
        twist = TwistPlus(Unit(), Unit())

        exp_X_pos = ExpInvolution(theta=math.pi/4, body=twist, ty_total=ty)
        exp_X_neg = ExpInvolution(theta=-math.pi/4, body=twist, ty_total=ty)
        Z_gate = Z(0, ty)

        conjugation = Seq(exp_X_pos, Z_gate, exp_X_neg)
        U = compile(conjugation, materialize=True).circuit.get_unitary()

        # exp(iπ/4·X) Z exp(-iπ/4·X) = -Y
        expected_neg_Y = np.array([[0, 1], [-1, 0]], dtype=complex)
        match, _ = self.matrices_equal_up_to_phase(U, expected_neg_Y)
        assert match, f"Conjugation should give -Y, got:\n{U}"


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_half_pi_row_exchange_keeps_permutation_and_relative_phase(materialize, sign):
    import numpy as np
    from lang.terms import DatatypeControl, PlusMap
    from lang.types import Unit

    tag = Plus(Unit(), Unit())
    short, pair = Ten(Q(), Unit()), Ten(Q(), Q())
    row = Plus(short, pair)
    exchange = PlusMap(short, pair, Id(short), TwistTen(Q(), Q()))
    exp = ExpInvolution(sign * math.pi / 2, exchange, row)
    term = DatatypeControl("slot", 2, tag, row, (Id(row), exp))
    out = compile(term, materialize=materialize)

    # The long row occupies words 4 through 7. Preserve even the padded
    # words of the short row, including the scalar on the selected arm.
    perm = np.eye(8)[:, [0, 1, 2, 3, 4, 6, 5, 7]]
    expected = np.eye(16, dtype=complex)
    expected[8:, 8:] = sign * 1j * perm
    np.testing.assert_allclose(out.circuit.get_unitary(), expected, atol=1e-12)
    assert OpType.CnX in {cmd.op.type for cmd in out.circuit.get_commands()}


@pytest.mark.parametrize("materialize", [False, True])
def test_half_pi_generator_keeps_its_own_phase_and_output_route(materialize):
    import numpy as np
    from lang.terms import GlobalPhase

    ty = Ten(Q(), Q())
    generator = Seq(TwistTen(Q(), Q()), GlobalPhase(math.pi, ty))
    out = compile(ExpInvolution(math.pi / 2, generator, ty), materialize=materialize)

    # exp(iπ(-SWAP)/2) = -i SWAP. Only the fixed interface pays for it.
    np.testing.assert_allclose(out.logical_unitary(),
                               -1j * np.eye(4)[:, [0, 2, 1, 3]], atol=1e-12)
    assert out.perm.new_to_old == ([0, 1] if materialize else [1, 0])
    assert out.circuit.n_gates == int(materialize)


@pytest.mark.parametrize("sign", [1, -1])
def test_half_pi_adjacent_angle_still_uses_dense_synthesis(sign):
    from lang.terms import GlobalPhase

    angle = math.nextafter(sign * math.pi / 2, sign * math.inf)
    ty = Ten(Q(), Q())
    # This generator is involutive and has no structural spectrum witness.
    # The exact half-pi path could emit it directly, but must not snap a
    # neighboring angle and bypass the dense fallback.
    generator = Seq(TwistTen(Q(), Q()), GlobalPhase(math.pi, ty))
    out = compile(ExpInvolution(angle, generator, ty))
    assert [cmd.op.type for cmd in out.circuit.get_commands()] == [OpType.Unitary2qBox]


def test_half_pi_noninvolution_still_rejected():
    from lang.terms import S

    with pytest.raises(TypeCheckError, match="must be an involution"):
        compile(ExpInvolution(math.pi / 2, S(0, Q()), Q()))


def _routed_unitary(compiled):
    matrix = compiled.circuit.get_unitary()
    n = compiled.circuit.n_qubits
    return (matrix.reshape((2,) * n + (1 << n,))
            .transpose(tuple(compiled.perm.new_to_old) + (n,)).reshape(matrix.shape))


def _uses_dense_box(circuit):
    from pytket.circuit import CircBox, QControlBox

    pending = [cmd.op for cmd in circuit.get_commands()]
    while pending:
        op = pending.pop()
        if op.type in (OpType.Unitary1qBox, OpType.Unitary2qBox, OpType.Unitary3qBox):
            return True
        if isinstance(op, QControlBox):
            pending.append(op.get_op())
        elif isinstance(op, CircBox):
            pending.extend(cmd.op for cmd in op.get_circuit().get_commands())
    return False


@pytest.mark.parametrize("materialize", [False, True])
def test_small_structural_exchange_keeps_phase_under_nested_control(materialize):
    import numpy as np
    from compile.rewrite_cost import circuit_cost
    from lang.terms import DatatypeControl, PlusMap
    from lang.types import Unit

    q = Q()
    tag = Plus(Unit(), Unit())
    pair = Ten(q, q)
    row = Plus(q, pair)
    exchange = PlusMap(q, pair, Id(q), TwistTen(q, q))
    theta = 0.37
    rotation = ExpInvolution(theta, exchange, row)
    inner = DatatypeControl("inner", 2, tag, row, (Id(row), rotation))
    nested_payload = Ten(tag, row)
    outer = DatatypeControl("outer", 2, tag, nested_payload, (inner, Id(nested_payload)))
    out = compile(Seq(outer, TwistTen(tag, nested_payload)), materialize=materialize)

    # Only tag word 01 rotates. Its scalar term remains relative to the
    # other three sectors. The final permutation moves the outer tag last.
    swap = np.eye(8)[:, [0, 1, 2, 3, 4, 6, 5, 7]]
    expected = np.eye(32, dtype=complex)
    expected[8:16, 8:16] = np.cos(theta) * np.eye(8) + 1j * np.sin(theta) * swap
    route = np.eye(32)[:, [(word % 16) * 2 + word // 16 for word in range(32)]]
    np.testing.assert_allclose(_routed_unitary(out), route @ expected, atol=1e-12, rtol=0)
    assert not _uses_dense_box(out.circuit)
    assert circuit_cost(out)[1] < 1814


@pytest.mark.parametrize("materialize", [False, True])
def test_small_exponential_preserves_legacy_physical_padding(materialize):
    import numpy as np
    from lang.terms import PlusMap, X

    q = Q()
    pair = Ten(q, q)
    row = Plus(q, pair)
    body = PlusMap(q, pair, X(0, q), Id(pair))
    theta = 0.37
    out = compile(ExpInvolution(theta, body, row), materialize=materialize)

    # The old small-body emitter extends X over both values of the spare
    # payload wire under tag 0. A legal-code-only certificate would miss
    # the exchange of the padding words 001 and 011.
    perm = np.eye(8)[:, [2, 3, 0, 1, 4, 5, 6, 7]]
    expected = np.cos(theta) * np.eye(8) + 1j * np.sin(theta) * perm
    np.testing.assert_allclose(_routed_unitary(out), expected, atol=1e-12, rtol=0)
    assert [cmd.op.type for cmd in out.circuit.get_commands()] == [OpType.Unitary3qBox]


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize("theta", [-0.23, 1e100])
def test_small_structural_pauli_product_without_control(materialize, theta):
    import numpy as np
    from compile.rewrite_cost import circuit_cost
    from lang.terms import TenTerm, Z

    q = Q()
    pair = Ten(q, q)
    product = TenTerm(Z(0, q), Z(0, q))
    out = compile(ExpInvolution(theta, product, pair), materialize=materialize)

    expected = np.diag(np.exp(1j * theta * np.array([1, -1, -1, 1])))
    np.testing.assert_allclose(_routed_unitary(out), expected, atol=1e-12, rtol=0)
    assert not _uses_dense_box(out.circuit)
    assert circuit_cost(out)[1] == 3


def test_small_pauli_with_spectator_uses_one_rz():
    import numpy as np
    from compile.rewrite_cost import circuit_cost
    from lang.terms import TenTerm, Z

    q = Q()
    theta = 0.37
    body = TenTerm(Z(0, q), Id(q))
    compiled = compile(ExpInvolution(theta, body, Ten(q, q)))
    expected = np.diag(np.exp(1j * theta * np.array([1, 1, -1, -1])))
    np.testing.assert_allclose(_routed_unitary(compiled), expected, atol=1e-12, rtol=0)
    assert float(compiled.circuit.phase) == 0
    assert [command.op.type for command in compiled.circuit.get_commands()] == [OpType.Rz]
    assert circuit_cost(compiled) == (1, 1)


@pytest.mark.parametrize("selected", [(), (0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("materialize", [False, True])
def test_rz_absorbs_phase_of_mixed_guarded_parity(selected, materialize):
    import numpy as np
    from lang.terms import DatatypeControl, PlusMap, TenTerm, Z
    from lang.types import Unit

    q = Q()
    branch = Plus(q, q)
    pair = Ten(q, q)
    payload = Ten(branch, pair)
    guarded_z = PlusMap(q, q, Id(q), Z(0, q))
    unconditional_z = TenTerm(Z(0, q), Id(q))
    # Put the guarded sign first in the type to test selection of the
    # unconditional sign bit as the parity pivot.
    generator = TenTerm(guarded_z, unconditional_z)
    theta = 0.31
    program = ExpInvolution(theta, generator, payload)
    tag = Plus(Unit(), Unit())
    for value in reversed(selected):
        arms = (program, Id(payload)) if value == 0 else (Id(payload), program)
        program = DatatypeControl("bit", 2, tag, payload, arms)
        payload = Ten(tag, payload)
    out = compile(program, materialize=materialize)

    local = []
    for word in range(16):
        tag_bit = (word >> 3) & 1
        guarded_bit = (word >> 2) & 1
        pivot_bit = (word >> 1) & 1
        local.append(np.exp(1j * theta * (-1) ** (pivot_bit ^ (tag_bit & guarded_bit))))
    word = sum(bit << i for i, bit in enumerate(reversed(selected)))
    expected = np.ones(16 << len(selected), dtype=complex)
    expected[word * 16:(word + 1) * 16] = local
    np.testing.assert_allclose(_routed_unitary(out), np.diag(expected), atol=1e-12, rtol=0)
    if not selected:
        assert float(out.circuit.phase) == 0
        assert OpType.Rz in {command.op.type for command in out.circuit.get_commands()}


@pytest.mark.parametrize("empty", [False, True])
def test_structural_exponential_retains_phase_without_an_unconditional_pivot(empty):
    import numpy as np
    from pytket.circuit import Circuit
    from compile.structural_exponential import emit_structural_exponential
    from lang.terms import PlusMap, Z

    q = Q()
    payload = Plus(q, q)
    theta = 0.31
    generator = Id(payload) if empty else PlusMap(q, q, Id(q), Z(0, q))
    circuit = Circuit(2)
    assert emit_structural_exponential(circuit, generator, (0, 1), theta / math.pi)
    expected = np.diag(np.exp(1j * theta * np.array([1, 1, 1, 1 if empty else -1])))
    np.testing.assert_allclose(circuit.get_unitary(), expected, atol=1e-12, rtol=0)
    assert float(circuit.phase) == pytest.approx(theta / math.pi)
    if empty:
        assert circuit.n_gates == 0


@pytest.mark.parametrize("materialize", [False, True])
def test_small_tiny_exponential_keeps_phase_under_control(materialize):
    import numpy as np
    from lang.terms import DatatypeControl, TenTerm, Z
    from lang.types import Unit

    q = Q()
    tag = Plus(Unit(), Unit())
    pair = Ten(q, q)
    product = TenTerm(Z(0, q), Z(0, q))
    theta = math.pi * 5e-11
    rotation = ExpInvolution(theta, product, pair)
    out = compile(DatatypeControl("bit", 2, tag, pair, (rotation, Id(pair))),
                  materialize=materialize)

    # A global phase placed on the active arm is relative to the other
    # arm. The accuracy here must distinguish the entire small rotation.
    expected = np.eye(8, dtype=complex)
    expected[:4, :4] = np.diag(np.exp(1j * theta * np.array([1, -1, -1, 1])))
    np.testing.assert_allclose(_routed_unitary(out), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("materialize", [False, True])
def test_wide_pauli_product(materialize):
    import numpy as np
    from lang.terms import TenTerm, Z

    payload = Ten(Ten(Q(), Q()), Ten(Q(), Q()))
    pair = TenTerm(Z(0, Q()), Z(0, Q()))
    theta = 0.37
    out = compile(ExpInvolution(theta, TenTerm(pair, pair), payload), materialize=materialize)
    expected = np.diag([
        np.exp(1j * theta * (-1) ** word.bit_count()) for word in range(16)
    ])
    np.testing.assert_allclose(out.circuit.get_unitary(), expected, atol=1e-12)
    assert out.circuit.n_qubits == 4
    assert out.circuit.n_gates == 7


@pytest.mark.parametrize("materialize", [False, True])
def test_wide_sum_controls_register_exchange_and_keeps_padding(materialize):
    import numpy as np
    from lang.terms import PlusMap

    cell = Ten(Q(), Q())
    exchanged = Ten(cell, cell)
    payload = Plus(cell, exchanged)
    body = PlusMap(cell, exchanged, Id(cell), TwistTen(cell, cell))
    theta = -0.31
    out = compile(ExpInvolution(theta, body, payload), materialize=materialize)
    images = list(range(16)) + [
        16 + 4 * (word % 4) + word // 4 for word in range(16)
    ]
    perm = np.eye(32)[:, images]
    expected = np.cos(theta) * np.eye(32) + 1j * np.sin(theta) * perm
    np.testing.assert_allclose(out.circuit.get_unitary(), expected, atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_wide_grouped_tag_exchanges_with_entangled_spectator(materialize):
    import numpy as np
    from lang.terms import PlusMap, TagPerm, TenTerm
    from lang.types import Unit

    pair = Plus(Unit(), Unit())
    four = Plus(pair, pair)
    labels = Plus(pair, four)
    body = PlusMap(pair, four, TagPerm((1, 0), pair), TagPerm((3, 2, 1, 0), four))
    payload = Ten(Q(), labels)
    theta = 0.23
    out = compile(ExpInvolution(theta, TenTerm(Id(Q()), body), payload), materialize=materialize)
    perm = np.kron(np.eye(2), np.eye(8)[:, [1, 0, 5, 4, 3, 2, 6, 7]])
    expected = np.cos(theta) * np.eye(16) + 1j * np.sin(theta) * perm
    np.testing.assert_allclose(out.circuit.get_unitary(), expected, atol=1e-12)


def test_wide_pauli_product_does_not_request_a_matrix(monkeypatch):
    from pytket.circuit import Circuit
    from lang.terms import TenTerm, Z

    def unexpected_matrix(*_args):
        pytest.fail("wide structural exponential attempted dense unitary extraction")

    monkeypatch.setattr(Circuit, "get_unitary", unexpected_matrix)
    payload, body = Q(), Z(0, Q())
    for _ in range(19):
        payload, body = Ten(Q(), payload), TenTerm(Z(0, Q()), body)
    out = compile(ExpInvolution(0.29, body, payload))
    assert out.circuit.n_qubits == 20
    assert out.circuit.n_gates == 39


def test_wide_sum_remaps_payload_guards_after_reindexing_tag_pairs():
    import numpy as np
    from lang.terms import PlusMap, TagPerm, TenTerm, Z
    from lang.types import Unit

    pair = Plus(Unit(), Unit())
    cell = Ten(Q(), Q())
    payload = Plus(cell, pair)
    body = PlusMap(cell, pair, TenTerm(Z(0, Q()), Id(Q())), TagPerm((1, 0), pair))
    theta = 0.19
    circ = compile(ExpInvolution(theta, body, payload)).circuit

    perm = np.eye(16)
    perm[2, 2] = perm[3, 3] = -1
    perm[:, [4, 8]] = perm[:, [8, 4]]
    expected = np.cos(theta) * np.eye(16) + 1j * np.sin(theta) * perm
    np.testing.assert_allclose(circ.get_unitary(), expected, atol=1e-12)


def test_wide_sum_leaves_nonzero_payload_padding_fixed():
    import numpy as np
    from lang.terms import PlusMap, Z

    wide = Ten(Q(), Ten(Q(), Q()))
    payload = Plus(Q(), wide)
    body = PlusMap(Q(), wide, Z(0, Q()), Id(wide))
    theta = 0.27
    circ = compile(ExpInvolution(theta, body, payload)).circuit

    diagonal = np.full(16, np.exp(1j * theta))
    diagonal[4] = np.exp(-1j * theta)
    np.testing.assert_allclose(circ.get_unitary(), np.diag(diagonal), atol=1e-12)


@pytest.mark.parametrize("materialize", [False, True])
def test_wide_exponential_keeps_scalar_under_coherent_control(materialize):
    import numpy as np
    from lang.terms import DatatypeControl, TenTerm, Z
    from lang.types import Unit

    tag = Plus(Unit(), Unit())
    qubits = Ten(Q(), Ten(Q(), Ten(Q(), Q())))
    body = TenTerm(Z(0, Q()), Id(qubits.right))
    theta = 0.31
    term = DatatypeControl("bit", 2, tag, qubits, (
        ExpInvolution(theta, body, qubits), Id(qubits),
    ))
    out = compile(term, materialize=materialize)
    diagonal = np.array([np.exp(1j * theta)] * 8 + [np.exp(-1j * theta)] * 8 + [1] * 16)
    np.testing.assert_allclose(out.circuit.get_unitary(), np.diag(diagonal), atol=1e-12)
