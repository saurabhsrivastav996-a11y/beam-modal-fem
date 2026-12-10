"""Focused tests for assembly, modal accuracy, transient response, and supports."""

from __future__ import annotations

import unittest

import numpy as np

from src.beam_model import Beam, assemble, free_dofs
from src.modal_analysis import analytical_frequencies, modal_solution
from src.sensitivity import rotational_support_sweep
from src.transient_fft import impact_response


class BeamFemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.beam = Beam()

    def test_assembled_matrices_are_symmetric_and_reduced_matrices_positive_definite(self) -> None:
        stiffness, mass, _ = assemble(self.beam, 8)
        np.testing.assert_allclose(stiffness, stiffness.T, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(mass, mass.T, rtol=0.0, atol=1e-14)
        for support in ("cantilever", "pinned-pinned", "clamped-clamped"):
            free = free_dofs(8, support)
            self.assertGreater(
                np.linalg.eigvalsh(stiffness[np.ix_(free, free)]).min(), 0.0
            )
            self.assertGreater(
                np.linalg.eigvalsh(mass[np.ix_(free, free)]).min(), 0.0
            )

    def test_first_three_modes_match_analytical_solutions(self) -> None:
        for support in ("cantilever", "pinned-pinned", "clamped-clamped"):
            with self.subTest(support=support):
                numerical = modal_solution(self.beam, 20, support, modes=3)[0]
                exact = analytical_frequencies(self.beam, support, modes=3)
                relative_error = np.abs(numerical - exact) / exact
                self.assertTrue(np.all(relative_error < 0.005), relative_error)

    def test_transient_fft_resolves_damped_first_mode(self) -> None:
        response = impact_response(self.beam, elements=20)
        positive = response.frequency > 0.0
        peak_index = np.argmax(response.amplitude[positive])
        measured_peak = response.frequency[positive][peak_index]
        self.assertLessEqual(
            abs(measured_peak - response.damped_frequencies[0]),
            response.frequency_resolution,
        )

    def test_rotational_spring_has_pinned_and_clamped_limits(self) -> None:
        kappa, frequencies = rotational_support_sweep(self.beam, elements=40, points=60)
        clamped = analytical_frequencies(self.beam, "cantilever", modes=1)[0]
        zero_stiffness_frequency = modal_solution(
            self.beam, 40, "cantilever", modes=1, rotational_spring=0.0
        )[0][0]
        self.assertLess(zero_stiffness_frequency / clamped, 1e-8)
        self.assertLess(frequencies[0], clamped)
        self.assertLess(abs(frequencies[-1] - clamped) / clamped, 0.01)
        self.assertTrue(np.all(np.diff(frequencies) > 0.0))
        self.assertLess(kappa[0], kappa[-1])


if __name__ == "__main__":
    unittest.main()
