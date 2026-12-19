import numpy as np
import pytest
from sim import inertia_box, jacobian, simulate, invariants
from analysis import growth_slope, inertia_ratios, load_flight

I = inertia_box(0.202, 0.0781, 0.1584, 0.0075)

def test_box_moments_match_reference_phone():
    assert np.allclose(I, [4.23e-4, 1.04e-4, 5.25e-4], rtol=1e-2)

def test_only_intermediate_axis_has_real_eigenvalues():
    ex, ey, ez = (np.linalg.eigvals(jacobian(I, k, 15.0)) for k in range(3))
    assert np.allclose(sorted(ex.real), [-11.60, 0, 11.60], atol=0.01)
    assert np.allclose(ey.real, 0, atol=1e-9) and np.allclose(ez.real, 0, atol=1e-9)

def test_simulation_conserves_invariants():
    t, w, q = simulate(I, [15, 0.3, 0.3], 20.0, 0.005)
    E, L, Llab = invariants(I, w, q)
    assert abs(E / E[0] - 1).max() < 1e-6
    assert np.linalg.norm(Llab - Llab[0], axis=1).max() / L[0] < 1e-5

def test_growth_slope_with_noise():
    t, w, _ = simulate(I, [17, 0.5, 0.3], 0.9, 1e-3)
    rng = np.random.default_rng(0)
    slope, kappa = growth_slope(t[::10], w[::10] + rng.normal(0, 0.1, w[::10].shape), I)
    assert abs(kappa - 0.773) < 0.001 and abs(slope - kappa) < 0.02

def test_inertia_ratios_from_noisy_flight():
    t, w, _ = simulate(I, [17, 0.5, 0.3], 0.9, 1e-3)
    rng = np.random.default_rng(0)
    rx, ry = inertia_ratios(t[::10], w[::10] + rng.normal(0, 0.1, w[::10].shape))
    assert abs(rx - 0.806) < 0.01 and abs(ry - 0.197) < 0.01

def test_stable_spin_is_rejected_for_ratio_fit():
    t, w, _ = simulate(I, [0.0, 0.0, 20.0], 0.9, 1e-3)
    with pytest.raises(ValueError):
        inertia_ratios(t[::10], w[::10])

def test_saturated_file_is_rejected(tmp_path):
    t = np.linspace(0, 1, 101)
    w = np.c_[np.clip(40 * np.sin(6 * t), -34.9, 34.9), 0 * t, 0 * t]
    f = tmp_path / "toss.csv"
    np.savetxt(f, np.c_[t, w], delimiter=",", header="t,wx,wy,wz")
    with pytest.raises(ValueError):
        load_flight(f, 0, 1)
