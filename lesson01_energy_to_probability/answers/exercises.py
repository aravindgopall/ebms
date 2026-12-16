"""
Lesson 1 exercises: energy -> probability.

Fill in every TODO, then run:  python3 exercises.py
Only numpy (and matplotlib for exercise 4) is needed.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Exercise 1: Boltzmann distribution over a discrete set of states
# ---------------------------------------------------------------------------
def boltzmann(energies, T=1.0):
    """
    energies: 1D numpy array, the energy of each state
    T: temperature (> 0)
    returns: 1D numpy array of probabilities (same shape, sums to 1)
    """
    # TODO: implement p = exp(-E/T) / Z
    weights = np.exp(-np.asarray(energies, dtype=float) / T)  # whole array at once, no loop
    Z = weights.sum()
    return weights / Z

# ---------------------------------------------------------------------------
# Exercise 1b: make it numerically stable
#   Try boltzmann(np.array([1000., 1001., 1002.])) with your first version.
#   What happens? Use fact #1 from the README to fix it.
# ---------------------------------------------------------------------------
def boltzmann_stable(energies, T=1.0):
    # TODO: same output as boltzmann(), but must not overflow or underflow
    #       for energies like [1000, 1001, 1002] or [-1000, -1001, -1002]
    # Shift by the MIN energy: the lowest-energy state gets exponent exp(0) = 1 and
    # every other exponent is <= 0, so nothing can overflow. Tiny weights may
    # underflow to 0, which is fine (their probability really is ~0).
    return boltzmann(energies - energies.min(), T=T)


# ---------------------------------------------------------------------------
# Exercise 2: temperature
#   Energies of 4 states: [0, 1, 2, 5]
#   BEFORE running anything, predict (write it in ANSWERS below):
#     - roughly what p looks like at T = 0.1
#     - roughly what p looks like at T = 100
#   Then fill in the function below and compare with your prediction.
# ---------------------------------------------------------------------------
def explore_temperature():
    E = np.array([0.0, 1.0, 2.0, 5.0])
    for T in [0.1, 0.5, 1.0, 2.0, 10.0, 100.0]:
        # TODO: compute p with boltzmann_stable and print T and p (rounded to 3 decimals)
        p = boltzmann_stable(E, T)
        print(f"T={T:.1f}: p={np.round(p, 3)}")

# ---------------------------------------------------------------------------
# Exercise 3: continuous 1D, computing Z numerically on a grid
#   For continuous x, Z = ∫ exp(-E(x)/T) dx. In 1D we can approximate it
#   with a sum over a fine grid:  Z ≈ sum(exp(-E(x_i)/T)) * dx
# ---------------------------------------------------------------------------
def partition_function_1d(energy_fn, T=1.0, lo=-10.0, hi=10.0, n=10001):
    """
    energy_fn: function taking a numpy array x, returning energies (same shape)
    returns: approximate Z (a float)
    """
    # TODO
    x = np.linspace(lo, hi, n)
    dx = (hi - lo) / (n - 1)
    E = energy_fn(x)
    Z = np.sum(np.exp(-E / T)) * dx
    return Z


def quadratic_energy(x):
    # E(x) = x^2 / 2
    return 0.5 * x**2


def double_well_energy(x):
    # E(x) = (x^2 - 1)^2   -> two minima, at x = -1 and x = +1
    return (x**2 - 1.0) ** 2


# ---------------------------------------------------------------------------
# Exercise 4: plot (no auto-check, just look)
#   Plot the double-well energy E(x) and the density p(x) = exp(-E/T)/Z
#   for T in [0.1, 0.5, 2.0] on x in [-2.5, 2.5].
#   Save the plot to 'double_well.png'.
# ---------------------------------------------------------------------------
def plot_double_well():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.linspace(-2.5, 2.5, 1001)
    E = double_well_energy(x)  # E does not depend on T, so compute and plot it once

    fig, (ax_e, ax_p) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)

    ax_e.plot(x, E, color="black")
    ax_e.set_ylim(0, 3)  # zoom in on the wells and the barrier at x=0
    ax_e.set_ylabel("E(x)")
    ax_e.set_title("Double-well energy")

    for T in [0.1, 0.5, 2.0]:
        Z = partition_function_1d(double_well_energy, T=T)
        p = np.exp(-E / T) / Z
        ax_p.plot(x, p, label=f"T={T}")
    ax_p.set_xlabel("x")
    ax_p.set_ylabel("p(x)")
    ax_p.set_title("Boltzmann density p(x) = exp(-E/T) / Z")
    ax_p.legend()

    fig.tight_layout()
    fig.savefig("double_well.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Your written answers
# ---------------------------------------------------------------------------
ANSWERS = """
Q1 (Ex 1b): Why did the naive version break, and why is your fix allowed?
A: The naive version broke because it caused numerical overflow or underflow when computing exp(-E/T) for large positive or negative energies. The fix is allowed because shifting all energies by a constant does not change the relative probabilities, as it only scales the partition function Z, which normalizes the probabilities.   

Q2 (Ex 2): Your predictions for T=0.1 and T=100, and were they right?
A: Prediction: at T=0.1 almost all probability goes to the lowest-energy state,
   p ≈ [1, 0, 0, 0]. At T=100 the energy differences (at most 5) are tiny compared
   with T, so p is almost uniform, ≈ [0.25, 0.25, 0.25, 0.25].
   Result: matched. T=0.1 gave [1, 0, 0, 0] and T=100 gave [0.255, 0.252, 0.25, 0.243].
   Why: p_i / p_j = exp(-(E_i - E_j) / T). Small T blows up any energy gap;
   large T shrinks every gap toward 0.

Q3 (Ex 3): With T=1, the quadratic energy gives Z ≈ ?   Which known
    distribution is p(x) = exp(-x^2/2)/Z ?
A:  Z ≈ sqrt(2*pi), and p(x) is a standard normal distribution.

Q4: Say you compute Z with a grid of 100 points per dimension.
    How many energy evaluations does that take in 1D? In 2D? For a 28x28
    grayscale image (784 dims)? What does that tell you about EBMs?
A: 1D: 100 evaluations. 2D: 100^2 = 10,000. 784D: 100^784.
"""


# ===========================================================================
# Checker: don't edit below this line
# ===========================================================================
def _check(name, fn):
    try:
        fn()
        print(f"[PASS] {name}")
    except NotImplementedError:
        print(f"[TODO] {name}")
    except AssertionError as e:
        print(f"[FAIL] {name}: {e}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def _t1():
    p = boltzmann(np.array([0.0, 1.0, 2.0]))
    assert np.isclose(p.sum(), 1.0), "probabilities must sum to 1"
    assert p[0] > p[1] > p[2], "lower energy should give higher probability"
    expected = np.exp(-np.array([0, 1, 2.0])) / np.exp(-np.array([0, 1, 2.0])).sum()
    assert np.allclose(p, expected), f"got {p}, expected {expected}"


def _t1b():
    for E in [np.array([1000.0, 1001.0, 1002.0]), np.array([-1000.0, -1001.0, -1002.0])]:
        with np.errstate(all="raise"):
            p = boltzmann_stable(E)
        assert np.all(np.isfinite(p)), f"non-finite output for {E}"
        assert np.isclose(p.sum(), 1.0)
    p1 = boltzmann_stable(np.array([1000.0, 1001.0, 1002.0]))
    p2 = boltzmann_stable(np.array([0.0, 1.0, 2.0]))
    assert np.allclose(p1, p2), "shifting all energies should not change p"
    p3 = boltzmann_stable(np.array([0.0, 2.0]), T=2.0)
    assert np.allclose(p3, boltzmann_stable(np.array([0.0, 1.0]), T=1.0)), "temperature not handled"


def _reference(E, T=1.0):
    logits = -np.asarray(E, dtype=float) / T
    w = np.exp(logits - logits.max())
    return w / w.sum()


def _t1b_wide():
    # Wide energy spreads and tiny temperatures: the shift must keep EVERY exponent <= 0
    rng = np.random.default_rng(0)
    cases = [
        (np.array([0.0, 1000.0]), 1.0),
        (np.array([0.0, 2000.0]), 1.0),
        (np.array([-5000.0, 0.0, 5000.0]), 1.0),
        (np.array([0.0, 1.0]), 0.001),
        (np.array([0.0, 2.0, 3.0]), 0.001),
        (rng.uniform(-1e4, 1e4, size=1000), 1.0),
    ]
    for E, T in cases:
        # underflow to 0 is fine (that state's probability really is ~0); overflow / NaN is not
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            p = boltzmann_stable(E, T)
        exp = _reference(E, T)
        assert np.all(np.isfinite(p)), f"non-finite output for E={E[:5]}..., T={T}"
        assert np.allclose(p, exp), f"E={E[:5]}..., T={T}: got {p[:5]}, expected {exp[:5]}"


def _t1_speed():
    # 200k states should take milliseconds if you use whole-array numpy ops (no Python loop)
    import time
    E = np.random.default_rng(1).normal(size=200_000)
    t0 = time.perf_counter()
    p = boltzmann(E)
    dt = time.perf_counter() - t0
    assert np.allclose(p, _reference(E)), "wrong result on large input"
    assert dt < 0.5, f"took {dt:.2f}s for 200k states, vectorize it (no loop / np.append)"


def _t3():
    Z = partition_function_1d(quadratic_energy, T=1.0)
    assert np.isclose(Z, np.sqrt(2 * np.pi), rtol=1e-3), f"Z={Z}, expected sqrt(2*pi)≈{np.sqrt(2*np.pi):.4f}"
    Z2 = partition_function_1d(quadratic_energy, T=2.0)
    assert np.isclose(Z2, np.sqrt(4 * np.pi), rtol=1e-3), f"T=2: Z={Z2}, expected {np.sqrt(4*np.pi):.4f}"


if __name__ == "__main__":
    _check("Ex 1  boltzmann", _t1)
    _check("Ex 1  boltzmann speed (vectorized)", _t1_speed)
    _check("Ex 1b boltzmann_stable", _t1b)
    _check("Ex 1b boltzmann_stable wide spread / low T", _t1b_wide)
    print("\n--- Ex 2 temperature sweep ---")
    try:
        explore_temperature()
    except NotImplementedError:
        print("[TODO]")
    print()
    _check("Ex 3  partition_function_1d", _t3)
    try:
        plot_double_well()
        print("Ex 4: if you saved it, open double_well.png")
    except NotImplementedError:
        print("[TODO] Ex 4")
