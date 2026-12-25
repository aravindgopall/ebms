"""
Lesson 2 exercises: a neural energy function and the maximum-likelihood gradient.

Fill in every TODO, then run:
    python exercises.py            # checks Ex 2-6 (fast)
    python exercises.py --train    # also trains on two moons and saves plots (Ex 6-7)

Everything uses temperature T = 1, so p(x) = exp(-E(x)) / Z.
"""
import math
import sys

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Data (provided): two moons, centered and scaled to roughly [-3, 3] x [-1.5, 1.5]
# ---------------------------------------------------------------------------
def sample_data(n, seed=None):
    from sklearn.datasets import make_moons
    x, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
    x = (x - np.array([0.5, 0.25])) * 2.0
    return torch.tensor(x, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Exercise 1 (pen and paper, answer in ANSWERS below)
#   Show that   d/dθ log Z(θ) = - E_{x ~ p_θ} [ dE_θ(x)/dθ ]
#   (see README for the hints)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Exercise 2: check the identity numerically in 1D (numpy only)
#   Energy: E_θ(x) = θ * x^2 / 2      (a Gaussian with precision θ)
#   So dE/dθ = x^2 / 2, and the exact answer is d/dθ log Z = -1 / (2θ).
# ---------------------------------------------------------------------------
X1D = np.linspace(-20.0, 20.0, 400001)
DX1D = X1D[1] - X1D[0]


def log_Z_1d(theta):
    """log Z(θ) = log ∫ exp(-θ x²/2) dx, approximated on the grid X1D.
    Compute it in log-space (Lesson 1's stable trick) to avoid overflow."""
    logits = -theta * X1D**2 / 2
    return np.max(logits) + np.log(np.sum(np.exp(logits - np.max(logits)))) + np.log(DX1D)

def grad_log_Z_finite_diff(theta, h=1e-5):
    """d/dθ log Z by central finite differences of log_Z_1d."""
    # TODO
    first = log_Z_1d(theta + h)
    second = log_Z_1d(theta - h )
    drv = (first - second) / (2 * h)
    return drv

def grad_log_Z_expectation(theta):
    """d/dθ log Z using the identity from Ex 1: -E_p[dE/dθ], with the
    expectation computed on the grid X1D (p from Lesson 1's boltzmann on the grid)."""
    logits = -theta * X1D**2 / 2
    plogits = np.exp(logits - np.max(logits))
    p = plogits / np.sum(plogits)
    return -np.sum(p * (X1D**2 / 2))
# ---------------------------------------------------------------------------
# Exercise 3: the energy network
#   An MLP: 2 -> hidden -> hidden -> 1, with SiLU activations.
#   forward(x) takes x of shape (N, 2) and returns energies of shape (N,).
#   (Use a smooth activation like SiLU, not ReLU: Lesson 3 needs dE/dx to be smooth.)
# ---------------------------------------------------------------------------
class EnergyMLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )


    def forward(self, x):
        return self.net(x).squeeze(-1)  # shape (N, 1) -> (N,)


# ---------------------------------------------------------------------------
# Exercise 4: exact log Z and negative log-likelihood on a 2D grid
#   This is only possible because we're in 2D (Lesson 1, Q4).
# ---------------------------------------------------------------------------
def make_grid(lim=4.0, n=200):
    """(Provided.) Cell-centered grid over [-lim, lim]^2.
    Returns points of shape (n*n, 2), the cell side length h, and the 1D axis."""
    h = 2 * lim / n
    axis = torch.linspace(-lim + h / 2, lim - h / 2, n)
    gx, gy = torch.meshgrid(axis, axis, indexing="xy")
    points = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    return points, h, axis


def log_Z_grid(model, grid, h):
    """log Z ≈ log Σ_i exp(-E(x_i)) * h². Use torch.logsumexp. Keep it differentiable."""
    logits = -model(grid)                                   # (40000,)  −E at every grid point
    return torch.logsumexp(logits, dim=0) + 2 * math.log(h) # + log(h²) for the cell area


def nll(model, x, grid, h):
    """Average negative log-likelihood of data x:  mean_i [ E(x_i) ] + log Z."""
    energies = model(x)
    return energies.mean() + log_Z_grid(model, grid, h)

# ---------------------------------------------------------------------------
# Exercise 5: the contrastive form of the gradient
#   From Ex 1:  ∇θ NLL = E_data[∇θ E] - E_model[∇θ E]
#   Write a loss whose GRADIENT is that, using the grid to compute E_model exactly:
#       loss = mean(E(x_data)) - Σ_i p_i * E(grid_i)
#   where p_i = softmax(-E(grid)) is treated as a CONSTANT (detach it).
# ---------------------------------------------------------------------------
def contrastive_loss_exact(model, x, grid):
    logits = model(x)
    return logits.mean() - (torch.softmax(-model(grid), dim=0).detach() * model(grid)).sum()


# ---------------------------------------------------------------------------
# Exercise 6: replace the exact expectation with SAMPLES from the model
#   Real EBMs can't sum over a grid, so they estimate E_model[∇E] with samples.
#   Here we still cheat: we draw exact samples from the grid. (Lesson 3 replaces this.)
# ---------------------------------------------------------------------------
def sample_from_grid(model, grid, h, n):
    """Draw n samples x ~ p(x) = exp(-E(x))/Z:
       1. probs over grid cells = softmax(-E(grid))     (no gradients needed)
       2. pick n cell indices with torch.multinomial(probs, n, replacement=True)
       3. add uniform jitter in [-h/2, h/2] so samples fill the cell
    Returns a tensor of shape (n, 2)."""
    # TODO
    with torch.no_grad():
        probs = torch.softmax(- model(grid), dim=0)
        indices = torch.multinomial(probs, n, replacement=True)
        jitter = (torch.rand(n, 2) - 0.5) * h
        samples = grid[indices] + jitter
        return samples


def contrastive_loss_sampled(model, x_pos, x_neg):
    """mean energy on data (positives) minus mean energy on model samples (negatives)."""
    return model(x_pos).mean() - model(x_neg).mean()


def train(model, steps=2000, batch=256, lr=1e-3, use_negatives=True, log_every=100):
    """Train with the sampled contrastive loss. Returns a list of (step, nll, mean_data_energy)."""
    grid, h, _ = make_grid()
    x_test = sample_data(2000, seed=123)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for step in range(steps + 1):
        x_pos = sample_data(batch)
        loss = contrastive_loss_sampled(model, x_pos, sample_from_grid(model, grid, h, batch)) if use_negatives else model(x_pos).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0:
            with torch.no_grad():
                test_nll = nll(model, x_test, grid, h).item()
                e_data = model(x_test).mean().item()
            history.append((step, test_nll, e_data))
            print(f"step {step:5d}  test NLL {test_nll:8.3f}  mean E(data) {e_data:10.3f}")
    return history


def plot_results(model, history, path):
    """(Provided.) Energy landscape, model density with samples, and the NLL curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, h, axis = make_grid()
    n = len(axis)
    with torch.no_grad():
        e = model(grid)
        logp = -e - log_Z_grid(model, grid, h)
        samples = sample_from_grid(model, grid, h, 1000)
    data = sample_data(1000, seed=0)
    ext = [axis[0].item(), axis[-1].item(), axis[0].item(), axis[-1].item()]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    im = axs[0].imshow(e.reshape(n, n), origin="lower", extent=ext, cmap="viridis")
    axs[0].scatter(data[:, 0], data[:, 1], s=1, c="white", alpha=0.5)
    axs[0].set_title("Energy E(x)  (white = data)")
    fig.colorbar(im, ax=axs[0])

    axs[1].imshow(logp.exp().reshape(n, n), origin="lower", extent=ext, cmap="magma")
    axs[1].scatter(samples[:, 0], samples[:, 1], s=1, c="cyan", alpha=0.5)
    axs[1].set_title("Density p(x)  (cyan = model samples)")

    steps, nlls, _ = zip(*history)
    axs[2].plot(steps, nlls)
    axs[2].set_xlabel("step")
    axs[2].set_title("test NLL (lower is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved {path}")


# ---------------------------------------------------------------------------
# Your written answers
# ---------------------------------------------------------------------------
ANSWERS = """
Q1 (Ex 1): Write out your derivation of  d/dθ log Z = -E_p[dE/dθ], step by step.
A:

Q2 (Ex 5): contrastive_loss_exact has the same GRADIENT as nll, but not the same VALUE.
    Why is that fine for training? Can you use its value to monitor progress?
A:

Q3 (Ex 6): In words: what does the positive term do to the energy landscape, and what
    does the negative term do? When does the gradient become zero?
A:

Q4 (Ex 7): Train with use_negatives=False. What happens to mean E(data) and to the
    NLL? Why is the model useless even though its loss keeps going down?
A:

Q5: In 2D we sampled from a grid. Why can't we do that for 28x28 images, and what
    do we need instead?
A:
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


class _Quadratic(nn.Module):
    """E(x) = |x|^2 / 2 * a  ->  Gaussian with variance 1/a, log Z = log(2π/a)."""
    def __init__(self, a=1.0):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(float(a)))

    def forward(self, x):
        return self.a * (x**2).sum(-1) / 2


def _t2():
    for theta in [0.5, 1.0, 2.0]:
        exact = -1 / (2 * theta)
        fd = grad_log_Z_finite_diff(theta)
        ex = grad_log_Z_expectation(theta)
        assert abs(fd - exact) < 1e-4, f"θ={theta}: finite diff {fd:.6f}, exact {exact:.6f}"
        assert abs(ex - exact) < 1e-4, f"θ={theta}: expectation {ex:.6f}, exact {exact:.6f}"
    assert abs(log_Z_1d(1.0) - 0.5 * math.log(2 * math.pi)) < 1e-4, "log_Z_1d(1) should be log sqrt(2π)"


def _t3():
    m = EnergyMLP()
    out = m(torch.randn(7, 2))
    assert out.shape == (7,), f"expected shape (7,), got {tuple(out.shape)}"
    assert any(isinstance(l, nn.SiLU) for l in m.modules()), "use SiLU activations"
    assert sum(isinstance(l, nn.Linear) for l in m.modules()) == 3, "expected 3 Linear layers"


def _t4():
    grid, h, _ = make_grid()
    q = _Quadratic(1.0)
    lz = log_Z_grid(q, grid, h)
    assert abs(lz.item() - math.log(2 * math.pi)) < 1e-3, f"log Z = {lz.item():.4f}, expected log(2π) = {math.log(2*math.pi):.4f}"
    lz.backward()
    assert q.a.grad is not None, "log_Z_grid must stay differentiable (no .item(), no torch.no_grad)"
    # d/da log Z for a 2D Gaussian with precision a is -1/a
    assert abs(q.a.grad.item() + 1.0) < 5e-3, f"d logZ/da = {q.a.grad.item():.4f}, expected -1"
    x = torch.randn(200_000, 2, generator=torch.Generator().manual_seed(0))
    v = nll(q, x, grid, h).item()
    assert abs(v - (math.log(2 * math.pi) + 1)) < 0.02, f"NLL of N(0,I) data = {v:.4f}, expected ≈ {math.log(2*math.pi)+1:.4f}"


def _t5():
    torch.manual_seed(1)
    grid, h, _ = make_grid(n=100)
    m = EnergyMLP(hidden=32)
    x = sample_data(256, seed=0)
    m.zero_grad(); nll(m, x, grid, h).backward()
    g_nll = [p.grad.clone() for p in m.parameters()]
    m.zero_grad(); contrastive_loss_exact(m, x, grid).backward()
    g_con = [p.grad.clone() for p in m.parameters()]
    for a, b in zip(g_nll, g_con):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), "gradient of contrastive_loss_exact must equal gradient of nll (did you detach p?)"


def _t6():
    torch.manual_seed(2)
    grid, h, _ = make_grid()
    s = sample_from_grid(_Quadratic(1.0), grid, h, 50_000)
    assert s.shape == (50_000, 2), f"expected (50000, 2), got {tuple(s.shape)}"
    assert not s.requires_grad, "samples should carry no gradient"
    assert s.mean(0).abs().max() < 0.03, f"samples of N(0,I) should have mean ≈ 0, got {s.mean(0)}"
    assert (s.var(0) - 1).abs().max() < 0.05, f"samples of N(0,I) should have var ≈ 1, got {s.var(0)}"
    s4 = sample_from_grid(_Quadratic(4.0), grid, h, 50_000)
    assert (s4.var(0) - 0.25).abs().max() < 0.02, f"a=4 should give var ≈ 0.25, got {s4.var(0)}"
    m = _Quadratic(1.0)
    l = contrastive_loss_sampled(m, torch.ones(4, 2), torch.zeros(4, 2))
    assert abs(l.item() - 1.0) < 1e-6, f"E(pos)=1, E(neg)=0 should give loss 1, got {l.item()}"


if __name__ == "__main__":
    _check("Ex 2  1D gradient identity", _t2)
    _check("Ex 3  EnergyMLP", _t3)
    _check("Ex 4  log Z and NLL on the grid", _t4)
    _check("Ex 5  contrastive gradient == NLL gradient", _t5)
    _check("Ex 6  sampling and sampled loss", _t6)

    if "--train" in sys.argv:
        print("\n=== Ex 6: training WITH negatives ===")
        torch.manual_seed(0)
        m = EnergyMLP()
        hist = train(m, steps=2000, use_negatives=True)
        plot_results(m, hist, "moons_with_negatives.png")

        print("\n=== Ex 7: training WITHOUT negatives ===")
        torch.manual_seed(0)
        m = EnergyMLP()
        hist = train(m, steps=300, use_negatives=False, log_every=50)
        plot_results(m, hist, "moons_without_negatives.png")
