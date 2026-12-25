# Lesson 2: A neural energy function, and how to train it

In Lesson 1, the energy was a formula we wrote by hand, like `(x² − 1)²`. Now the energy is a neural network `E_θ(x)` with weights `θ`. We want to learn `θ` so that real data gets low energy and everything else gets high energy.

We stay in **2D** (two-moons data) and use `T = 1` throughout, so `p_θ(x) = exp(−E_θ(x)) / Z(θ)`.

## 1. The goal: maximum likelihood

Pick `θ` to make the data as probable as possible, which is the same as minimizing the **negative log-likelihood (NLL)**:

```
−log p_θ(x) = E_θ(x) + log Z(θ)

NLL(θ) = mean over data [ E_θ(x) ]  +  log Z(θ)
```

The two terms pull in opposite directions:
- **`mean E_θ(data)`** wants the energy *low* on the data.
- **`log Z(θ)`** grows when the energy is low *anywhere*. It stops the model from simply lowering the energy everywhere.

## 2. The key identity

To run gradient descent we need `∇θ log Z(θ)`, and it turns out to be:

```
∇θ log Z(θ) = − E_{x ~ p_θ} [ ∇θ E_θ(x) ]
```

In words, the gradient of `log Z` is minus the *average energy gradient over samples from the model*. Plug it in:

```
∇θ NLL = E_{x ~ data}[ ∇θ E_θ(x) ]  −  E_{x ~ model}[ ∇θ E_θ(x) ]
          └──── positive phase ────┘      └──── negative phase ────┘
```

A gradient descent step therefore does two things:
- **Positive phase:** push energy **down** where the data is.
- **Negative phase:** push energy **up** where the model currently puts probability.

Learning stops when the two averages balance, which happens when the model's samples look like the data. **`Z` never has to be computed.** You only need *samples from the model*. That one fact is why EBMs can be trained at all.

### Exercise 1 hints (derive it yourself)
1. Write `log Z(θ) = log ∫ exp(−E_θ(x)) dx`.
2. Take `∂/∂θ` of `log(something)`. The chain rule gives `(1 / something) · ∂(something)/∂θ`.
3. Move `∂/∂θ` inside the integral, and differentiate `exp(−E_θ(x))` with respect to `θ`.
4. Spot `exp(−E_θ(x)) / Z(θ)` inside the integral. What is it?
5. Recognise `∫ p(x) f(x) dx` as an expectation.

## 3. From the identity to code

PyTorch computes gradients of a *loss*. We want a loss whose gradient is the formula above:

```python
loss = model(x_data).mean() - model(x_samples).mean()     # x_samples ~ p_θ, no gradient through them
```

This is the **contrastive loss**. Its *value* is not the NLL, but its *gradient* is the NLL gradient (in expectation). That's all gradient descent needs.

The hard part is getting `x_samples ~ p_θ`. In this lesson we **cheat**: we're in 2D, so we can evaluate `E` on a 200×200 grid and sample grid cells exactly. That only works in low dimensions (Lesson 1, Q4). **Lesson 3** replaces the grid with Langevin dynamics, which only needs `∇x E`.

Because we have the grid, we can also compute the exact NLL to track progress. Real EBMs can't do this either.

## Exercises

Open `exercises.py`, fill in every `TODO`, and run:

```
source ../.venv/bin/activate
python exercises.py            # checks Ex 2–6, takes a few seconds
python exercises.py --train    # also trains (about 1 minute) and saves two plots
```

| Ex | What you do | Checked by |
|----|-------------|------------|
| 1 | Derive `∇θ log Z = −E_p[∇θ E]` on paper | you (ANSWERS Q1) |
| 2 | Check that identity numerically on a 1D Gaussian | checker |
| 3 | Build `EnergyMLP` (2 → 128 → 128 → 1, SiLU) | checker |
| 4 | Exact `log Z` and NLL on the 2D grid | checker |
| 5 | Contrastive loss with an exact expectation, and confirm its gradient equals the NLL gradient | checker |
| 6 | Sample from the grid, write the sampled contrastive loss, finish the training loop | checker + `--train` |
| 7 | Train **without** the negative phase and explain what breaks | you (ANSWERS Q4) |

Work them in order: each one builds on the previous. Before running `--train`, predict what `moons_without_negatives.png` will look like.

## Tips
- `torch.logsumexp` is Lesson 1's stable trick, built in.
- `.detach()` and `torch.no_grad()` both mean "treat this as a constant". The negative samples must not carry gradients.
- Shapes: the model takes `(N, 2)` and returns `(N,)`. Use `.squeeze(-1)`.
