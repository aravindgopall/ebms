# Lesson 1: From energy to probability

## The one idea

An energy-based model is a function that scores a configuration `x` with a single number, `E(x)`.

- **Low energy** means likely, good, or compatible.
- **High energy** means unlikely or bad.

That's the whole model. Everything else in the course covers two questions: how to turn energies into probabilities, and how to learn `E` from data.

## Turning energy into probability (Boltzmann distribution)

```
p(x) = exp(-E(x) / T) / Z

Z    = sum over all x of exp(-E(x) / T)      (discrete x)
Z    = ∫ exp(-E(x) / T) dx                   (continuous x)
```

- `exp(-E)` maps energy to a positive weight. Lower energy gives a bigger weight.
- `Z` (the **partition function**) divides by the total weight, so the probabilities sum to 1.
- `T` (the **temperature**) controls how sharp the distribution is. Exercise 2 shows how.

## Three facts to remember

1. **Only energy differences matter.** Add a constant `c` to every energy and `p(x)` stays the same, because `Z` absorbs the change. The absolute value of `E` means nothing.
2. **Temperature trades off sharp against flat.** As `T → 0`, all the probability goes to the lowest-energy state. As `T → ∞`, the distribution becomes uniform.
3. **`Z` is the hard part.** It sums over every possible `x`. For a 28×28 image, that's more configurations than atoms in the universe. Most of this course is about clever ways to avoid computing `Z`.

## Exercises

Open `exercises.py` and fill in every `TODO`. Then run:

```
python3 exercises.py
```

The script checks your answers and prints PASS or FAIL for each exercise. It also asks a few questions to answer in your own words; write those answers in the `ANSWERS` string at the bottom of the file.

Don't look anything up for exercises 1–3. Work them out from the formulas above.
