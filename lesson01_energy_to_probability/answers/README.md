# Own notes for Lesson 1: From energy to probability

```
E: Energy, p: Probability

Training: learn E
Inference: compute E(x) -> p(x)
```

p(x) = (e^ -E(x)/T ) / Z

Z (partition function) is sum of all (e^ -E(x)/T ), which will be very large for discrete x
Z    = ∫ exp(-E(x) / T) dx                   (continuous x) -- 

---
Since e^-x is a decay curve, which means for -ve values it's high and as it move towards positive the values decrease.

So High E value means -E will be very negative which means e^-E will be very low. To understand this better, you have to visualize and realize a decay curve for E < 0 (low energy) will have high output and vice versa.
---

How T impacts the probability.
- When energy is low then p should be high. 
- This is controlled by T. If T is close to 0 then the lowest of all get's the maximum probability, whereas when T close to infity all the energies get almost the same probability (uniform).

--- 