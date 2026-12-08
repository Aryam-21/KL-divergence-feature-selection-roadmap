# KL-divergence-feature-selection-roadmap

---
#  Mathematical understanding
`D_KL(P||Q)` = extra bits wasted when data that follows **P** is compressed with a code built for **Q**.

## 1.1 The idea in one picture: the wrong dictionary
Imagine two languages.
* **P** is the language your data really speaks (the truth).
* **Q** is the language your compression code was designed for (the assumption).

A good code gives **common** symbols **short** codewords and **rare** symbols **long** ones. If the code was designed for Q but the data speaks P, the codewords no longer fit, so messages come out longer than necessary. The **extra length per symbol, on average**, is the KL divergence.

* P = Q → no extra length → **KL = 0**
* The more P and Q disagree → the more length is wasted → **KL is larger**

## 1.2 The formula, read in plain words
`D_KL(P||Q) = Σ P(x) · log [ P(x) / Q(x) ]`

| Piece | What it means |
|---|---|
| `P(x) / Q(x)` | How much more (or less) often this outcome really happens than the model expected |
| `log( … )` | Turns that ratio into surprise: ratio = 1 → 0, ratio > 1 → positive, ratio < 1 → negative |
| `P(x) · …` | Weights each outcome by how often it **really** occurs: common outcomes matter most, rare ones barely count |
| `Σ` | Adds everything up. The total is **never negative** and is **0 only when P = Q** |

Units: `log₂` gives **bits**, natural `ln` gives **nats** (1 nat ≈ 1.44 bits). Rankings are identical either way.

## 1.3 Worked example: four symbols (all numbers checkable by hand)
| Symbol | A | B | C | D |
|---|---|---|---|---|
| **P** (reality) | 1/2 | 1/4 | 1/8 | 1/8 |
| **Q** (assumption) | 1/4 | 1/4 | 1/4 | 1/4 |

* The code built for **Q** gives every symbol **2 bits**, so the average length is **2 bits**.
* The best code for **P** gives A = 1 bit, B = 2, C = 3, D = 3, so the average length is ½·1 + ¼·2 + ⅛·3 + ⅛·3 = **1.75 bits**.
* **Wasted bits = 2 − 1.75 = 0.25 bits**, which is exactly `D_KL(P||Q)`.

The same result from the formula, term by term:
`½·log₂(2) + ¼·log₂(1) + ⅛·log₂(½) + ⅛·log₂(½) = 0.5 + 0 − 0.125 − 0.125 = 0.25 bits` ✔

Notice that single terms can be negative, but the **total is never below 0**.

The three quantities are linked:
**KL = cross-entropy − entropy = 2 − 1.75 = 0.25 bits**
* *Entropy* = best possible average length for P.
* *Cross-entropy* = actual average length when the Q-code is used.

## 1.4 Why KL is not symmetric
`D_KL(P||Q) ≠ D_KL(Q||P)`. Each term is weighted by the **first** distribution and compares it to the second, so swapping the two changes both the weights and the ratio.

**Coin example** (a coin is a 2-outcome distribution; p = chance of heads):

| Pair (p, q) | D(p‖q) | D(q‖p) |
|---|---|---|
| 0.1 vs 0.5 | 0.368 | 0.511 |
| 0.5 vs 0.9 | 0.511 | 0.368 |
| 0.1 vs 0.9 | 1.758 | 1.758 |

The first two rows differ when you swap, so KL is **not symmetric**. (The third row matches only because 0.1 and 0.9 are mirror images, which is a coincidence of that pair, not a rule.)

**Which direction punishes what?**
* `D(P||Q)` is huge when Q says "this almost never happens" but P says it often. If `Q(x) = 0` while `P(x) > 0` the cost is **infinite**.
* `D(Q||P)` punishes the opposite case.

## 1.5 Why KL is not a distance (triangle inequality fails)
A true distance must obey: the direct route is never longer than a detour, `d(A,C) ≤ d(A,B) + d(B,C)`.

Using the three coins:
* Direct: `D(0.1 ‖ 0.9) = 1.758`
* Detour through 0.5: `D(0.1 ‖ 0.5) + D(0.5 ‖ 0.9) = 0.368 + 0.511 = 0.879`

The direct route is about **twice as long** as the detour → the triangle inequality is **violated**.

> **KL is a divergence, not a distance.** It keeps two properties of a distance (never negative, zero only when equal) and loses two (symmetry and the triangle inequality).

## 1.6 Fixing the asymmetry: symmetric KL (Jeffreys divergence)
When comparing **two classes**, neither class is "the truth", so which one we call P is arbitrary. We remove the choice by adding both directions:

**`D_Sym(P, Q) = D_KL(P||Q) + D_KL(Q||P)`**

It is **never negative**, **0 only when P = Q**, and **identical if you swap P and Q**, so the feature ranking can no longer depend on an arbitrary label order. It also sees both a missing tail and an over-sharp peak. It is still not a true distance (the triangle inequality still fails).

## 1.7 Why this matters for feature selection
1. For one feature, build a histogram for Class 0 (**P**) and one for Class 1 (**Q**) on the **same bins**.
2. If the two histograms look alike → the feature cannot tell the classes apart → **score ≈ 0** (useless).
3. If they differ → the feature separates the classes → **large score** (informative).
4. Rank all features by this score and keep the highest.

**Why it can beat a simple mean test:** KL compares the whole **shape** of the distribution (spread, bimodality, skew, tails), not just the average. A feature whose two classes have the same mean but different spread is invisible to a mean test (such as ANOVA) but is caught by KL.

## 1.8 Key takeaways
* KL = **average extra bits wasted** by using the wrong code; **0 when P = Q**, never negative.
* It is **not symmetric** and **not a distance**; the coin example proves both (0.368 vs 0.511; 1.758 vs 0.879).
* **Symmetric KL = both directions added**, so class order cannot change the ranking.
* An **empty bin** in Q where P has mass makes the cost infinite, which is why we later smooth every bin slightly (Stage 3).

> **Say this:** *"KL measures how many extra bits you waste when you describe real data using the wrong model. Swap the roles and the waste changes, so it is not a distance. For two classes I add both directions, so the ranking does not depend on which class I call P."*