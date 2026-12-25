# DevLog-003: Capacity theory

| | |
|---|---|
| Date | 2026-12-24 |
| Status | theory, numerical checks and figures done |
| Code | `scripts/theory_*.py` (numpy, CPU, own forward model and adjoint) |
| Data | `outputs/theory/*.jsonl`, `summary.json`, `closed.json`, figures `corr_vs_load.png`, `measured_vs_predicted.png`, `angle.png` |

## Result
For K pictures with nothing in common, each with S samples, in L plates of P x P pixels:

- load = K S / (L P^2 pi/4)
- q = (light random plates would put in the window) / (light the picture asks for) = s_L / eta
- a = mean(sqrt t) / sqrt(mean t) of the target t (0.62 for the random shapes, 0.50 for the letters)

**error = max(0, sqrt(1 + q - a sqrt(pi q)) - sqrt(2 q / (pi load)))^2**

The error is the squared amplitude misfit divided by the squared target amplitude, with one wall sample per lambda/D. Pictures judged between those samples (two samples per lambda/D, as in the capacity study) use the same model solved numerically for a single picture (`theory_ball.py`). No plate is designed to make a prediction, and no constant is fitted.

In words: each picture starts as speckle carrying the full beam. The plates can redirect a share L / (2K) of the beam energy for each picture. The error is what remains after that share is spent as well as possible.

So load alone is not enough. Quality depends on load and on q. L, P, K and S enter only through these two numbers, which is why two and three plates share a curve at fixed eta and window. The plate count also enters weakly through s_L.

## Derivation
1. **Unknowns.** L P^2 pi/4 real phases. Wall samples one lambda/D apart: K S real numbers.
2. **Speckle.** Write picture k as E_k = sqrt(s) (g_k - z_k), with g_k the wall field of random plates and z_k the change made by choosing the phases. This is an ansatz.
3. **Budget.** Treat the N = L P^2 pi/4 phases as N real linear knobs of fixed total power that act on Gaussian random fields. The set of reachable z is then a ball of energy L/(2K) per picture, in units of the beam. The 2 counts the two quadratures of the field.
4. **Free phase.** Only amplitude is prescribed, so the target takes the phase of the speckle. The mean squared distance per sample falls from 1 + 1/q to 1 + 1/q - a sqrt(pi/q), in units of the speckle. The term sqrt(pi)/2 is the mean modulus of a unit complex Gaussian.
5. **Subtract.** Distance minus ball radius, squared, divided by the target power, gives the formula.

**Second derivation of steps 3 and 5.** For linear knobs the problem is min |A v - s| on the sphere |v|^2 = d, with m real equations. The Gaussian comparison inequality gives (sqrt(m(1+rho)) - sqrt(d))^2 / (m rho), where rho is the target power per equation in speckle units. For rho = 0 this is the lower Marchenko-Pastur edge. Solving the same problem exactly by singular values (d = 400, 3 trials, 21 cases, `theory_sphere.py`) agrees to 0.05 or better in every case. This checks the linear step. It does not prove that phase plates act as linear knobs.

**Speckle share s_L.** The product of two pixelated plates turned against each other is rougher than one plate, so it scatters more light out of the window. Relative to one plate, on the grid used here (64 px): 0.58 for two plates and 0.42 for three. On a grid twice as fine: 0.52 and 0.32 (`theory_share.py`).

## Status of each claim
| Claim | Status |
|---|---|
| With K S above L P^2 pi/4, generic pictures cannot be exact at the sample points | Proven (a smooth map from fewer to more dimensions has an image of measure zero; the overall brightness adds one unknown) |
| Error formula for linear knobs of fixed power and a Gaussian system | Lower bound for real systems by the comparison inequality; confirmed by exact linear algebra |
| Phase plates act like linear knobs with budget L/2 | Heuristic. Budgets inferred from designs: 0.43 to 0.56 for one free plate, 0.97 to 1.35 for two, 1.55 to 1.73 for three (random shapes with unrelated beams, load 0.7 to 11.4) |
| Budget can never exceed the squared Gaussian width e_L^2 = 0.785, 2.9, 5.2 for L = 1, 2, 3 | Exact argument only for real Gaussian systems; the fields here are complex, so heuristic. e_1 is exact, e_2 and e_3 are the best values found numerically |
| Two samples per lambda/D leave an error floor | Observed in the one-picture model: 0.013 for the letters, 0.044 for the random shapes |

## Comparison with designs
Small designs: 64 px plates, 24 x 24 window, eta 0.05 unless stated, same optimizer schedule as the main code, scored on the design grid. This has the same geometry ratio as 128 px with a 48 x 48 window. "Correlation error" is designed minus predicted.

| Set | Points | Load | Mean abs. correlation error | Largest | Designed / predicted error |
|---|---|---|---|---|---|
| Random shapes, 1 to 3 free plates | 29 | 0.18 to 11.4 | 0.016 | 0.076 | 0.82 to 1.18 |
| Random shapes, other eta (0.005 to 0.4) and 128 px | 16 | 0.09 to 5.7 | 0.034 | 0.145 | 0.20 to 1.09 |
| Letters, one free plate | 20 | 0.18 to 22.9 | 0.010 | 0.032 | 0.95 to 1.44 |
| Letters, 2 or 3 free plates, load up to 0.75 | 24 | 0.09 to 0.71 | 0.006 | 0.056 | 0.30 to 1.41 |
| Letters, 2 or 3 free plates, load above 0.75 | 17 | 0.95 to 11.4 | 0.108 | 0.335 | 0.39 to 0.61 |

Closed formula at one sample per lambda/D (5 points, random shapes): mean absolute difference 0.015 in error, largest 0.042.

## Where it breaks
1. **The letter pictures are not unrelated.** Every test picture has two letters in the same two places. The mean picture alone correlates 0.71 with each of them, so a still image scores 0.71. At load 11.4 the design has an amplitude error of 0.337, against 0.343 for the best still picture. The first data (0.94, 0.87, 0.82 at load 1.4, 2.9, 5.7) lie above the prediction for unrelated pictures (0.89, 0.76, 0.59) for this reason. Two controls confirm it: giving each picture its own random incident beam brings the letters down to 0.90, 0.78, 0.63, and random shapes with no common part follow the theory. **Overload results on letters should be reported after subtracting the mean picture.**
2. **Load is not universal.**
   - Freezing one of two plates at random: at equal load 2.86 the letters give 0.75 instead of 0.88.
   - At load 0.36 with 128 px plates, raising eta from 0.05 to 0.2 raises the error from 0.058 to 0.155.
3. **Very little light in an overloaded stack** (eta 0.0125 or less at load 5.7): the designs do better than predicted, 0.33 against 0.18 at worst. All pictures share one window, so the plates can darken it for all of them at once. The model treats the K speckle fields as unrelated and misses this.
4. **Much light at light or moderate load** (eta 0.2 to 0.4, load 0.36 to 1.4): the error is overestimated by up to a factor of 1.9 (0.155 against 0.288 at 128 px). Aligning many phases to one strong demand is cheaper than the linear count says, so the budget rises towards e_L^2.

## How small a turn gives a new picture
Let m be the motion at the rim in pixels: m = turn x P / 2.

- **Random plates, theory.** After a turn, the field correlation is the overlap of each pixel with its shifted self, averaged over the disc. Over the whole wall it starts as 1 - 8m/(3 pi) and ends as 1/(pi m^2). The light in a low-angle window decorrelates more slowly, because thin slivers at the pixel edges scatter to wide angles; `gamma_window` includes this. Intensity correlation is its square, assuming Gaussian speckle.
- **Check.** 64 px at 8 samples per pixel and 128 px at 4: theory and simulation of the window field differ by at most 0.016. The intensity correlation falls to one half at m = 0.69 (64 px) and 0.72 (128 px).
- **Number of independent speckle fields in one full turn.** pi P / (integral of the squared correlation) = 1.99 P at 64 px and 1.90 P at 128 px.
- **Designed plates.** Four letter pictures one step apart, light load, scored on a grid four times finer than the design grid. After removing the mean picture, the correlation is 0.71 at m = 0.5, 0.90 at m = 1, 0.94 at m = 1.5 and 0.96 at m = 6 (eta 0.05).
- **Practical limit.** One pixel of motion at the rim: a turn of 2/P, so at most about pi P pictures per turn for two plates (about 1600 at 512 px). This is an observed threshold, not a theorem.
- **Which limit bites.** Load 1 allows pi P^2 / (2 S) pictures. That is below pi P whenever S is above P/2, so for any real picture the load limit comes first.
- **Proven, but loose.** With plates in contact, the light that can change is at most 4 times the swept area share. Two pictures with non-overlapping fields of power eta need m of at least 0.59 eta. So decorrelation of random plates is not a hard limit, and designs at m = 0.2 already differ measurably (0.52).

## Notes on honesty
- The budget L/2 and the width e_L^2 were both computed as candidates before comparing. L/2 was chosen because the data favour it.
- The speckle share s_L was added after a first version, using the one-plate value, failed on overloaded stacks. It is computed, not fitted. The other-eta, 128 px random-shape and one-sample random-shape runs were made after that change.
- The designs are local optima. Five times more iterations lowered the error by 5 to 25 percent in the cases tried, so agreement within about 15 percent is partly a statement about this optimizer. The true optimum is lower than the designs.
- Scoring here is on the design grid, except for the turning study. A first turning study without grid dithering gave 0.65 at m = 0.01; that was a learned pixel staircase and was discarded.
- Letters use one macOS system font; the exact pictures depend on it.

## Reproduce
`uv run python scripts/theory_width.py`, `theory_share.py`, `theory_static.py`, `theory_sphere.py`, `theory_sweep.py <part>` (each part up to about 3 minutes), `theory_predict.py`, `theory_closed.py`, `theory_angle.py corr`, `theory_angle.py design 64 0.05,0.2`, `theory_budget.py`, `theory_plot.py`.

Addition 22:43: at fixed window and light the formula overestimates the error of large plates. At load 0.72, measured 0.972 / 0.965 / 0.933 against predicted 0.966 / 0.914 / 0.855 for 128 / 256 / 512 pixels (`paper/data/capacity_theory.jsonl`).
