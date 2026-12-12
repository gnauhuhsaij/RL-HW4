---
title: "Assignment 4 Report: AutoML with a Genetic Algorithm and Bayesian Optimization"
author: "Jiashu Huang"
date: "December 2026"
papersize: letter
geometry: margin=1in
fontsize: 12pt
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \setlength{\parskip}{3pt}
---

# Repository

- **GitHub username:** gnauhuhsaij
- **Repository name:** RL-HW4
- **Link:** <https://github.com/gnauhuhsaij/RL-HW4>

## How to run the code

`automl.py` has the algorithm code (data split, model, training, macro-F1, GA, BO wrapper, synthetic test objective). `hw4_automl.ipynb` runs every experiment, plot and test; its saved outputs are the numbers in this report.

```bash
pip install numpy scipy scikit-learn matplotlib torch bayesian-optimization jupyter
# put train_X.npy, train_y.npy, test_X.npy, test_y.npy in data/
jupyter nbconvert --to notebook --execute --inplace hw4_automl.ipynb
```

If `data/` is empty, `prepare_data()` builds the four files from the Assignment 3 FEMNIST files by keeping labels 0–9 (9,517 training and 1,049 test images). Figures go to `figures/`. Trainings are cached in `results/memo.pkl`, so a second run takes minutes; delete it to recompute (about 35 min on a laptop CPU).

**Setup.** Pixels are inverted (ink = 1) and flattened. The model is a 784-128-10 MLP whose hidden activation is tuned. Training is mini-batch SGD with a fixed learning rate of 0.1. `train_X` is split 80/20 into train/validation, stratified by class (7,614 / 1,903). The test set is used only for the two final test scores. The **black-box objective** $f(B, \text{act})$ is the validation macro-F1 at convergence: we train until validation F1 has not improved by $10^{-4}$ for 10 epochs (at most 300 epochs) and return the best epoch's F1. The training seed is fixed, so $f$ is deterministic and repeated configurations are cached instead of retrained.

# Part 1: Genetic Algorithm

**Encoding.** A chromosome has 12 bits. Ten bits give an integer $v \in [0, 1023]$ mapped to $B = \text{round}(2^{4 + 6v/1023})$, which is log-uniform and covers exactly [16, 1024]. Two bits give the activation (00 ReLU, 01 sigmoid, 10 tanh). The code 11 is invalid and is repaired by resampling those two bits.

**Operators** (no GA library used):

- **Roulette rule.** $P(i) \propto f_i - \min_j f_j + 0.1\,(\max f - \min f)$. This is fitness-proportionate selection on windowed fitness; raw $f_i/\sum f$ is also implemented. Raw F1 scores lie in a narrow band (0.84–0.96), so raw roulette is almost uniform (best/worst odds 1.03 vs 11 with windowing; Test G2).
- **One-point crossover** with probability 0.9, at a cut point uniform in 1..11. Then **bit-flip mutation** with probability 1/12 per bit.
- **Age-based selection** (steady state). Population N = 12; each generation makes 4 children. Everybody ages by 1, the 4 **oldest** die (ties: the less fit dies), and the children enter with age 0. Every individual therefore lives exactly N/4 = 3 generations, regardless of fitness.

We ran 20 generations: 92 fitness calls, of which **53 unique trainings**.

![Average and highest fitness of the population per generation.](figures/ga_fitness.png){width=82%}

The mean fitness rises from 0.916 to 0.955 as the population moves from a median B of 273 to 22 and from 5/12 to 9/12 ReLU. The best curve **drops** at generations 12–13 because the best individual (32, ReLU) died of old age; age-based replacement has no elitism. It recovers at generation 15.

**Selected hyperparameters (best in the last generation): B = 22, ReLU**, chromosome `000100111100`, validation F1 0.9613.

**Final model.** We retrain on train + validation for 57 epochs, the converged epoch count from tuning. No validation data is left for early stopping, so we reuse that count. **Test macro-F1 = 0.9727.**

![Training F1 (on train + validation) vs epoch for the final GA (left) and BO (right) models; dashed: test F1.](figures/final_train.png){width=100%}

## Non-standard plot: GA genealogy

![Every individual of the run. Marker = birth (shape = activation), horizontal bar = lifetime, grey lines = parent→child, colour = fitness. Red circle: selected individual.](figures/ga_genealogy.png){width=100%}

Each bar has the same length (3 generations): this shows age-based selection directly, since fitness does not affect lifespan. The sigmoid and large-B lineages of generation 0 (dark) leave few descendants. From generation 3 on, most children are born below B = 64. Mutation can still jump far: the (716, ReLU) child at generation 9 has parents (71, ReLU) and (32, ReLU); a flip of the two most significant B bits multiplied B by about 22. That child is unfit and dies without offspring. Late tanh/sigmoid children around B = 20 come from mutation of the two activation bits.

## Edge cases (GA)

- **Invalid activation code (11).** It can come from initialization, crossover (01 × 10 with a cut between the two bits) or mutation. It is repaired by rejection resampling, which keeps the three activations equally likely (Test G1).
- **B outside [16, 1024] or non-integer.** This cannot happen: the decoder hits exactly 16 (v = 0) and 1024 (v = 1023), and the objective asserts the range.
- **Optimum on the boundary** (both tuners end near the lower end, B = 22–32). The log encoding gives the [16, 20] region 61 of the 1024 codes. Test T1 moves the optimum to B = 16 and to B = 1024, and the GA reaches both.
- **Flat fitness.** All F1 scores are in a 0.12-wide band, so raw roulette has almost no selection pressure; windowing fixes this (G2, G5). If all fitnesses are equal, the windowed wheel becomes uniform instead of dividing by zero.
- **NaN / diverged fitness** is treated as the worst value in the population. **Selfing** (the same parent drawn twice) is re-drawn up to 10 times.
- **Duplicates.** Children often repeat a configuration; the deterministic objective is cached, so they cost nothing (92 calls → 53 trainings).
- **Losing the best to age.** This happened 8 times in the run. The assignment asks for the best of the *last* generation, which we report; it happened to equal the best ever.

## Tests (GA)

All tests are in the notebook and print their numbers.

- **G1. Encoding.** Decoding all 1024 codes gives min 16, max 1024, monotone, 582 distinct B, corr(code, log2 B) = 0.99999. For 30,000 random repaired chromosomes the activation counts are 9,991 / 9,874 / 10,135 ($\chi^2$ p = 0.18), with no invalid codes left.
- **G2. Roulette.** For fitness (0.95, 0.96, 0.97, 0.98, NaN) we spun 200k times. Empirical frequencies match theory within 0.0017 for both raw and windowed fitness ($\chi^2$ p = 0.36 / 0.73). Equal fitnesses and all-zero fitnesses give uniform selection; a population of one always returns index 0.
- **G3. Crossover.** On 20,000 random pairs, child 1 = p1[:c] + p2[c:] and child 2 the complement, every gene is conserved (c1 + c2 = p1 + p2 elementwise), the cut is uniform on 1..11 ($\chi^2$ p = 0.29), and identical parents give clones.
- **G4. Age invariants** (real run). The population size is always 12, exactly 4 deaths happen per generation, the maximum age is 2, and all 68 individuals born after generation 0 live exactly 3 generations.
- **G5. Selection pressure is what drives the search** (synthetic objective, 100 seeds). With windowed roulette the population's mean true fitness goes 0.846 → 0.906. With raw roulette it reaches 0.864, and with uniform selection (no fitness information) 0.851. Window vs uniform: paired t-test p = $2 \times 10^{-21}$. A GA whose selection were broken would score like the uniform variant.

# Part 2: Bayesian Optimization

We used the `bayesian-optimization` package (v3.4) with a GP surrogate, its default acquisition function, 5 random initial points and 20 guided iterations. The search space is $\log_2 B \in [4, 10]$ (continuous, $B = \text{round}(2^x)$) plus the activation as a categorical parameter. Searching in $\log_2 B$ matches the GA encoding and the scale on which F1 changes smoothly. **Progress output** (iterations 1–5 are random):

```
| iter | target  | logB  | act     |   | iter | target  | logB  | act     |
|  1   | 0.89251 | 7.293 | sigmoid |   | 14   | 0.95744 | 5.280 | relu    |
|  2   | 0.88587 | 9.066 | sigmoid |   | 15   | 0.94610 | 6.696 | relu    |
|  3   | 0.90813 | 7.741 | tanh    |   | 16   | 0.91627 | 10.00 | relu    |
|  4   | 0.94682 | 6.626 | tanh    |   | 17   | 0.93777 | 4.529 | sigmoid |
|  5   | 0.95905 | 4.340 | relu    |   | 18   | 0.89814 | 5.921 | sigmoid |
|  6   | 0.95319 | 4.767 | tanh    |   | 19   | 0.89555 | 10.00 | tanh    |
|  7   | 0.95492 | 4.000 | sigmoid |   | 20   | 0.94507 | 7.919 | relu    |
|  8   | 0.95741 | 5.680 | relu    |   | 21   | 0.91797 | 8.727 | relu    |
|  9   | 0.94951 | 5.163 | sigmoid |   | 22   | 0.94503 | 7.337 | relu    |
| 10   | 0.95162 | 5.678 | tanh    |   | 23   | 0.95316 | 6.127 | relu    |
| 11   | 0.95548 | 4.000 | tanh    |   | 24   | 0.94735 | 6.149 | tanh    |
| 12   | 0.96072 | 5.002 | relu    |   | 25   | 0.94878 | 5.205 | tanh    |
| 13   | 0.95966 | 4.000 | relu    |   |      |         |       |         |
```

**Final hyperparameters: $\log_2 B$ = 5.0017 → B = 32, ReLU**, validation F1 0.9607, found at iteration 12. All 25 probes are distinct configurations (25 trainings). **Final model:** retrained on train + validation for 84 epochs. **Test macro-F1 = 0.9710** (Figure 2, right).

## Non-standard plot: what the surrogate believes

![GP posterior mean ±2 sd for each activation after 25 probes. Numbers give the probe order; orange = random initial points.](figures/bo_surrogate.png){width=100%}

Where BO probed densely (ReLU and tanh at small B), the uncertainty band collapses onto the observed points. Where it decided not to look (sigmoid and tanh above B $\approx$ 128), the band stays wide, so the surrogate's mean there is only a guess. This is the intended behaviour of the acquisition: it spends evaluations only to rank the *top* region and leaves the hopeless region unresolved.

## Edge cases (BO)

- **Integer and categorical parameters in a continuous GP.** B is optimized as a continuous $\log_2 B$ and rounded inside the objective, which creates flat steps. The activation uses the package's categorical (one-hot) support. The endpoints map exactly: $\log_2 B$ = 4 → 16 and 10 → 1024 (T3).
- **Proposals on the boundary.** BO probed $\log_2 B$ = 4.0 three times and 10.0 twice. The optimum is close to the lower bound, and the boundary (B = 16) is itself a valid choice.
- **Duplicate configurations after rounding.** Different x can round to the same B. They would be served from the cache; in the real run none occurred (25/25 unique).
- **Noisy objective.** Training is stochastic. We fix the seed, so $f$ is deterministic and repeated configurations can be cached. The cost is that $f$ measures one seed, so gaps of a few thousandths between the top configurations should not be over-read.
- **Divergence.** A diverged run (NaN loss) stops and returns F1 = 0 instead of crashing. A run with lr = 50 collapses to a constant prediction and scores 0.021 (the score of always predicting one class), so it is simply ranked last (R3).

## Tests (shared by GA and BO)

- **T1. Move the optimum; both methods must follow.** We use a synthetic objective with the same shape and noise level as the real one, $f = \text{base}[\text{act}] - 0.03(\log_2 B - c)^2 + \mathcal N(0, 0.002^2)$, with a known optimum (5 seeds each, mean gap to the optimum, right activation found):

  | true optimum  | GA last-gen gap | GA right act | BO gap | BO right act |
  | ------------- | --------------- | ------------ | ------ | ------------ |
  | B = 91, ReLU  | 0.0040          | 5/5          | 0.0005 | 5/5          |
  | B = 16, ReLU  | 0.0051          | 4/5          | 0.0005 | 5/5          |
  | B = 1024, ReLU | 0.0062         | 5/5          | 0.0001 | 5/5          |
  | B = 362, sigmoid | 0.0061       | 3/5          | 0.0003 | 5/5          |

  Both track an interior optimum, both boundaries and a change of best activation. The GA misses the activation in 3 of 20 cases, where the activation bonus (0.01) is close to the noise.
- **T2. Determinism.** The same seed gives bit-identical GA populations and identical BO probe sequences.
- **R1. Shuffled labels → chance.** With the train and validation labels permuted, the objective gives 0.108 (64, ReLU) and 0.097 (16, tanh), about 1/10. This shows the fitness measures learning, not some artifact of the pipeline.
- **R2. The test set never reaches tuning.** Removing `xte, yte` from the data, or replacing `xte` with random noise, gives a bit-identical objective (0.918959 at B = 256, ReLU).
- **R3. Change the problem, predict the change.** If the small-B advantage really comes from the number of updates, scaling lr $\propto$ √B should remove most of it. It does: B = 1024 goes from 0.916 to 0.947 and B = 256 from 0.919 to 0.945, while B = 16 is unchanged (lr is the same). B = 64 with lr 0.2 now ties the best (0.9607).

# Comparison of GA and BO

| method        | chosen B, act | val F1 | test F1 | trainings | best found at |
| ------------- | ------------- | ------ | ------- | --------- | ------------- |
| GA            | 22, ReLU      | 0.9613 | 0.9727  | 53        | training 42   |
| BO            | 32, ReLU      | 0.9607 | 0.9710  | 25        | training 12   |

Both methods choose **ReLU with a small batch (22 vs 32)**. The difference of 0.0006 in validation F1 and 0.0017 in test F1 (about 2 test images) is negligible, so the two answers are practically equivalent. On the synthetic benchmark (Test B: 100 seeds for GA and random search, 30 for BO) with a known optimum, the fraction of runs within 0.003 of the optimum after 10 / 20 / 40 evaluations is: BO 77 / 97 / 97%, GA 26 / 55 / 79%, random search 25 / 45 / 73%. Test F1 is higher than validation F1 for both, because the final model trains on 25% more data and the 1,049-image test set is small (±0.005).

**GA.** *Pros:* needs no model of the objective; handles discrete and categorical genes natively; parallel by population; robust to noise and non-smoothness; cheap overhead. The population also shows *which regions* are good (Figure 3). *Cons:* sample-hungry (twice BO's budget here, and barely better than random search for the first 20 evaluations on a 2-D problem); many hyperparameters of its own (N, $\lambda$, $p_c$, $p_m$, fitness scaling, which matter a lot: G5); and without elitism, age-based replacement can lose the best individual.

**BO.** *Pros:* very sample-efficient when each evaluation is expensive (about 20 s of training here); uses every past result; gives an uncertainty estimate (Figure 4). *Cons:* integer and categorical parameters are awkward in a GP (rounding, experimental API); sequential by default; the GP cost grows cubically with the number of points; and the surrogate is only trustworthy where it has sampled.

For this low-dimensional, expensive problem BO is the better choice. A GA becomes attractive when the search space is large and mixed and many evaluations can run in parallel.

# With 3 more months

- **Average out noise.** Repeat each fitness evaluation over 3–5 seeds (or let BO model the noise) and report confidence intervals for the chosen configuration. The top configurations are within a few thousandths of each other.
- **Tune the learning rate jointly.** R3 shows the B ranking depends on lr. A joint (B, lr, activation) search, or a fixed lr–B scaling rule, would show whether "small B wins" is real or an artifact of a fixed lr.
- **Run each method over many seeds on the real objective.** A 20-seed study of GA and BO, using a precomputed grid as a lookup table, would give the distribution of chosen configurations and of the cost to reach them.
- **Compare stronger baselines and variants.** Elitist GA, tournament selection, Hyperband / BOHB and TPE, at a matched training budget.
- **Check robustness of the choice.** Use k-fold cross-validation instead of one 80/20 split, and test whether the chosen hyperparameters transfer to other architectures (CNN) and to the full 62-class FEMNIST.
