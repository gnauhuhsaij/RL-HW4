# Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

Jiashu Huang, December 2026. The full write-up with figures is in `report.pdf` (9 pages, Letter, 12 pt, 1-inch margins).

- **GitHub username:** gnauhuhsaij
- **Repository name:** RL-HW4
- **Link:** <https://github.com/gnauhuhsaij/RL-HW4>

This tunes the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {relu, sigmoid, tanh} of a 784-128-10 MLP. The MLP is trained with SGD (lr 0.1) on the digits subset of FEMNIST, and the goal is to maximize validation macro-F1. The 80/20 train/validation split is stratified. The test set is used only for the final scores.

| method       | chosen B, activation | val F1 | test F1 | trainings |
| ------------ | -------------------- | ------ | ------- | --------- |
| GA           | 22, ReLU             | 0.9613 | 0.9727  | 53        |
| BO           | 32, ReLU             | 0.9607 | 0.9710  | 25        |

## How to run

```bash
pip install numpy scipy scikit-learn matplotlib torch bayesian-optimization jupyter
# put train_X.npy, train_y.npy, test_X.npy, test_y.npy in data/
jupyter nbconvert --to notebook --execute --inplace hw4_automl.ipynb
```

If `data/` is empty, `automl.prepare_data()` builds the four files from the Assignment 3 data (`../RL-HW3/data/Assignment3-data`) by keeping labels 0–9. Trainings are memoized in `results/memo.pkl`; delete it to recompute everything (about 35 min on a laptop CPU). All figures are written to `figures/`.

## Files

| File                | Contents                                                                                              |
| ------------------- | ----------------------------------------------------------------------------------------------------- |
| `automl.py`         | Data split, MLP, `train` (early-stopped SGD), `macro_f1`, `Objective`, GA (encoding, `roulette`, `one_point_crossover`, `mutate`, age-based `genetic_algorithm`), `bayes_opt` wrapper, `Synthetic` test objective, `random_search`, `final_fit` |
| `hw4_automl.ipynb`  | Every experiment, plot and test, with saved outputs                                                   |
| `figures/`          | All figures in the report                                                                             |
| `report.md` / `.pdf`| The report (`pandoc report.md -o report.pdf --pdf-engine=xelatex`)                                   |

## Validation tests (all in the notebook, each prints its evidence)

| Test | What it does | How it validates |
| ---- | ------------ | ---------------- |
| G1 | Decode all 1,024 B codes; repair 30k random chromosomes | Range exactly [16, 1024], monotone, log-uniform; activations uniform (χ² p = 0.18) |
| G2 | 200k roulette spins, raw and windowed | Frequencies match theory within 0.002; equal/zero/single-individual edge cases |
| G3 | 20k random crossovers | Genes conserved, cut uniform on 1..11 |
| G4 | Invariants of the real GA run | Population size 12, 4 deaths/gen, every individual lives exactly 3 generations |
| G5 | Selection ablation: window vs raw vs uniform, 100 seeds | Population fitness rises only when selection uses fitness (p = 2e-21) |
| T1 | Move the known optimum (interior, B = 16, B = 1024, best activation = sigmoid) | GA and BO follow it |
| T2 | Same seed twice | Identical GA populations and BO probe sequences |
| T3 | BO boundaries and duplicates | log2 B = 4 → 16, 10 → 1024; duplicate probes counted |
| R1 | Shuffle the labels | F1 falls to chance (about 0.10) |
| R2 | Remove the test set / replace it with noise | Objective is bit-identical, so the test set is never used in tuning |
| R3 | Scale lr with √B; force divergence (lr = 50) | The small-B advantage mostly disappears, as predicted; divergence ranks last without crashing |
| Benchmark | GA vs BO vs random on a synthetic objective with a known optimum | BO 97% / GA 55% / random 45% within 0.003 of the optimum after 20 evaluations |
