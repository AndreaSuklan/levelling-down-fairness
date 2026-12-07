# Levelling down in fairness methods: Friedler et al. under min-fairness, and beyond two groups

Fairness-enhancing algorithms can make groups more equal by lowering the better-off groups instead of raising the worst-off one. This project measures how often that happens, using **min-fairness**: the true positive rate (TPR, the share of truly qualified people a model accepts) of the worst-off group.

- **Part A** reproduces the comparative study of Friedler et al. (2019) on Adult, COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) and German credit, then re-assesses 11 fairness methods (14 variants) and Friedler et al.'s published runs under min-fairness.
- **Part B** repeats every experiment with the real three or more groups of each protected attribute instead of a binary split.

## Main findings

1. Levelling down is common. With two groups the worst-off group's TPR fell in 37% of individual runs, and 11 of 42 method × dataset results are pure levelling down, against 14 pure levelling up.
2. Friedler et al.'s published runs, re-scored under min-fairness, show the same pattern on a smaller scale: 2 levelling down and 10 levelling up out of 24.
3. The reproduction holds: the baseline matches Friedler et al.'s within 1.4 percentage points (pp) of accuracy on every dataset.
4. The largest "levelling up" results in both studies often come from accepting almost everyone, so the false positive rate (FPR) rises sharply.
5. With the real groups, levelling up becomes rarer (from 14 to 8 of 42) and levelling down more frequent (from 11 to 14). Methods that accept only a binary attribute are a main cause.

## Definitions

**Levelling down** means reaching equality between groups by making better-off groups worse off without making the worst-off group better off (Mittelstadt, Wachter and Russell, 2023). Ratio and difference metrics reward it, because a smaller gap counts as fairer even when nobody gains.

**Min-fairness** scores a classifier by the TPR of its worst-off group:

```
min-fairness = min over groups g of TPR_g,   TPR_g = P(prediction = 1 | label = 1, group = g)
```

**Labels.** Every method is compared with a logistic regression (LR) baseline on the same 10 random train/test splits. For each group, the mean change in TPR gets a 95% confidence interval (CI, a t-interval over the 10 paired splits). A group is significantly worse or better when its interval excludes zero.

| Label | Rule |
| --- | --- |
| Levelling down | at least one group significantly worse, none significantly better |
| Levelling up | at least one group significantly better, none significantly worse |
| Mixed | some groups significantly better and some significantly worse |
| No significant change | no group moves significantly |

A separate min-fairness verdict says whether the change in min TPR is significantly negative, positive or neither. An **FPR flag** marks results where the highest group FPR rises by more than 10 pp: there a TPR gain comes partly from accepting more people.

## Data and setup

Raw files, filters and feature lists follow Friedler et al. and are downloaded from [their repository](https://github.com/algofairness/fairness-comparison) on the first run. Each dataset's sensitive attributes are removed from the features: race and sex for Adult and COMPAS, age and sex for German.

| Dataset | Rows | Favourable label (share) | 2 groups | 3+ groups |
| --- | --- | --- | --- | --- |
| Adult (income) | 30,162 | income > 50K (24.9%) | race: White vs non-white | 5: White, Black, Asian-Pac-Islander, Amer-Indian-Eskimo, Other |
| COMPAS (recidivism) | 6,172 | no recidivism within 2 years (54.5%) | race: Caucasian vs non-Caucasian | 4: African-American, Caucasian, Hispanic, Other (Asian n = 31 and Native American n = 11 merged in) |
| German credit | 1,000 | good credit (70.0%) | age: ≥ 25 vs < 25 | 4 age bands: < 25, 25–35, 36–50, > 50 |

- 10 random splits, 2/3 train and 1/3 test, stratified by group × label so that small groups appear in every test set.
- Baseline: LR on standardised features.
- Recorded per group: TPR, FPR, selection rate and accuracy.
- No hyperparameter tuning: library defaults or the values in `methods.py`.

## Methods

Libraries: [Fairlearn](https://github.com/fairlearn/fairlearn) and [AI Fairness 360](https://github.com/Trusted-AI/AIF360) (AIF360). Methods that accept only a binary attribute get "the group with the highest favourable rate in training vs everyone else" (one vs rest) when there are 3+ groups.

| Method | Paper | Stage | Implementation | 3+ groups |
| --- | --- | --- | --- | --- |
| Group-specific thresholds (equal opportunity; demographic parity) | Hardt et al. 2016 | post | Fairlearn `ThresholdOptimizer` | natively |
| Disparate impact remover | Feldman et al. 2015 | pre | **custom** (AIF360's version needs a package that no longer builds); numeric features only | median across groups |
| Proxy removal | Aequitas-style baseline | pre | **custom**: drops features with \|correlation\| ≥ 0.1 with any group | yes |
| Learning fair representations (LFR) | Zemel et al. 2013 | pre | AIF360 `LFR` with a 3-line SciPy compatibility patch | one vs rest |
| Exponentiated gradient (equal opportunity; demographic parity) | Agarwal et al. 2018 | in | Fairlearn | natively |
| Grid search reduction (equal opportunity) | Agarwal et al. 2018 | in | Fairlearn `GridSearch` | runs; the grid gets sparse |
| Adversarial debiasing | Zhang et al. 2018 | in | Fairlearn `AdversarialFairnessClassifier` (PyTorch) | softmax adversary |
| Prejudice remover (η = 1) | Kamishima et al. 2012 | in | AIF360 `PrejudiceRemover` | one vs rest |
| Meta-algorithm (statistical rate) | Celis et al. 2019 | in | AIF360 `celisMeta` core called directly (the wrapper fails to fit) | one vs rest |
| GerryFair (false-negative-rate audit, γ = 0.05 and 0.01) | Kearns et al. 2018 | in | AIF360 | one-hot protected columns |
| Decoupled classifiers | Dwork et al. 2018 | in | **custom**, simplified: one LR per group, no joint threshold search | yes |

Friedler et al.'s other two methods (Calders, Zafar) have no maintained implementation; they are covered through Friedler et al.'s published runs.

## Part A: Friedler et al. under min-fairness (2 groups)

### Reproduction

| Dataset | Accuracy (Friedler / here) | Min TPR (Friedler / here) |
| --- | --- | --- |
| Adult | 0.848 / 0.847 | 0.564 / 0.565 |
| COMPAS | 0.676 / 0.663 | 0.736 / 0.735 |
| German | 0.754 / 0.740 | 0.768 / 0.749 |

Remaining differences: standardised features, stratified splits, and LR as the only base classifier. Friedler et al. treat "recidivism" as the positive class for COMPAS, so their per-group true negative rate (TNR) is used as TPR.

### Friedler et al.'s published runs

Each fairness method is compared with its own unconstrained classifier on the same split, without re-running anything. Of 24 method × dataset results, 10 are levelling up, 2 levelling down, 5 mixed and 7 show no significant change. The levelling-down cases are Feldman + support vector machine (SVM) on Adult (min TPR −13.1 pp, both groups worse) and Zafar's accuracy-constrained version on COMPAS (−64 pp). The largest gains are false wins: Kamishima on German predicts every applicant as good credit (highest group FPR +43 pp), and Calders on COMPAS beats a naive Bayes baseline that predicts almost everyone as a reoffender.

![Friedler et al.'s runs re-scored under min-fairness](results/fig_friedler_levelling.png)

### How often levelling down vs levelling up

| | Reproduction (42 results) | Friedler et al.'s runs (24 results) |
| --- | --- | --- |
| Levelling down | 11 | 2 |
| Levelling up | 14 | 10 |
| Mixed | 10 | 5 |
| No significant change | 7 | 7 |
| Min TPR significantly worse / better | 9 / 17 | 3 / 9 |
| Individual runs where min TPR fell | 37% | 30% |
| Results with the FPR flag | 4 | 4 |

1. **Parity metrics can hide levelling down.** On COMPAS, thresholds for demographic parity improve the TPR ratio by 0.035 only because Caucasian TPR falls by 12.4 pp; min TPR falls by 4 pp. In 9 of all 84 results the TPR ratio improves while min TPR falls.
2. **One hyperparameter can cause extreme levelling down.** GerryFair with γ = 0.01 on German: min TPR −48 pp, accuracy −20 pp, because almost nobody is accepted.
3. **Big gains need a second look.** LFR on German and COMPAS, Celis on Adult and proxy removal on German raise min TPR by 11 to 25 pp, but the highest group FPR rises by 14 to 40 pp.

### Accuracy vs min-fairness

Most methods sit close to the baseline. Of the 10 results that lose more than 8 pp of accuracy, 6 also lower min TPR (GerryFair γ = 0.01, LFR on Adult, grid search on Adult with 5 groups) and 4 raise it only by accepting many more people (LFR on COMPAS, Celis on Adult). Under min-fairness the tradeoff is not one-directional: a method can lose on both axes.

![Accuracy vs min TPR](results/fig_tradeoff.png)

### Side by side with Friedler et al.

| Dataset | Method | Accuracy (F / R) | Min TPR (F / R) | Change in min TPR, pp (F / R) | Label (F / R) |
| --- | --- | --- | --- | --- | --- |
| Adult | Feldman repair + LR | 0.848 / 0.848 | 0.592 / 0.584 | +2.7 / +1.8 | up / mixed |
| Adult | Prejudice remover | 0.849 / 0.847 | 0.554 / 0.554 | −1.1 / −1.1 | none / none |
| COMPAS | Feldman repair + LR | 0.672 / 0.659 | 0.783 / 0.746 | +4.7 / +1.2 | mixed / mixed |
| COMPAS | Prejudice remover | 0.674 / 0.664 | 0.722 / 0.723 | −1.5 / −1.1 | mixed / none |
| German | Feldman repair + LR | 0.754 / 0.743 | 0.768 / 0.690 | +0.1 / −5.9 | up / mixed |
| German | Prejudice remover | 0.704 / 0.741 | 1.000 / 0.683 | +23.2 / −6.6 | up / none |

F = Friedler et al.'s published runs, R = this reproduction. On Adult and COMPAS both studies find the same direction for both methods. German (about 50 under-25s per test set) differs: Friedler et al.'s prejudice remover predicts every applicant as good credit, and the disparate impact remover here is a custom implementation that repairs numeric features only.

## Part B: 3+ groups

| 42 results each | 2 groups | 3+ groups |
| --- | --- | --- |
| Levelling down | 11 | 14 |
| Levelling up | 14 | 8 |
| Mixed | 10 | 16 |
| No significant change | 7 | 4 |
| Min TPR significantly worse / better | 9 / 17 | 10 / 15 |
| Individual runs where min TPR fell | 37% | 35% |
| Mean accuracy change | −1.9 pp | −2.7 pp |

Friedler et al.'s runs of Feldman's repair with the multi-valued race attribute agree: 4 of 8 results are levelling down and 2 levelling up, against 1 and 3 for the same 8 with two groups.

- **The same method changes sign.** Exponentiated gradient (demographic parity) on Adult raises non-white TPR by 5.8 pp with 2 groups; with 5 groups it lowers Asian-Pac-Islander TPR by 27 pp and White TPR by 16 pp.
- **Search gets sparse.** Grid search collapses on Adult with 5 groups: accuracy from 0.85 to 0.76, Asian-Pac-Islander TPR −54 pp.
- **Binary-only methods pick a "privileged" group.** Prejudice remover goes from no significant change on all 3 datasets to levelling down on all 3: the penalty pushes down the group labelled privileged (Asian-Pac-Islander on Adult, −7.8 pp).
- **Small groups are noisy.** Adult's "Other" has about 7 positives per test set, so one prediction moves its TPR by 14 pp.

A possible extension of prejudice remover: Kamishima's penalty is a mutual information, defined for any number of groups. Summing it over all K groups, and applying it only to groups below the overall TPR, would aim at min-fairness without pushing any group down.

![Change in worst-off and best-off group TPR per method](results/fig_levelling.png)

## Limitations

- Friedler et al.'s protocol is re-implemented, with LR as the only base classifier; Calders and Zafar come only from their published runs.
- Three methods are custom implementations and two use patched or partly bypassed AIF360 code.
- No hyperparameter tuning per dataset.
- Adversarial debiasing depends more on the random seed than the other methods.
- Small groups give wide confidence intervals.
- The American Community Survey (ACS) data through Folktables is not included.

## How to run

Tested with Python 3.13. The 20-minute limit per run uses `SIGALRM`, so it applies on Linux and macOS only; no run in the reported results came close to it (longest about 80 s).

```bash
pip install -r requirements.txt
python run.py --splits 10 --jobs 4    # about 25 minutes on 4 cores; writes results/raw.csv
python analyse.py                     # summary.csv, per_group.csv, support.csv, runs.csv
python friedler_compare.py            # Friedler et al.'s published runs: friedler_minfair.csv
python compare_friedler.py            # side-by-side table: friedler_vs_reproduction.csv
python figures.py                     # the three figures
```

Datasets and Friedler et al.'s result files are downloaded into `data/` on the first run. A quick test: `python run.py --datasets german --splits 2 --methods "Baseline (LR)" "Prejudice remover"`.

| File | Purpose |
| --- | --- |
| `data.py` | Loads the 3 datasets with binary and 3+ group versions of the protected attribute |
| `methods.py` | Baseline and 14 method variants behind one interface |
| `run.py` | Runs every method on every split in parallel, records per-group metrics |
| `analyse.py` | Paired comparison with the baseline, confidence intervals and labels |
| `friedler_compare.py` | Re-scores Friedler et al.'s published runs under min-fairness |
| `compare_friedler.py` | Side-by-side table of their numbers and the reproduction |
| `figures.py` | Result figures |

## References

- Agarwal, Beygelzimer, Dudík, Langford and Wallach (2018). A reductions approach to fair classification.
- Calders and Verwer (2010). Three naive Bayes approaches for discrimination-free classification.
- Celis, Huang, Keswani and Vishnoi (2019). Classification with fairness constraints: a meta-algorithm with provable guarantees.
- Dwork, Immorlica, Kalai and Leiserson (2018). Decoupled classifiers for group-fair and efficient machine learning.
- Feldman, Friedler, Moeller, Scheidegger and Venkatasubramanian (2015). Certifying and removing disparate impact.
- Friedler, Scheidegger, Venkatasubramanian, Choudhary, Hamilton and Roth (2019). [A comparative study of fairness-enhancing interventions in machine learning](https://arxiv.org/abs/1802.04422).
- Hardt, Price and Srebro (2016). Equality of opportunity in supervised learning.
- Kamishima, Akaho, Asoh and Sakuma (2012). Fairness-aware classifier with prejudice remover regularizer.
- Kearns, Neel, Roth and Wu (2018). Preventing fairness gerrymandering: auditing and learning for subgroup fairness.
- Mittelstadt, Wachter and Russell (2023). [The unfairness of fair machine learning: levelling down and strict egalitarianism by default](https://arxiv.org/abs/2302.02404).
- Zafar, Valera, Gomez Rodriguez and Gummadi (2017). Fairness constraints: mechanisms for fair classification.
- Zemel, Wu, Swersky, Pitassi and Dwork (2013). Learning fair representations.
- Zhang, Lemoine and Mitchell (2018). Mitigating unwanted biases with adversarial learning.
