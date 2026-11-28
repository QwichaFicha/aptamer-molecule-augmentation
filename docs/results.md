# Recorded results

These are historical completed runs, not a claim that all expensive experiments
were rerun after packaging. Values are unweighted fold means; repeated training
seeds are first averaged within each fold where applicable.

## Coverage

- V2 benchmark: full Exp2 and Exp6, five folds, seeds 42/43/44.
  Exp1/3/4/5 have runnable definitions and engineering tests, not completed
  full-budget v2 series in this release's evidence.
- Shift pilot: both disjoint protocols, LightGBM/TwoTowerMLP, all five folds,
  seed 42; fixed, without-shift, shift-aware and reporting-only oracle controls.
- Split attribution: A–F baseline controls; seven allocator diagnostics;
  C/D grouping comparison at split seeds 42–46.
- Published novelty: both disjoint protocols, all five folds, four strategies,
  LightGBM seed 42.
- Directed parents: 15 fold/seed blocks, 105 fits, completed 27 November 2026.

## Split attribution baseline

| Arm | Mean ROC-AUC |
|---|---:|
| A: original + published | 0.6545 |
| B: curated + inherited published | 0.6697 |
| C: curated + v2 | 0.8825 |
| D: curated + author components / v2 allocation | 0.8147 |
| E: curated + regenerated author | 0.7959 |
| F: original + regenerated author | 0.8024 |

Across split seeds 42–46, the mean C−D difference was +0.0736, with range
+0.0611 to +0.0840. This is a change in the evaluation setting, not evidence
of improved model architecture or augmentation. The downloaded author generator
did not reproduce the published JSON under the tested environments.

## Novelty observation

On far aptamers (three supported folds), baseline ROC-AUC was 0.5553,
SeqAug 0.6526 and DualAug 0.7022. Far-minus-near gain contrasts favoured
sequence and dual augmentation in the three matched folds. This motivated
testing train-only directed selection. Candidate filtering and synthetic
budgets differ from the directed study below, so the old augmentation numbers
must not be substituted as its controls.

## Directed parent selection

| Strategy | Far aptamer ROC-AUC | Overall ROC-AUC | Overall AP | Overall F1 | Overall MCC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.5553 | 0.6545 | 0.6402 | 0.6080 | 0.2298 |
| Ordinary SeqAug | 0.6482 | 0.6737 | 0.6527 | 0.5969 | 0.2101 |
| Random-parent SeqAug | 0.6792 | 0.6814 | 0.6548 | 0.5990 | 0.2093 |
| Directed SeqAug | 0.6701 | 0.6840 | 0.6583 | 0.6010 | 0.2166 |
| Ordinary DualAug | 0.6626 | 0.6810 | 0.6566 | 0.6055 | 0.2175 |
| Random-parent DualAug | 0.6624 | 0.6866 | 0.6586 | 0.6014 | 0.2103 |
| Directed DualAug | 0.6791 | 0.6882 | 0.6592 | 0.6003 | 0.2084 |

Far results use folds 0/1/2; overall results use all five folds.

| Far contrast | Mean ΔROC-AUC | Positive fold means | Positive fold/seed blocks |
|---|---:|---:|---:|
| Directed − ordinary SeqAug | +0.0219 | 2/3 | 6/9 |
| Directed − random SeqAug | −0.0091 | 1/3 | 3/9 |
| Directed − ordinary DualAug | +0.0165 | 2/3 | 5/9 |
| Directed − random DualAug | +0.0167 | 3/3 | 7/9 |

Directed DualAug shows a promising but heterogeneous signal. Directed SeqAug
does not beat random-parent selection. Improved AUC/AP does not imply improved
F1/MCC at the fixed threshold. Three seeds are not three additional independent
test datasets. No universal or statistically significant method advantage is
claimed.

The full directed run's 436 hashed inputs/artifacts and 1,260 cells per metric
were audited; independent metric recomputation differed by at most 1.6e-15.
No synthetic exact test pair/sequence collisions were found. Excluding six
original test rows with U/T-normalized train-sequence overlap barely changes
the contrasts. Two independent small-budget repeats matched 42 numerical
artifacts. An independent **full-budget** repeat is a separate remaining
reproducibility check.
