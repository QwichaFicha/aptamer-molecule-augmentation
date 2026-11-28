# Experimental definitions

## Benchmark experiments 1–6

All use identical one-hot sequence features (six channels, explicit RNA/DNA
type, maximum length 216) and Morgan radius-2 1024-bit molecular fingerprints.
LightGBM has 200 trees, learning rate .03, 31 leaves, lambda .1, full sampling,
one thread and deterministic column-wise fitting. Neural models use 1,000
AdamW updates, batch size 128, learning rate .001 and weight decay .0001.
There is no test-based early stopping or outer-fold configuration selection.

| ID | Design |
|---|---|
| 1 | Nested 5/10/25/50/100% training subsets, fixed sequence/molecule/dual strategies and duplicate controls. |
| 2 | Fold stability and alignment, including matched realized synthetic volume and parent-matched duplication. |
| 3 | Accepted-mutant fidelity and downstream evaluation, including filtered and unfiltered transformations. |
| 4 | Sequence/chemical ablations, paired substitutions and pair-breaking controls. |
| 5 | Per-parent caps ×1/×2/×4 and class-selective augmentation with volume/class-mass controls. |
| 6 | Fixed-strategy comparison for LightGBM, TwoTowerMLP, CNNDualEncoder and CrossAttention. |

V2 excludes conflicting canonical interaction labels and keeps the first
same-label canonical pair. On the recorded input, 50 conflicting rows and
210 repeated rows are removed, leaving 6,029 observations. This is a binary
task convention, not proof that distinct pKd measurements are erroneous.
Every exclusion is recorded. Sequence groups use connected components at
`1 - Levenshtein/max_length >= .8`, with U/T normalization. Molecule groups
connect by common nonempty Murcko scaffold or Morgan Tanimoto >= .8. Canonical
interaction groups are used for stratified evaluation. Group assignments and
fold allocations are saved before fitting.

Mutants inherit the parent label; entity-level fidelity is not experimental
evidence for interaction-label preservation. Class-balanced sample weights
allocate half of the total class mass to each class. Synthetic shortfalls
remain explicit; unchanged duplicates never masquerade as novel augmentation.

## Nested shift-aware pilot

Outer v2 training data alone generate nine inner episodes (three protocols ×
three folds, split seed 31415). The policies compare none/sequence/molecule/dual
using nearest-neighbour sequence and molecule shift features. The selected
actions are committed before outer-label evaluation. Both a policy without
shift features and fixed actions are controls. The retrospective test-score
oracle is an optimistic reporting reference, never an executable selection rule.
The recorded complete pilot used LightGBM and TwoTowerMLP, both disjoint
protocols, five outer folds and seed 42. The target features are used for shift
measurement and collision constraints; target labels are used only for evaluation.

## Split attribution

All arms fix the representation, model settings and model seed (42).

| Arm | Data | Split rule |
|---|---|---|
| A | Original | Published row assignments |
| B | Curated | Published assignments restricted to retained rows |
| C | Curated | V2 grouping and v2 allocation |
| D | Curated | Author sequence components with v2 allocation and label convention |
| E | Curated | Released author generator, frozen regenerated assignments |
| F | Original | Released author generator, frozen regenerated assignments |

The audit exports component counts/size distributions, train/test class
balance, row-level baseline predictions, nearest neighbours and proportions
without a neighbour at similarities .8/.7/.6. Diagnostics include both
directional raw-string SequenceMatcher and normalized Levenshtein, with
same-type and any-type neighbours. Neither is local-alignment percent identity.
The original published JSON do not carry historical cluster labels; counts
computed with the released generator are explicitly **reconstructed rule-based
components**, not recovered historical clusters.

Seven allocator/label-encoding controls compare membership with published
folds, including best fold-number permutation, without using ROC-AUC.
The C/D robustness study repeats split seeds 42–46 with model seed fixed at 42.
Individual folds from different partitions are not statistically paired;
contrasts use mean fold AUC within each split seed. The A/B common-test analysis
restricts A predictions to retained B test rows to separate test composition
from training-data curation.

## Published-split novelty

Original data, both published disjoint protocols, five folds, LightGBM seed 42.
Baseline/SeqAug/MolAug/DualAug receive class-matched accepted synthetic volume.
Candidates are screened against held-out covariates. For each unique test
entity, novelty is measured against **real train**, with directed
SequenceMatcher(test, train) for aptamers and Morgan Tanimoto for molecules.
Global protocol-specific unique-entity tertiles are fixed before evaluating
augmentation effects. This procedure describes test subgroups; it is not a
train-only parent-selection method.

## Directed parent selection

Original data, published Aptamer-Disjoint splits, LightGBM, seeds 42/43/44.
For each unique train string, `d(s)=1-max similarity(s,t)` over other distinct
train strings. Weight is `1+4*(average_rank(d)-1)/(n_unique_train-1)`.
It is fixed before evaluation and not tuned on test performance.

Each mode has a shared candidate pool with at most one accepted candidate per
eligible parent pair. Ordinary selection is uniform over candidate pairs;
random-parent selection is uniform over currently available unique parent
sequences, then uniform over that sequence's remaining pairs. Directed
selection differs from random-parent selection only by isolation weights.
Selection is without replacement. Per class, every arm receives
`floor(.5 * min(SeqAug candidate count, DualAug candidate count))` examples.
Thus candidate availability and class composition cannot explain comparisons
between policies **within** the same augmentation mode.

The primary endpoint is gain over baseline on far aptamers, with maximum
real-train similarity < 0.6742001070090957. The additional planned contrasts
are directed−ordinary and directed−random within each mode. The near cutoff
is 0.7391304347826086. These thresholds come from the preceding novelty study;
they do not enter generation or parent selection. The method and evaluation
therefore use an already-studied dataset, not independent confirmation data.

Generation/selection use only train. Exact pair and U/T-normalized sequence
collisions with test are audited after selection. Sensitivity analyses exclude
the union of colliding test rows across all arms with the same mask for every
model; the audit never changes a selected training set.

## Reporting and limitations

ROC-AUC and average precision are calculated from saved probabilities.
F1/MCC use threshold .5. Empty subgroups have NA; unsupported single-class AUC
is not imputed. Seeds are averaged within folds before fold means. Small
numbers of folds and overlapping training sets limit inference. A full run,
an independent same-seed training repeat and a metric/hash audit are different
checks and are reported separately. Do not treat smoke-test outputs as findings.
