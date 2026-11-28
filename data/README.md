# Data and split provenance

The original CSV is included unchanged as `data/AptaBench_dataset.csv`.
Source: AptaBench contributors,
[AptaBench on Hugging Face](https://huggingface.co/datasets/aptabench-anonymous/AptaBench_dataset)
and the [AptaBench-C48A archive](https://anonymous.4open.science/r/AptaBench-C48A/).
The source archive's `dataset/croissant.json` declares the dataset license as
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
This attribution applies to the data and supplied split assignments, separately
from this project's code license. No changes were made to the source CSV.
Derived E/F splits are our generated controls and are identified below.

Do not edit or reorder the 6,289-row CSV. The 6,029-row curated table is a
derived representation produced by benchmark v2, not its replacement input.

Required SHA-256:

```text
24c25fd7b514ff9b86bf14c415abb1888071a2e91a566af498659b96f5885e44
```

Verify locally with `sha256sum data/AptaBench_dataset.csv` (Linux/WSL).
The experimental loader checks this hash before published-split studies.
Do not silently substitute another dataset version. Required columns include
`type`, `sequence`, `canonical_smiles` and `label`; source row order is part of
the protocol.

`disjoint_aptamer.json`, `disjoint_molecule.json` and `stratified.json` retain
the originally supplied split assignments. They refer to original CSV row IDs.
They are not overwritten by v2 splitting.

`released_generator/raw_splits.json` and `clean_splits.json` are the frozen
outputs of the **downloaded author generator**, not the published assignments.
The generator did not reproduce the published JSON, including when checked
under Python 3.10.4 and Python 3.12 with NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3
and scikit-learn 1.7.2. Those exact assignments allow E/F baseline evaluation
in the main model environment without changing the splitter's dependencies.

The original source `src/data/split.py` from the user-supplied AptaBench-C48A
archive is vendored unchanged as `src/author_splits.py`:

```text
65bf6de9ec64e9b0152e75a9f67f83ce1f9b40177a3756aa57a72a7cc7777234
```

Source repository: [AptaBench-C48A](https://anonymous.4open.science/r/AptaBench-C48A/).
The accompanying MIT notice is preserved in `licenses/AptaBench-MIT.txt`.

To check generator reconstruction, create a **separate environment**, install
the base requirements, then override its four numerical dependencies:

```bash
python -m pip install -r requirements-author.txt
python run_all.py --study split-audit --stage regenerate-author --output-dir results/author_reconstruction
```

Use Python 3.12 for this packaged command. Do not replace the dependencies in
the main experiment environment: different scikit-learn versions can change
the allocation of groups. The command compares regenerated row assignments
against the frozen E/F controls; it does not claim reconstruction of published
split history.
