"""Label-independent entity identities, dataset audit and explicit v2 splits.

The supplied workshop row-index splits are audited, never silently repaired.
V2 splits are rebuilt on canonical, deduplicated, non-conflicting interactions.
Sequence groups use connected components of normalized Levenshtein similarity;
molecule groups use non-empty Bemis-Murcko scaffold OR Morgan Tanimoto links.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold

PROTOCOLS = ("Stratified", "Aptamer-Disjoint", "Molecule-Disjoint")
SPLIT_FILES = dict(zip(PROTOCOLS, ("stratified.json", "disjoint_aptamer.json", "disjoint_molecule.json")))
FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=100000)
def canonical_smiles(value):
    mol = Chem.MolFromSmiles(str(value))
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid/empty SMILES: {value!r}")
    # Preserve salts, stereochemistry and protonation; do not silently desalt.
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def sequence_key(sequence):
    # Conservative grouping: also prevent T/U-equivalent DNA/RNA across folds.
    return str(sequence).strip().upper().replace("U", "T")


def pair_key(row):
    return str(row["type"]).upper(), sequence_key(row["sequence"]), canonical_smiles(row["canonical_smiles"])


@lru_cache(maxsize=100000)
def molecule_info(smiles):
    mol = Chem.MolFromSmiles(canonical_smiles(smiles))
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return FP_GENERATOR.GetFingerprint(mol), scaffold


def edit_distance(a, b):
    """Exact global Levenshtein distance, Myers bit-vector algorithm."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    masks = {}
    for i, char in enumerate(a):
        masks[char] = masks.get(char, 0) | (1 << i)
    positive, negative, score = ~0, 0, len(a)
    top = 1 << (len(a) - 1)
    for char in b:
        eq = masks.get(char, 0)
        xv = eq | negative
        xh = (((eq & positive) + positive) ^ positive) | eq
        ph = negative | ~(xh | positive)
        mh = positive & xh
        score += bool(ph & top) - bool(mh & top)
        ph = (ph << 1) | 1
        mh <<= 1
        positive, negative = mh | ~(xv | ph), ph & xv
    return score


def sequence_similar(a, b, threshold):
    size = max(len(a), len(b))
    budget = int((1.0 - threshold) * size + 1e-8)
    return abs(len(a) - len(b)) <= budget and edit_distance(a, b) <= budget


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        a, b = self.root(i), self.root(j)
        self.parent[max(a, b)] = min(a, b)


def entity_groups(df, seq_threshold=0.8, mol_threshold=0.8):
    if not 0 < seq_threshold <= 1 or not 0 < mol_threshold <= 1:
        raise ValueError("Similarity thresholds must lie in (0, 1].")
    seqs = sorted({sequence_key(s) for s in df.sequence})
    uf = UnionFind(len(seqs))
    for i, a in enumerate(seqs):
        for j in range(i):
            if sequence_similar(a, seqs[j], seq_threshold):
                uf.union(i, j)
    seq_map = {s: f"seq-{uf.root(i)}" for i, s in enumerate(seqs)}
    mols = sorted(set(df.canonical_smiles))
    infos = [molecule_info(s) for s in mols]
    mf = UnionFind(len(mols))
    for i, (fp, scaffold) in enumerate(infos):
        similarities = DataStructs.BulkTanimotoSimilarity(fp, [x[0] for x in infos[:i]])
        for j, sim in enumerate(similarities):
            if (scaffold and scaffold == infos[j][1]) or sim >= mol_threshold:
                mf.union(i, j)
    mol_map = {s: f"mol-{mf.root(i)}" for i, s in enumerate(mols)}
    return {
        "Stratified": np.asarray([digest(pair_key(r)) for r in df.to_dict("records")]),
        "Aptamer-Disjoint": np.asarray([seq_map[sequence_key(s)] for s in df.sequence]),
        "Molecule-Disjoint": np.asarray([mol_map[s] for s in df.canonical_smiles]),
    }


def load_dataset(path, max_length=216):
    raw = pd.read_csv(path)
    required = {"sequence", "type", "canonical_smiles", "label"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required - set(raw.columns))}")
    rows, excluded = [], []
    for row_id, original in enumerate(raw.to_dict("records")):
        r = dict(original)
        try:
            if any(pd.isna(r[k]) for k in required):
                raise ValueError("missing required value")
            r["type"] = str(r["type"]).strip().upper()
            if r["type"] not in ("RNA", "DNA"):
                raise ValueError("type must be RNA or DNA")
            s = str(r["sequence"]).strip().upper()
            if not s or set(s) - set("ACGTU"):
                raise ValueError("sequence contains non-ACGTU bases")
            if (r["type"] == "RNA" and "T" in s) or (r["type"] == "DNA" and "U" in s):
                raise ValueError("sequence alphabet disagrees with declared type")
            if len(s) > max_length:
                raise ValueError(f"sequence exceeds max_length={max_length}; truncation forbidden")
            if float(r["label"]) not in (0.0, 1.0):
                raise ValueError("label must be binary")
            r.update(sequence=s, label=int(float(r["label"])), canonical_smiles=canonical_smiles(r["canonical_smiles"]), row_id=row_id)
            rows.append(r)
        except (ValueError, TypeError) as exc:
            excluded.append({"row_id": row_id, "reason": str(exc)})
    valid = pd.DataFrame(rows)
    if valid.empty:
        raise ValueError("No valid interactions.")
    keys = [pair_key(r) for r in rows]
    labels = {}
    for key, r in zip(keys, rows):
        labels.setdefault(key, set()).add(r["label"])
    conflicts = {key for key, values in labels.items() if len(values) > 1}
    kept, seen = [], set()
    for r, key in zip(rows, keys):
        if key in conflicts:
            excluded.append({"row_id": r["row_id"], "reason": "conflicting_pair_labels"})
        elif key in seen:
            excluded.append({"row_id": r["row_id"], "reason": "duplicate_canonical_pair"})
        else:
            kept.append(r)
            seen.add(key)
    clean = pd.DataFrame(kept).reset_index(drop=True)
    if clean.empty or clean.label.nunique() != 2:
        raise ValueError("Cleaning leaves fewer than two classes.")
    report = {
        "dataset_sha256": file_sha256(path), "raw_rows": len(raw), "valid_rows": len(valid),
        "conflicting_pairs": len(conflicts), "clean_rows": len(clean), "excluded_rows": excluded,
        "class_counts": {str(k): int(v) for k, v in clean.label.value_counts().items()},
        "type_counts": clean.type.value_counts().to_dict(),
        "unique_sequences": clean.sequence.nunique(), "unique_molecules": clean.canonical_smiles.nunique(),
        "negative_sources": clean.loc[clean.label == 0, "source"].fillna("unknown").value_counts().to_dict() if "source" in clean else {},
        "cleaning_policy": "canonical isomeric SMILES; exclude all conflicting pairs; keep first identical pair; invalid rows excluded and listed",
    }
    return clean, report, valid


def audit_original_splits(valid, data_dir):
    """Report original files against original row IDs, without changing them."""
    indexed = valid.set_index("row_id", drop=False)
    report = {}
    for protocol, filename in SPLIT_FILES.items():
        path = Path(data_dir) / filename
        if not path.exists():
            report[protocol] = {"missing": True}
            continue
        data, records, all_tests = json.loads(path.read_text()), [], []
        for fold, split in enumerate(data):
            tr, te = split["train_idx"], split["val_idx"]
            train = indexed.loc[indexed.index.intersection(tr)]
            test = indexed.loc[indexed.index.intersection(te)]
            trp, tep = set(map(pair_key, train.to_dict("records"))), set(map(pair_key, test.to_dict("records")))
            trs, tes = set(map(sequence_key, train.sequence)), set(map(sequence_key, test.sequence))
            trm, tem = set(train.canonical_smiles), set(test.canonical_smiles)
            scaff_tr = {molecule_info(s)[1] for s in trm} - {""}
            scaff_te = {molecule_info(s)[1] for s in tem} - {""}
            records.append({"fold": fold, "train_rows": len(tr), "test_rows": len(te),
                            "row_overlap": len(set(tr) & set(te)), "pair_overlap": len(trp & tep),
                            "sequence_overlap_TU_normalized": len(trs & tes), "canonical_molecule_overlap": len(trm & tem),
                            "nonempty_scaffold_overlap": len(scaff_tr & scaff_te),
                            "duplicate_indices": len(tr) - len(set(tr)) + len(te) - len(set(te))})
            all_tests.extend(te)
        report[protocol] = {"file_sha256": file_sha256(path), "folds": records,
                            "repeated_test_rows": len(all_tests) - len(set(all_tests))}
    return report


def build_splits(df, groups, n_splits=5, seed=42):
    result, stats = {}, []
    for protocol in PROTOCOLS:
        if len(set(groups[protocol])) < n_splits:
            raise ValueError(f"{protocol}: too few independent groups for {n_splits} folds")
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        result[protocol] = list(splitter.split(df, df.label, groups[protocol]))
        test_indices = []
        for fold, (tr, te) in enumerate(result[protocol]):
            if set(tr) & set(te) or len(set(tr) | set(te)) != len(df):
                raise ValueError(f"Invalid row partition {protocol}/{fold}")
            if set(groups[protocol][tr]) & set(groups[protocol][te]):
                raise ValueError(f"Group leakage {protocol}/{fold}")
            for name, indices in (("train", tr), ("test", te)):
                part = df.iloc[indices]
                if part.label.nunique() != 2:
                    raise ValueError(f"{protocol}/{fold}/{name}: single-class fold; revise split design, do not skip")
                stats.append({"protocol": protocol, "fold": fold, "partition": name, "n": len(part),
                              "positive": int(part.label.sum()), "negative": int((part.label == 0).sum()),
                              "RNA": int((part.type == "RNA").sum()), "DNA": int((part.type == "DNA").sum()),
                              "sequences": part.sequence.nunique(), "molecules": part.canonical_smiles.nunique(),
                              "groups": len(set(groups[protocol][indices]))})
            test_indices.extend(te.tolist())
        if sorted(test_indices) != list(range(len(df))):
            raise ValueError(f"{protocol}: each interaction must be tested exactly once")
    return result, stats


def stratified_subset(train, fraction, seed):
    """Nested class-stratified subsamples, independent of augmentation/model."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1]")
    rng = np.random.default_rng(seed)
    indices = []
    for label in (0, 1):
        eligible = np.asarray(sorted(train.index[train.label == label]))
        if not len(eligible):
            raise ValueError("Training subset lacks a class")
        perm = rng.permutation(eligible)
        count = min(len(eligible), max(1, int(np.floor(len(eligible) * fraction))))
        indices.extend(perm[:count])
    return train.loc[sorted(indices)].copy().reset_index(drop=True)


class LeakageGuard:
    """A split constraint only: held-out identities, never held-out labels.

    Rejecting collisions uses test covariates explicitly, not an inductive policy.
    It is applied identically to every strategy and logged in the manifest.
    """
    def __init__(self, test, protocol, seq_threshold=0.8, mol_threshold=0.8):
        self.protocol = protocol
        self.seq_threshold, self.mol_threshold = seq_threshold, mol_threshold
        self.pairs = set(map(pair_key, test.to_dict("records")))
        self.seqs = sorted({sequence_key(s) for s in test.sequence})
        self.mols = sorted(set(test.canonical_smiles))
        self.fps = [molecule_info(s)[0] for s in self.mols]
        self.scaffolds = {molecule_info(s)[1] for s in self.mols} - {""}
        self._seq_cache, self._mol_cache = {}, {}

    def rejection(self, row):
        if pair_key(row) in self.pairs:
            return "heldout_pair"
        if self.protocol == "Aptamer-Disjoint":
            key = sequence_key(row["sequence"])
            if key not in self._seq_cache:
                self._seq_cache[key] = any(sequence_similar(key, s, self.seq_threshold) for s in self.seqs)
            if self._seq_cache[key]:
                return "heldout_sequence_cluster"
        if self.protocol == "Molecule-Disjoint":
            key = canonical_smiles(row["canonical_smiles"])
            if key not in self._mol_cache:
                fp, scaffold = molecule_info(key)
                self._mol_cache[key] = key in self.mols or (bool(scaffold) and scaffold in self.scaffolds) or any(
                    sim >= self.mol_threshold for sim in DataStructs.BulkTanimotoSimilarity(fp, self.fps))
            if self._mol_cache[key]:
                return "heldout_molecule_cluster"
        return None
