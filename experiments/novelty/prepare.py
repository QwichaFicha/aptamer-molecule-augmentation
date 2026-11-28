"""Prepare label-blind novelty bins and row-aligned baselines on published JSON."""
import numpy as np
import pandas as pd
from rdkit import DataStructs
from .common import (WORK, OUT, FEATURES, HASHES, SEED, LEVELS, PROTOCOLS, read, save,
                    inputs, frames, file_sha256, auc, lock)
from src.benchmark_data import molecule_info
from src.benchmark_models import fit_predict

def nearest(train_features, test_features, protocol, seq_matrix, idx):
    col = "sequence" if protocol == "apt" else "canonical_smiles"
    query = sorted(set(test_features[col]))
    ref = sorted(set(train_features[col]))
    assert set(query).isdisjoint(ref)
    if protocol == "apt":
        scores = seq_matrix[np.ix_([idx[s] for s in query], [idx[s] for s in ref])]
    else:
        fps = [molecule_info(s)[0] for s in ref]
        scores = np.asarray([DataStructs.BulkTanimotoSimilarity(molecule_info(s)[0], fps) for s in query])
    best = scores.argmax(axis=1)
    return pd.DataFrame({"entity": query, "neighbor": [ref[i] for i in best],
                         "similarity": scores[np.arange(len(query)), best]})

def main():
    raw, splits, config = inputs()
    from experiments.common import sequence_matrix, provenance
    sequences,seq_matrix,path = sequence_matrix(raw)
    idx = {s:i for i,s in enumerate(sequences)}
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    cutoffs = {}
    for protocol in PROTOCOLS:
        col = "sequence" if protocol == "apt" else "canonical_smiles"
        objects = []
        for f in splits[protocol]:
            train, test = frames(raw, f)
            nn = nearest(train[FEATURES], test[FEATURES], protocol, seq_matrix, idx)
            nn["fold"] = f["fold"]
            objects.append(nn)
        objects = pd.concat(objects, ignore_index=True)
        assert not objects.entity.duplicated().any()
        # Global per-protocol tertiles of unique held-out entities. No labels or scores.
        lo, hi = np.quantile(objects.similarity, [1/3, 2/3], method="linear")
        if lo >= hi:
            raise ValueError("Coincident tertiles: inspect support before training.")
        cutoffs[protocol] = [float(lo), float(hi)]
        objects["level"] = np.select([objects.similarity < lo, objects.similarity >= hi],
                                     ["far", "near"], default="middle")
        for f in splits[protocol]:
            train, test = frames(raw, f)
            fold = f["fold"]
            nn = objects.loc[objects.fold == fold]
            block = test[["row_id", "label", col]].rename(columns={col: "entity"}).merge(
                nn, on="entity", validate="many_to_one", how="left", sort=False)
            assert block.row_id.tolist() == test.row_id.tolist() and not block.isna().any().any()
            prediction, _ = fit_predict(train, test[FEATURES], "LightGBM", SEED, config)
            block["baseline"] = prediction
            block["protocol"] = protocol
            rows.append(block)
            print(f"{protocol} fold {fold}: ready", flush=True)
    all_rows = pd.concat(rows, ignore_index=True)
    assert len(all_rows) == 2 * len(raw) and not all_rows.duplicated(["protocol","row_id"]).any()
    all_rows.to_csv(OUT/"rows.csv", index=False)
    cells = []
    for (protocol, fold), block in all_rows.groupby(["protocol","fold"]):
        for level in (*LEVELS, "all"):
            cell = block if level == "all" else block[block.level == level]
            cells.append(dict(protocol=protocol, fold=int(fold), level=level, entities=cell.entity.nunique(),
                              rows=len(cell), positive=int(cell.label.sum()), negative=int((cell.label==0).sum()),
                              auc=auc(cell.label, cell.baseline)))
    save(OUT/"baseline_cells.json", cells)
    save(OUT/"prepared.json", dict(cutoffs=cutoffs, inputs=HASHES, seq_matrix_sha256=file_sha256(path),
         features=config["representation"], model="LightGBM", model_seed=SEED, model_config=config,
         edges="far < lower; lower <= middle < upper; near >= upper. Protocol-wide unique-entity tertiles, linear.",
         similarity={"apt":"SequenceMatcher(None,test,original_train).ratio(); raw strings",
                     "mol":"Morgan radius 2, 1024 bits, Tanimoto; canonical isomeric SMILES"},
         baseline_source="new fits on original train sorted by row_id", runtime=provenance(),
         files={name:file_sha256(OUT/name) for name in ("rows.csv","baseline_cells.json")}))
    print("Prepared", cutoffs, flush=True)

if __name__ == "__main__":
    with lock():
        main()
