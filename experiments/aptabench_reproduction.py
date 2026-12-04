"""Replay saved AptaBench OneHot/MorganFP configurations on published splits.

This is historical replication, not an unbiased new hyperparameter search.
No cleaning, v2 features, augmentation, class weights or test-based stopping.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiments.common import ROOT, lock, read, save
from src.author_features import infer_types_from_sequences, morgan_fp, onehot_with_type_bit

PROTOCOLS = ('Stratified', 'Aptamer-Disjoint', 'Molecule-Disjoint')
CONFIG = ROOT / 'configs/aptabench_reproduction.json'
DATA = ROOT / 'data/AptaBench_dataset.csv'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def csv_save(path, frame):
    path = Path(path)
    temp = path.with_suffix('.csv.tmp')
    frame.to_csv(temp, index=False, float_format='%.17g', lineterminator='\n')
    temp.replace(path)


def verify_original_functions(config):
    tree = ast.parse((ROOT / 'src/author_features.py').read_text(encoding='utf-8'))
    actual = {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
              for node in tree.body if isinstance(node, ast.FunctionDef)}
    if actual != config['function_ast_sha256']:
        raise ValueError('Author feature function bodies changed; do not call this original-feature replication.')


def validate_splits(folds, labels):
    n = len(labels)
    if len(folds) != 5 or [f['fold'] for f in folds] != list(range(5)):
        raise ValueError('Expected five ordered published folds.')
    validation_rows = []
    for fold in folds:
        tr, va = fold['train_idx'], fold['val_idx']
        if any(type(i) is not int for i in tr + va):
            raise ValueError('Split row IDs must be integers.')
        if sorted(tr + va) != list(range(n)):
            raise ValueError('Train/test must partition the original rows exactly once.')
        for ids in (tr, va):
            if set(labels[ids]) != {0, 1}:
                raise ValueError('Every training/evaluation fold requires both classes.')
        validation_rows.extend(va)
    if sorted(validation_rows) != list(range(n)):
        raise ValueError('Published validation folds must cover each row once.')


def load_inputs(config):
    verify_original_functions(config)
    if file_hash(DATA) != config['dataset_sha256']:
        raise ValueError('Original dataset hash mismatch; row-based published splits cannot be reassigned.')
    frame = pd.read_csv(DATA).reset_index(drop=True)
    if len(frame) != 6289 or frame[['sequence', 'canonical_smiles', 'label']].isna().any().any():
        raise ValueError('Unexpected original dataset shape or missing model inputs.')
    if not frame.label.isin([0, 1]).all():
        raise ValueError('Expected binary labels.')
    labels = frame.label.to_numpy(dtype=int)
    splits = {}
    for name in PROTOCOLS:
        definition = config['protocols'][name]
        path = ROOT / definition['split_file']
        if file_hash(path) != definition['split_sha256']:
            raise ValueError(f'Published split checksum mismatch: {name}')
        splits[name] = read(path)
        validate_splits(splits[name], labels)
    return frame, splits


def encode_original(frame):
    apt = onehot_with_type_bit(frame.sequence.tolist(), max_len=216).astype(np.float32)
    mol = morgan_fp(frame.canonical_smiles.tolist(), n_bits=1024, radius=2, counts=False).astype(np.float32)
    combined = np.concatenate([apt, mol], axis=1).astype(np.float32)
    if combined.shape != (len(frame), 1889) or not np.isfinite(combined).all():
        raise ValueError('Unexpected original feature matrix.')
    return apt, mol, combined


def environment(config):
    names = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'rdkit')
    versions = {n: importlib.metadata.version(n) for n in names}
    versions['python'] = platform.python_version()
    mismatches = {n: {'declared_by_archive': value, 'current': versions[n]}
                  for n, value in config['author_declared_versions'].items() if value != versions[n]}
    return {'versions': versions, 'platform': platform.platform(), 'python_build': sys.version,
            'author_version_differences': mismatches}


def run_identity(config, smoke):
    sources = ['run_all.py', 'experiments/aptabench_reproduction.py', 'experiments/common.py',
               'src/author_features.py', 'src/trainers.py', 'configs/aptabench_reproduction.json']
    return {'schema': 1, 'config': config, 'engineering_smoke': smoke,
            'smoke_limit_per_class': 48 if smoke else None,
            'smoke_tree_cap': 8 if smoke else None,
            'source_sha256': {name: file_hash(ROOT / name) for name in sources},
            'environment': environment(config)}


def diagnose(frame, splits, apt, mol, combined):
    inferred = np.array(infer_types_from_sequences(frame.sequence.tolist()))
    sequences = frame.sequence.str.upper()
    normalized = sequences.str.replace('U', 'T', regex=False).str.replace('[^ACGT]', '', regex=True)
    sources = frame.groupby(['source', 'label'], dropna=False).size().reset_index(name='rows')
    total_negative = int(frame.label.eq(0).sum())
    negative_sources = sources[sources.label.eq(0)]
    dominant = negative_sources.sort_values('rows', ascending=False).iloc[0]
    audit = {'rows': len(frame), 'positive': int(frame.label.eq(1).sum()), 'negative': total_negative,
             'deduplication_applied': False, 'feature_shapes': {'aptamer': list(apt.shape),
             'molecule': list(mol.shape), 'combined': list(combined.shape)},
             'feature_sha256': {name: array_hash(matrix) for name, matrix in
                                [('aptamer', apt), ('molecule', mol), ('combined', combined)]},
             'unique_feature_vectors': {name: len(np.unique(matrix, axis=0)) for name, matrix in
                                       [('aptamer', apt), ('molecule', mol), ('pair', combined)]},
             'declared_vs_inferred_type_mismatches': int((inferred != frame.type.to_numpy()).sum()),
             'rows_with_filtered_non_ACGTU_characters': int(sequences.str.contains('[^ACGTU]', regex=True).sum()),
             'rows_truncated_after_filtering': int(normalized.str.len().gt(216).sum()),
             'invalid_smiles_zero_encoded_by_author': sum(Chem.MolFromSmiles(s) is None for s in frame.canonical_smiles),
             'dominant_negative_source': str(dominant.source), 'dominant_negative_rows': int(dominant.rows),
             'dominant_negative_fraction': int(dominant.rows) / total_negative,
             'note': 'Feature uniqueness here is BEFORE augmentation; it does not answer augmentation coverage yet.'}
    fold_rows = []
    for protocol, folds in splits.items():
        for fold in folds:
            for part, key in [('train', 'train_idx'), ('test', 'val_idx')]:
                y = frame.iloc[fold[key]].label
                fold_rows.append(dict(protocol=protocol, fold=fold['fold'], part=part, rows=len(y),
                                      positive=int(y.eq(1).sum()), negative=int(y.eq(0).sum()), positive_fraction=float(y.mean())))
    return audit, sources, pd.DataFrame(fold_rows)


def select_fold_rows(fold, labels, smoke):
    if not smoke:
        return np.array(fold['train_idx']), np.array(fold['val_idx'])
    def small(ids):
        ids = np.array(ids)
        return np.sort(np.concatenate([ids[labels[ids] == label][:48] for label in (0, 1)]))
    return small(fold['train_idx']), small(fold['val_idx'])


def fit_original(x_train, y_train, x_test, saved_params, config, smoke=False):
    # The same compatibility shim as the existing project, with no change to
    # feature values or LightGBM hyperparameters. Test labels never enter here.
    from src import trainers as _compat
    from lightgbm import LGBMClassifier
    params = dict(saved_params, random_state=config['random_state'], n_jobs=config['n_jobs'], verbosity=config['verbosity'])
    if smoke:
        params['n_estimators'] = min(8, params['n_estimators'])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)
    model = LGBMClassifier(**params)
    model.fit(train_scaled, y_train)
    probabilities = model.predict_proba(test_scaled)[:, 1]
    hard = model.predict(test_scaled)
    metadata = {'passed_parameters': params, 'effective_sklearn_parameters': model.get_params(),
                'booster_parameters': model.booster_.params, 'n_train': len(y_train), 'n_test': len(x_test),
                'scaler_mean_sha256': array_hash(scaler.mean_), 'scaler_scale_sha256': array_hash(scaler.scale_),
                'sample_weight': None, 'scale_fit': 'train_only', 'early_stopping': False,
                'hard_predictions': 'LGBMClassifier.predict (author procedure)'}
    return probabilities, hard, metadata


def prediction_metrics(labels, probabilities, hard):
    if set(labels) != {0, 1} or not np.isfinite(probabilities).all() or not np.isin(hard, [0, 1]).all():
        raise ValueError('Invalid evaluation vectors.')
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Probabilities outside [0,1].')
    return {'ROC-AUC': float(roc_auc_score(labels, probabilities)),
            'MCC': float(matthews_corrcoef(labels, hard)),
            'AP': float(average_precision_score(labels, probabilities)),
            'F1': float(f1_score(labels, hard, zero_division=0))}


def load_completed(folder, identity_id, labels, train_rows, test_rows):
    marker = folder / 'complete.json'
    if not marker.exists():
        return None
    record = read(marker)
    if record['identity_id'] != identity_id or record['train_row_ids'] != train_rows.tolist():
        raise ValueError(f'Cached fit identity mismatch: {folder}')
    for name in ('predictions.csv', 'metrics.json', 'fit.json'):
        if not (folder / name).exists() or file_hash(folder / name) != record['files'][name]:
            raise ValueError(f'Corrupt completed artifact: {folder / name}')
    pred = pd.read_csv(folder / 'predictions.csv', float_precision='round_trip')
    if pred.row_id.tolist() != test_rows.tolist() or not np.array_equal(pred.label.to_numpy(), labels[test_rows]):
        raise ValueError(f'Cached evaluation rows mismatch: {folder}')
    scores = prediction_metrics(pred.label.to_numpy(), pred.probability.to_numpy(), pred.prediction.to_numpy())
    stored = read(folder / 'metrics.json')
    if any(abs(scores[k] - stored[k]) > 1e-14 for k in scores):
        raise ValueError(f'Cached metrics disagree with predictions: {folder}')
    return scores


def aggregate(completed, config, smoke):
    rows = []
    for protocol in PROTOCOLS:
        available = [cell for cell in completed if cell['protocol'] == protocol]
        if not available:
            continue
        full = sorted(cell['fold'] for cell in available) == list(range(5)) and not smoke
        row = {'protocol': protocol, 'completed_folds': len(available), 'full_five_fold_comparison': full,
               'engineering_smoke': smoke}
        for metric in ('ROC-AUC', 'MCC', 'AP', 'F1'):
            values = [cell[metric] for cell in available]
            row[metric + ' mean'] = float(np.mean(values))
            row[metric + ' std'] = float(np.std(values, ddof=0))
        for metric in ('ROC-AUC', 'MCC'):
            reference = config['protocols'][protocol]['reference']
            row[metric + ' reference mean'] = reference[metric + ' mean']
            row[metric + ' reference std'] = reference[metric + ' std']
            row[metric + ' mean difference'] = row[metric + ' mean'] - reference[metric + ' mean'] if full else None
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'smoke', 'run'], default='preflight')
    parser.add_argument('--protocols', nargs='+', choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument('--folds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if any(f not in range(5) for f in args.folds) or len(set(args.folds)) != len(args.folds):
        parser.error('--folds must contain unique indices from 0 through 4.')
    if len(set(args.protocols)) != len(args.protocols):
        parser.error('--protocols must not repeat.')
    smoke = args.stage == 'smoke'
    output = args.output_dir or ROOT / 'results' / ('aptabench_reproduction_smoke' if smoke else 'aptabench_reproduction')
    output = output.resolve()
    config = read(CONFIG)
    identity = run_identity(config, smoke)
    identity_id = fingerprint(identity)
    with lock(output):
        if (output / 'manifest.json').exists():
            if read(output / 'manifest.json') != identity:
                raise ValueError('Output identity changed. Use a new output directory; keep previous results.')
        else:
            if any(p.name != '.lock' for p in output.iterdir()):
                raise ValueError('Nonempty output directory has no manifest. Choose an empty directory.')
            save(output / 'manifest.json', identity)
        frame, splits = load_inputs(config)
        apt, mol, combined = encode_original(frame)
        labels = frame.label.to_numpy(dtype=int)
        audit, sources, fold_balance = diagnose(frame, splits, apt, mol, combined)
        save(output / 'input_audit.json', audit)
        csv_save(output / 'source_class_counts.csv', sources)
        csv_save(output / 'fold_class_balance.csv', fold_balance)
        request = {'stage': args.stage, 'protocols': args.protocols, 'folds': args.folds, 'identity_id': identity_id}
        save(output / f'request_{fingerprint(request)[:16]}.json', request)
        print(f'Output: {output}\nOriginal rows: {len(frame)}; original feature width: {combined.shape[1]}', flush=True)
        differences = identity['environment']['author_version_differences']
        print('Versions differing from archive declaration: ' + (', '.join(differences) or 'none'), flush=True)
        if args.stage == 'preflight':
            save(output / 'preflight.json', {'passed': True, 'identity_id': identity_id, 'training_performed': False})
            print('Preflight passed; no models trained.', flush=True)
            return
        for protocol in args.protocols:
            definition = config['protocols'][protocol]
            for fold_idx in args.folds:
                tr, va = select_fold_rows(splits[protocol][fold_idx], labels, smoke)
                folder = output / protocol / f'fold{fold_idx}'
                scores = load_completed(folder, identity_id, labels, tr, va)
                if scores is not None:
                    print(f'REUSE {protocol} fold={fold_idx} AUC={scores["ROC-AUC"]:.6f}', flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                started = time.monotonic()
                prob, hard, fit = fit_original(combined[tr], labels[tr], combined[va], definition['params'], config, smoke)
                scores = prediction_metrics(labels[va], prob, hard)
                csv_save(folder / 'predictions.csv', pd.DataFrame({'row_id': va, 'label': labels[va],
                                                                  'probability': prob, 'prediction': hard}))
                save(folder / 'metrics.json', scores)
                save(folder / 'fit.json', fit)
                save(folder / 'complete.json', {'identity_id': identity_id, 'protocol': protocol, 'fold': fold_idx,
                     'train_row_ids': tr.tolist(), 'files': {name: file_hash(folder / name)
                     for name in ('predictions.csv', 'metrics.json', 'fit.json')}})
                print(f'{"SMOKE" if smoke else "RUN"} {protocol} fold={fold_idx} AUC={scores["ROC-AUC"]:.6f} '
                      f'MCC={scores["MCC"]:.6f} seconds={time.monotonic()-started:.1f}', flush=True)
        completed = []
        for protocol in PROTOCOLS:
            for fold_idx in range(5):
                tr, va = select_fold_rows(splits[protocol][fold_idx], labels, smoke)
                scores = load_completed(output / protocol / f'fold{fold_idx}', identity_id, labels, tr, va)
                if scores is not None:
                    completed.append(dict(protocol=protocol, fold=fold_idx, **scores))
        csv_save(output / 'fold_metrics.csv', pd.DataFrame(completed))
        csv_save(output / 'comparison.csv', aggregate(completed, config, smoke))
        requested = {(p, f) for p in args.protocols for f in args.folds}
        available = {(r['protocol'], r['fold']) for r in completed}
        save(output / 'status.json', {'requested_complete': requested <= available,
              'full_budget_complete': len(available) == 15 and not smoke, 'completed_fits': len(available),
              'engineering_smoke': smoke, 'identity_id': identity_id,
              'independent_repeat_verified': False})
        print(f'Completed fits: {len(available)}/15. See comparison.csv; partial/smoke runs do not establish replication.', flush=True)


if __name__ == '__main__':
    main()
