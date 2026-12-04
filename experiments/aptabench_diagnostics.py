"""Direct execution of the archived AptaBench evaluation loop for diagnosis.

Run with an explicit --author-archive and a fresh --output-dir. No tuning or
augmentation. Published assignments and a frozen regenerated aptamer control
are reported separately. This module also supports the isolated Python 3.10
environment used to check the archive's declared library versions.
"""
import argparse
import ast
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as rfg
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Only the sklearn argument-name compatibility adapter, not our training loop.
from src import trainers as _compat
from lightgbm import LGBMClassifier


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def matrix_hash(matrix):
    matrix = np.ascontiguousarray(matrix)
    digest = hashlib.sha256(str((matrix.shape, matrix.dtype.str)).encode())
    digest.update(matrix.tobytes())
    return digest.hexdigest()


def author_namespace(archive, config):
    scope = dict(np=np, Chem=Chem, DataStructs=DataStructs, rfg=rfg,
                 StandardScaler=StandardScaler, LGBMClassifier=LGBMClassifier,
                 roc_auc_score=roc_auc_score, matthews_corrcoef=matthews_corrcoef)
    for filename, names in [('aptamer_encoders.py', ['infer_types_from_sequences', 'onehot_with_type_bit']),
                            ('molecule_encoders.py', ['morgan_fp'])]:
        relative = 'src/encoders/' + filename
        path = archive / relative
        if sha(path) != config['source_sha256'][relative]:
            raise ValueError(f'Unexpected author source: {relative}')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if len(selected) != len(names):
            raise ValueError('Missing original feature functions.')
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), scope)
    path = archive / 'src/models/screening.py'
    if sha(path) != config['source_sha256']['src/models/screening.py']:
        raise ValueError('Unexpected author screening source.')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'screen_lgbm_optuna')
    loops = [n for n in ast.walk(function) if isinstance(n, ast.For)
             and isinstance(n.target, ast.Tuple) and [getattr(v, 'id', '') for v in n.target.elts] == ['tr', 'va']
             and 'roc_scores.append' in ast.unparse(n)]
    if len(loops) != 1:
        raise ValueError('Cannot unambiguously locate original final evaluation loop.')
    original = loops[0]
    loop_hash = hashlib.sha256(ast.dump(original, include_attributes=False).encode()).hexdigest()
    instrumented = copy.deepcopy(original)
    # Preserve the entire original loop; append only an observation hook after
    # fitting, predicting and calculating scores. It cannot affect the model.
    instrumented.body.append(ast.parse('capture(tr, va, clf, scaler, s, yhat, roc, mcc)').body[0])
    program = ast.fix_missing_locations(ast.Module(body=[instrumented], type_ignores=[]))
    return scope, compile(program, str(path), 'exec'), loop_hash


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-archive', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--protocols', nargs='+', choices=['Stratified', 'Aptamer-Disjoint', 'Molecule-Disjoint'],
                        default=['Stratified', 'Aptamer-Disjoint', 'Molecule-Disjoint'])
    parser.add_argument('--split-source', choices=['published', 'regenerated-aptamer'], default='published')
    args = parser.parse_args(argv)
    if args.split_source == 'regenerated-aptamer' and args.protocols != ['Aptamer-Disjoint']:
        parser.error('The frozen regenerated control is defined only for --protocols Aptamer-Disjoint.')
    if len(set(args.protocols)) != len(args.protocols):
        parser.error('Repeated protocols are not permitted.')
    output, archive = args.output_dir.resolve(), args.author_archive.resolve()
    if output.exists():
        raise ValueError('Use a fresh output directory for each independent diagnostic.')
    config = read(ROOT / 'configs/aptabench_reproduction.json')
    if sha(ROOT / 'data/AptaBench_dataset.csv') != config['dataset_sha256']:
        raise ValueError('Original data checksum mismatch.')
    frame = pd.read_csv(ROOT / 'data/AptaBench_dataset.csv').reset_index(drop=True)
    pd.testing.assert_frame_equal(frame, pd.read_csv(archive / 'dataset/AptaBench_dataset.csv').reset_index(drop=True))
    scope, loop, loop_hash = author_namespace(archive, config)
    apt = scope['onehot_with_type_bit'](frame.sequence.tolist()).astype(np.float32)
    mol = scope['morgan_fp'](frame.canonical_smiles.tolist()).astype(np.float32)
    x = np.concatenate([apt, mol], axis=1).astype(np.float32)
    y = frame.label.astype(int).to_numpy()
    versions = {name: importlib.metadata.version(name) for name in
                ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'rdkit')}
    versions['python'] = platform.python_version()
    manifest = {'versions': versions, 'platform': platform.platform(), 'split_source': args.split_source,
                'protocols': args.protocols, 'config': config, 'author_loop_ast_sha256': loop_hash,
                'diagnostic_source_sha256': sha(__file__), 'compatibility_shim_sha256': sha(ROOT / 'src/trainers.py'),
                'feature_sha256': {'aptamer': matrix_hash(apt), 'molecule': matrix_hash(mol), 'combined': matrix_hash(x)}}
    output.mkdir(parents=True)
    save(output / 'manifest.json', manifest)
    np.savez_compressed(output / 'features.npz', aptamer=apt, molecule=mol)
    summaries = []
    folds_record = []
    for protocol in args.protocols:
        definition = config['protocols'][protocol]
        split_path = ROOT / definition['split_file']
        if args.split_source == 'regenerated-aptamer':
            split_path = ROOT / 'data/released_generator/raw_splits.json'
        elif sha(split_path) != definition['split_sha256']:
            raise ValueError('Published split changed.')
        folds = read(split_path)
        if args.split_source == 'published':
            archived = read(archive / 'dataset/splits' / Path(definition['split_file']).name)
            if folds != archived:
                raise ValueError('Local and archived published folds differ.')
        if len(folds) != 5 or sorted(i for f in folds for i in f['val_idx']) != list(range(len(frame))):
            raise ValueError('Incomplete fold partition.')
        for f in folds:
            if sorted(f['train_idx'] + f['val_idx']) != list(range(len(frame))):
                raise ValueError('Invalid train/test assignment.')
        folder = output / protocol
        folder.mkdir()
        save(folder / 'splits.json', folds)
        reference_table = pd.read_csv(archive / definition['reference_csv'], float_precision='round_trip')
        reference = reference_table[(reference_table.aptamer_encoder == 'OneHot') & (reference_table.molecule_encoder == 'MorganFP')].iloc[0]
        if ast.literal_eval(reference.best_params) != definition['params']:
            raise ValueError('Saved hyperparameters do not match the archive.')
        block = []
        started = time.monotonic()
        def capture(tr, va, model, scaler, prob, hard, roc, mcc):
            fold_idx = len(block)
            pred_path = folder / f'fold{fold_idx}_predictions.csv'
            pd.DataFrame({'row_id': va, 'label': y[va], 'probability': prob, 'prediction': hard}).to_csv(
                pred_path, index=False, float_format='%.17g', lineterminator='\n')
            record = {'protocol': protocol, 'fold': fold_idx, 'ROC-AUC': float(roc), 'MCC': float(mcc),
                      'scaler_mean_sha256': matrix_hash(scaler.mean_), 'scaler_scale_sha256': matrix_hash(scaler.scale_),
                      'prediction_sha256': sha(pred_path), 'train_rows': len(tr), 'test_rows': len(va),
                      'params': model.get_params(), 'booster_params': model.booster_.params}
            block.append(record)
            save(folder / f'fold{fold_idx}_record.json', record)
            print(f'{args.split_source} {protocol} fold={fold_idx} AUC={roc:.6f}', flush=True)
        scope.update(X=x, y=y, scale=True, random_state=42, best_params=definition['params'],
                     splits=[(np.array(f['train_idx']), np.array(f['val_idx'])) for f in folds],
                     roc_scores=[], mcc_scores=[], capture=capture)
        exec(loop, scope)
        folds_record.extend(block)
        summaries.append({'protocol': protocol, 'split_source': args.split_source,
                          'ROC-AUC mean': float(np.nanmean(scope['roc_scores'])),
                          'ROC-AUC std': float(np.nanstd(scope['roc_scores'])),
                          'MCC mean': float(np.nanmean(scope['mcc_scores'])),
                          'MCC std': float(np.nanstd(scope['mcc_scores'])),
                          'archive_ROC-AUC mean': definition['reference']['ROC-AUC mean'],
                          'seconds': time.monotonic() - started})
    pd.DataFrame(summaries).to_csv(output / 'summary.csv', index=False, float_format='%.17g', lineterminator='\n')
    save(output / 'status.json', {'complete': True, 'fits': len(folds_record), 'original_loop_executed': True,
         'split_source': args.split_source, 'files': {str(p.relative_to(output)): sha(p)
         for p in sorted(output.rglob('*')) if p.is_file()}})
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
