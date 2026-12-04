import json

import numpy as np
import pandas as pd
import pytest

from experiments import aptabench_reproduction as replay
from src.author_features import infer_types_from_sequences, morgan_fp, onehot_with_type_bit


def test_original_onehot_type_filtering_truncation_and_layout():
    sequences = ['acgu', 'ACGT', 'ANCG', 'UUUU', '', None]
    actual = onehot_with_type_bit(sequences, max_len=3)
    assert actual.dtype == np.float64 and actual.shape == (6, 13)
    assert infer_types_from_sequences(sequences) == ['RNA', 'DNA', 'DNA', 'RNA', 'DNA', 'DNA']
    expected = np.zeros((6, 13))
    expected[0, [0, 5, 10, 12]] = 1
    expected[1, [0, 5, 10]] = 1
    expected[2, [0, 5, 10]] = 1
    expected[3, [3, 7, 11, 12]] = 1
    np.testing.assert_array_equal(actual, expected)
    assert onehot_with_type_bit(['ACGT']).shape == (1, 865)


def test_original_morgan_matches_equivalent_smiles_and_preserves_invalid_fallback():
    values = morgan_fp(['CCO', 'OCC', 'invalid_smiles'])
    assert values.shape == (3, 1024) and values.dtype == np.uint8
    np.testing.assert_array_equal(values[0], values[1])
    assert values[0].sum() > 0 and values[2].sum() == 0


def test_saved_original_function_bodies_and_protocol_params():
    config = replay.read(replay.CONFIG)
    replay.verify_original_functions(config)
    assert config['protocols']['Aptamer-Disjoint']['params']['num_leaves'] == 127
    assert config['protocols']['Molecule-Disjoint']['params']['n_estimators'] == 244
    assert config['protocols']['Stratified']['params']['n_estimators'] == 495
    altered = dict(config, function_ast_sha256={})
    with pytest.raises(ValueError, match='function bodies changed'):
        replay.verify_original_functions(altered)


def test_published_inputs_keep_all_rows_and_original_feature_width():
    frame, splits = replay.load_inputs(replay.read(replay.CONFIG))
    assert len(frame) == 6289 and set(splits) == set(replay.PROTOCOLS)
    apt, mol, combined = replay.encode_original(frame.iloc[:6])
    assert apt.shape == (6, 865) and mol.shape == (6, 1024) and combined.dtype == np.float32
    changed_type = frame.iloc[:6].copy()
    changed_type['type'] = 'DNA'
    np.testing.assert_array_equal(combined, replay.encode_original(changed_type)[2])


def test_split_validation_rejects_row_leakage():
    labels = np.array([0, 1] * 5)
    folds = [{'fold': f, 'train_idx': [i for i in range(10) if i not in (2*f, 2*f+1)],
              'val_idx': [2*f, 2*f+1]} for f in range(5)]
    replay.validate_splits(folds, labels)
    folds[0]['train_idx'][0] = 0
    with pytest.raises(ValueError, match='partition'):
        replay.validate_splits(folds, labels)


def test_fit_uses_train_only_scaler_exact_params_no_weights_or_eval_set(monkeypatch):
    from src import trainers as _compat
    import lightgbm
    observed = {}
    class FakeClassifier:
        def __init__(self, **params):
            observed['params'] = params
            self.booster_ = type('Booster', (), {'params': params})()
        def fit(self, x, y, **kwargs):
            observed['train'] = x.copy()
            observed['fit_kwargs'] = kwargs
        def predict_proba(self, x):
            observed['test'] = x.copy()
            return np.tile([.25, .75], (len(x), 1))
        def predict(self, x):
            return np.ones(len(x), dtype=int)
        def get_params(self):
            return observed['params']
    monkeypatch.setattr(lightgbm, 'LGBMClassifier', FakeClassifier)
    config = replay.read(replay.CONFIG)
    saved = config['protocols']['Aptamer-Disjoint']['params']
    original = saved.copy()
    train = np.array([[0., 2.], [2., 4.]], dtype=np.float32)
    test = np.array([[101., 103.]], dtype=np.float32)
    p, h, metadata = replay.fit_original(train, np.array([0, 1]), test, saved, config)
    np.testing.assert_array_equal(observed['train'], [[-1., -1.], [1., 1.]])
    np.testing.assert_array_equal(observed['test'], [[100., 100.]])
    assert not observed['fit_kwargs']
    assert observed['params'] == dict(saved, random_state=42, n_jobs=2, verbosity=-1)
    assert saved == original and metadata['sample_weight'] is None
    assert p.tolist() == [.75] and h.tolist() == [1]
    replay.fit_original(train, np.array([0, 1]), test, saved, config, smoke=True)
    assert observed['params']['n_estimators'] == 8 and saved == original


def test_smoke_uses_only_the_requested_side_of_a_fold():
    labels = np.array([0, 1] * 150)
    fold = {'train_idx': list(range(200)), 'val_idx': list(range(200, 300))}
    tr, va = replay.select_fold_rows(fold, labels, True)
    assert len(tr) == len(va) == 96 and set(tr).isdisjoint(va)
    assert set(tr) <= set(fold['train_idx']) and set(va) <= set(fold['val_idx'])
    assert np.bincount(labels[tr]).tolist() == [48, 48]


def test_partial_and_smoke_results_cannot_be_reported_as_replication():
    config = replay.read(replay.CONFIG)
    cells = [dict(protocol='Stratified', fold=f, **{'ROC-AUC': .5+.05*f, 'MCC': .1, 'AP': .6, 'F1': .5})
             for f in range(5)]
    partial = replay.aggregate(cells[:1], config, False).iloc[0]
    assert not partial['full_five_fold_comparison'] and pd.isna(partial['ROC-AUC mean difference'])
    full = replay.aggregate(cells, config, False).iloc[0]
    assert full['full_five_fold_comparison']
    assert full['ROC-AUC std'] == pytest.approx(np.std([.5, .55, .6, .65, .7], ddof=0))
    assert pd.isna(replay.aggregate(cells, config, True).iloc[0]['ROC-AUC mean difference'])


def test_completed_artifacts_detect_corruption_and_wrong_evaluation_rows(tmp_path):
    labels = np.array([0, 1, 0, 1])
    tr, va = np.array([0, 1]), np.array([2, 3])
    pred = pd.DataFrame({'row_id': va, 'label': labels[va], 'probability': [.12345678901234567, .9], 'prediction': [0, 1]})
    replay.csv_save(tmp_path / 'predictions.csv', pred)
    replay.save(tmp_path / 'metrics.json', replay.prediction_metrics(labels[va], pred.probability.to_numpy(), pred.prediction.to_numpy()))
    replay.save(tmp_path / 'fit.json', {})
    marker = {'identity_id': 'identity', 'train_row_ids': tr.tolist(),
              'files': {name: replay.file_hash(tmp_path / name) for name in ('predictions.csv', 'metrics.json', 'fit.json')}}
    replay.save(tmp_path / 'complete.json', marker)
    assert replay.load_completed(tmp_path, 'identity', labels, tr, va)['ROC-AUC'] == 1.
    with pytest.raises(ValueError, match='evaluation rows'):
        replay.load_completed(tmp_path, 'identity', labels, tr, va[::-1])
    (tmp_path / 'metrics.json').write_text('{}')
    with pytest.raises(ValueError, match='Corrupt'):
        replay.load_completed(tmp_path, 'identity', labels, tr, va)
