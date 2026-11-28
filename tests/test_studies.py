"""Scientific invariants shared by the portable experiment entry points."""
import numpy as np
import pandas as pd
import pytest
from difflib import SequenceMatcher
from experiments.directed.core import common_budget,select_parents,eligible_parents
from experiments.directed.runner import train_scores
from experiments.directed.evaluate import contrasts,metrics
from experiments.common import FEATURES,sequence_matrix
from experiments.splits import author_groups
from src.author_splits import _cluster_sequences

def test_public_entry_point_help_from_another_working_directory(tmp_path):
    import subprocess,sys
    from experiments.common import ROOT
    result=subprocess.run([sys.executable,str(ROOT/'run_all.py'),'--help'],cwd=tmp_path,
                          capture_output=True,text=True)
    assert result.returncode==0
    for study in ('shift','split-audit','novelty','directed'): assert study in result.stdout

def test_train_scores_ignore_every_heldout_matrix_entry():
    frame=pd.DataFrame({'row_id':[0,1,2],'type':['DNA']*3,'sequence':['AAA','CCC','GGG'],'canonical_smiles':['C']*3})
    names=['AAA','CCC','GGG','TTT']
    matrix=np.array([[1,.9,.2,.3],[.9,1,.2,.3],[.2,.2,1,.3],[.3,.3,.3,1.]])
    expected=train_scores(frame[FEATURES],names,matrix)
    matrix[3,:]=np.nan;matrix[:,3]=np.nan
    pd.testing.assert_frame_equal(expected,train_scores(frame[FEATURES],names,matrix))
    assert expected.set_index('sequence').loc['GGG','weight']>expected.set_index('sequence').loc['AAA','weight']

def test_fixed_class_budget_random_control_and_selection_order():
    pool=pd.DataFrame({'candidate_id':[f'c{i:03}' for i in range(60)],
        'parent_sequence':np.tile(np.repeat(['AAA','CCC','GGG'],10),2),'label':np.repeat([0,1],30)})
    scores=pd.DataFrame({'sequence':['AAA','CCC','GGG'],'weight':[1.,1.,5.]})
    budget=common_budget({'SeqAug':pool,'DualAug':pool.iloc[:-4]})
    assert budget=={0:15,1:13}
    for policy in ('ordinary','random','directed'):
        result=select_parents(pool,scores,budget,policy,42)
        assert result.groupby('label').size().to_dict()==budget and result.candidate_id.is_unique
        pd.testing.assert_frame_equal(result,select_parents(pool.sample(frac=1,random_state=10),scores,budget,policy,42))
    tied=scores.assign(weight=3.)
    pd.testing.assert_frame_equal(select_parents(pool,tied,budget,'random',42),select_parents(pool,tied,budget,'directed',42))

def test_conflicting_UT_equivalent_parents_are_excluded():
    frame=pd.DataFrame({'row_id':[0,1],'type':['RNA']*2,'sequence':['UUU','TTT'],'canonical_smiles':['C']*2,'label':[0,1]})
    assert eligible_parents(frame).empty

def test_fresh_similarity_cache_has_exact_direction_and_detects_corruption(tmp_path):
    raw=pd.DataFrame({'sequence':['TIDE','DIET','TTTT','TIDE']})
    names,matrix,path=sequence_matrix(raw,tmp_path)
    assert names==['TIDE','DIET','TTTT']
    for i,a in enumerate(names):
        for j,b in enumerate(names): assert matrix[i,j]==SequenceMatcher(None,a,b).ratio()
    assert matrix[0,1]!=matrix[1,0]
    assert np.array_equal(matrix,sequence_matrix(raw,tmp_path)[1])
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'): sequence_matrix(raw,tmp_path)

def test_author_grouping_preserves_source_order_and_components():
    strings=['AAAA','AAAT','CCCC','CCCG','GGGG','AAAA']
    names=list(dict.fromkeys(strings))
    matrix=np.array([[SequenceMatcher(None,a,b).ratio() for b in names] for a in names])
    mapping=author_groups(pd.DataFrame({'sequence':strings}),names,matrix)
    assert [mapping[s] for s in names]==_cluster_sequences(names).tolist()

def test_missing_far_group_and_paired_contrast_signs():
    assert metrics(np.array([]),np.array([]))['roc_auc'] is None
    cells=[dict(fold=0,seed=42,subset='published',level='far',arm='Baseline',roc_auc=.5)]
    for mode in ('SeqAug','DualAug'):
        cells.extend(dict(fold=0,seed=42,subset='published',level='far',arm=f'{p}_{mode}',roc_auc=v)
                     for p,v in [('ordinary',.6),('random',.65),('directed',.7)])
    assert np.allclose(contrasts(pd.DataFrame(cells)).delta_roc_auc,[.2,.1,.05,.2,.1,.05])

def test_summary_averages_seeds_within_folds_and_excludes_partial_folds(tmp_path,capsys):
    from experiments.common import save,read
    from experiments.directed.evaluate import summarize
    from experiments.directed.io_utils import ARMS
    for fold,seeds in [(0,(42,43,44)),(1,(42,43,44)),(2,(42,))]:
        for seed in seeds:
            folder=tmp_path/f'fold{fold}'/f'seed{seed}'
            base=.5+fold*.1
            cells=[dict(fold=fold,seed=seed,subset='published',level='far',arm=arm,
                        roc_auc=base+(.1 if arm!='Baseline' else 0),average_precision=.5,
                        f1=.5,mcc=.1,gain_roc_auc=.1 if arm!='Baseline' else 0) for arm in ARMS]
            save(folder/'complete.json',{'fold':fold,'seed':seed,'smoke':True,'files':{}})
            save(folder/'evaluation.json',{'cells':cells,'collisions':{},'files':{}})
            save(folder/'selection.json',{'selection_diagnostics':{}})
    summarize(tmp_path,smoke=True)
    summary=pd.read_csv(tmp_path/'summary_metrics.csv')
    assert summary.available_folds.eq(2).all()
    assert summary.loc[summary.arm.eq('Baseline'),'mean_auc'].iloc[0]==pytest.approx(.55)
    assert read(tmp_path/'status.json')['folds_with_all_three_seeds']==[0,1]
    assert not read(tmp_path/'status.json')['complete']
