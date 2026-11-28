import copy
import json
import numpy as np
import pandas as pd
import pytest
from experiments.shift import core, runner

def frame(n=24):
    # Independent typed sequences and sufficiently diverse acyclic molecules.
    rng = np.random.default_rng(17)
    mols = ['CCO','CCN','CCF','CCCl','CCBr','COC','CNC','CC(=O)O',
            'CC#N','C=CC','CC(C)O','CC(C)N','CCCCl','COCCO','C1CC1','C1CCC1',
            'c1ccccc1','c1ccncc1','CCS','CNC=O','CC(=O)N','OCCN','NCCN','CCCCF']
    return pd.DataFrame({'row_id': list(range(n)), 'type': ['DNA']*n,
            'sequence': [''.join(rng.choice(list('ACGT'), 24)) for _ in range(n)],
            'canonical_smiles': mols[:n], 'label': [i % 2 for i in range(n)]})

def episodes():
    return [{'episode_id':str(i), 'z':[i/8,1-i/8],
             'auc':{'none':.6,'sequence':.65,'molecule':.61,'dual':.59}} for i in range(9)]

def test_shift_invariance_and_label_rejection():
    df = core.features_only(frame())
    r = core.shift_report(df, df)
    assert r['z'] == [0.,0.]
    duplicated = pd.concat([df,df.assign(row_id=df.row_id+100)],ignore_index=True)
    assert core.shift_report(duplicated.sample(frac=1,random_state=3), duplicated)['z'] == r['z']
    with pytest.raises(ValueError): core.shift_report(frame(), df)
    with pytest.raises(ValueError): core.shift_report(df.iloc[:0], df)
    with pytest.raises(ValueError): core.shift_report(df.assign(sequence='BAD'),df)

def test_dna_rna_not_identical_and_missing_type():
    df=core.features_only(frame(4))
    target=df.assign(row_id=df.row_id+100, type='RNA',sequence=df.sequence.str.replace('T','U'))
    r=core.shift_report(df,target)
    assert r['z'][0] == 1 and r['sequence']['missing_reference_type']==4

@pytest.mark.parametrize('gains,expected', [([0,0,0,0],'none'),([0,-.1,-.2,-.3],'none'),
     ([0,.1,.1,.1],'sequence'),([0,0,.2,.2],'molecule'),([0,0,0,.01],'dual')])
def test_tie_and_nonpositive(gains,expected):
    assert core.choose(gains)==expected

def test_policy_order_and_no_target_fit():
    e=episodes()
    a=core.fit_policy(e)
    assert a==core.fit_policy(list(reversed(e)))
    before=copy.deepcopy(a)
    assert core.decide(a,[.2,.8])['shift_aware']=='sequence'
    core.decide(a,[1,1])
    assert a==before
    with pytest.raises(ValueError): core.decide(a,[float('nan'),0])
    with pytest.raises(ValueError): core.fit_policy(e[:2])

def test_constant_features_fallback():
    e=episodes()
    for r in e:r['z']=[0.,0.]
    d=core.decide(core.fit_policy(e),[.3,.7])
    assert d['constant_features_fallback'] and d['shift_aware']==d['without_shift']

def test_real_inner_planner_partitions():
    df=frame()
    plan=runner.inner_plan(df, [100,101])
    assert len(plan['episodes'])==9
    for e in plan['episodes']:
        tr,va=set(e['train_row_ids']),set(e['validation_row_ids'])
        assert not tr & va and tr|va==set(df.row_id)
        assert set(df.set_index('row_id').loc[list(tr)].label)=={0,1}
        assert set(df.set_index('row_id').loc[list(va)].label)=={0,1}
    with pytest.raises(ValueError): runner.inner_plan(df,[0])

def test_full_selection_contract_resume_and_tamper(tmp_path,monkeypatch):
    train=frame(12)
    target=core.features_only(frame(4)).assign(row_id=np.arange(100,104))
    # Tiny hand-authored stratified tasks isolate orchestration. The actual group
    # planner and actual training are exercised separately, not mocked here.
    plan={'episodes':[{'episode_id':f'Stratified/{i}','protocol':'Stratified',
           'train_row_ids':[j for j in range(12) if j//4!=i],
           'validation_row_ids':list(range(i*4,(i+1)*4))} for i in range(3)]}
    target['sequence']=['ACGT'*5+'AA','ACGT'*5+'CC','ACGT'*5+'GG','ACGT'*5+'TT']
    class Guard:
        def __init__(self,data,*args):core.require_features(data)
        def rejection(self,row):return None
    monkeypatch.setattr(runner,'LeakageGuard',Guard)
    def materialize(tr,c,seed,guard,cfg):
        assert set(tr.columns)==set(core.TRAIN_COLUMNS)
        return tr,{'accepted_rows':0},pd.DataFrame()
    monkeypatch.setattr(runner,'materialize_training',materialize)
    fits=[]
    def fit(tr,tf,model,seed,cfg):
        core.require_features(tf)
        assert not set(tr.row_id)&set(tf.row_id)
        fits.append((model,len(tr)))
        return np.linspace(.15,.85,len(tf)),{'stub':True}
    monkeypatch.setattr(runner,'fit_predict',fit)
    args=(train,target,plan,'Aptamer-Disjoint',0,['LightGBM'],42,{},'test-code')
    d,p=runner.run_block(*args,tmp_path/'a')
    count=len(fits)
    assert count==16
    assert (tmp_path/'a/decisions.json').is_file()
    report_a=runner.evaluate_outer(d,p,[0,0,1,1],list(target.row_id))
    report_b=runner.evaluate_outer(d,p,[1,1,0,0],list(target.row_id))
    with pytest.raises(ValueError,match='row order'):
        runner.evaluate_outer(d,p,[0,0,1,1],list(reversed(target.row_id)))
    assert report_a['LightGBM']['fixed']!=report_b['LightGBM']['fixed']
    assert report_a['LightGBM']['selected']==report_b['LightGBM']['selected']
    before=(tmp_path/'a/decisions.json').read_bytes()
    d2,p2=runner.run_block(*args,tmp_path/'a')
    assert len(fits)==count and d2==d
    assert before==(tmp_path/'a/decisions.json').read_bytes()
    for a in core.ACTIONS:assert np.array_equal(p['LightGBM'][a]['predictions'],p2['LightGBM'][a]['predictions'])
    # Resume must reject corruption, rather than silently retrain or reuse it.
    path=next((tmp_path/'a/trials').glob('*.predictions.csv'))
    path.write_text(path.read_text()+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='Corrupt'):runner.run_block(*args,tmp_path/'a')

def test_labels_and_metadata_never_enter_trials(tmp_path):
    df=frame(4)
    with pytest.raises(ValueError,match='feature-only'):
        runner.trials(df,df,'Stratified',('x',),['LightGBM'],42,{},'x',tmp_path)

def test_cli_is_safe_by_default():
    assert runner.parser().parse_args(['--output-dir','example']).stage=='preflight'

def test_actual_guard_rejects_real_entity_overlap(tmp_path):
    train=frame(4)
    target=core.features_only(train).assign(row_id=lambda x:x.row_id+100)
    with pytest.raises(ValueError,match='held-out guard'):
        runner.trials(train,target,'Aptamer-Disjoint',('x',),['LightGBM'],42,{},'x',tmp_path)

def test_target_metadata_rejected():
    f=core.features_only(frame(4))
    with pytest.raises(ValueError):core.shift_report(f,f.assign(protocol='Aptamer-Disjoint'))

def test_fingerprint_equality_is_not_molecule_identity(monkeypatch):
    f=core.features_only(frame(4))
    target=f.assign(row_id=f.row_id+100,canonical_smiles='CCCCN')
    constant=core.molecule_info('CCO')
    monkeypatch.setattr(core,'molecule_info',lambda _:constant)
    report=core.shift_report(f,target)['molecule']
    assert report['zero_distance_fraction']==1.0
    assert report['exact_overlap_fraction']==0.0

def test_local_policy_can_differ_from_constant_selector():
    e=[]
    for i in range(6):
        near=i<3
        e.append({'episode_id':str(i),'z':[0.,0.] if near else [1.,1.],
                  'auc':{'none':.5,'sequence':.8 if near else .1,
                         'molecule':.6 if near else .9,'dual':.5}})
    d=core.decide(core.fit_policy(e),[0.,0.])
    assert d['shift_aware']=='sequence' and d['without_shift']=='molecule'

def test_output_folders_do_not_change_runtime_identity(monkeypatch):
    monkeypatch.setattr(runner,'environment_manifest',lambda:{'source_files':{'a':'hash'},'python':'3.12','git_status':'?? output_a/'})
    a,sa=runner.runtime_identity()
    monkeypatch.setattr(runner,'environment_manifest',lambda:{'source_files':{'a':'hash'},'python':'3.12','git_status':'?? output_b/'})
    b,sb=runner.runtime_identity()
    assert a==b and sa!=sb and 'source_files' in a
