"""Controlled data/split attribution, author-allocation diagnostics and split-seed robustness."""
import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold,GroupKFold
from .common import ROOT,FEATURES,inputs,configuration,sequence_matrix,lock,provenance,read,save
from .reference import prepare_reference
from src.benchmark_data import load_dataset,UnionFind,sequence_key,edit_distance,digest,file_sha256
from src.benchmark_models import fit_predict,metrics

VARIANTS=('A','B','C','D','E','F')

def author_groups(frame,sequences,similarity):
    """Exact author comparison direction: first occurrence i versus later j, i<j."""
    unique=frame.sequence.drop_duplicates().tolist()
    index={s:i for i,s in enumerate(sequences)}
    sub=similarity[np.ix_([index[s] for s in unique],[index[s] for s in unique])]
    uf=UnionFind(len(unique))
    for i in range(len(unique)):
        for j in np.flatnonzero(sub[i,i+1:]>=.8)+i+1: uf.union(i,int(j))
    labels={};mapping={}
    for i,s in enumerate(unique):
        root=uf.root(i)
        if root not in labels: labels[root]=len(labels)
        mapping[s]=labels[root]
    return mapping

def description(values):
    values=np.asarray(values,dtype=float)
    return {'n':len(values),'min':float(values.min()),'median':float(np.median(values)),
            'mean':float(values.mean()),'q25':float(np.quantile(values,.25)),
            'q75':float(np.quantile(values,.75)),'max':float(values.max())}

def group_summary(frame,mapping,normalize=False):
    key=sequence_key if normalize else lambda s:s
    unique=Counter(mapping[key(s)] for s in {key(s) for s in frame.sequence})
    counts=Counter(mapping[key(s)] for s in frame.sequence)
    return {'clusters':len(unique),'unique_sequence_sizes':description(list(unique.values())),
            'interaction_sizes':description(list(counts.values())),
            'size_histogram':dict(sorted(Counter(unique.values()).items())),
            'memberships':mapping}

def allocate(frame,groups,seed):
    return [{'fold':i,'train':frame.iloc[tr].row_id.tolist(),'test':frame.iloc[te].row_id.tolist()}
        for i,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(frame,frame.label,groups))]

def old_rows(folds):
    return [{'fold':f['fold'],'train':sorted(f['train_idx']),'test':sorted(f['val_idx'])} for f in folds]

def allocation_controls(raw,mapping,published):
    members={}
    for seq,g in mapping.items(): members.setdefault(g,[]).append(seq)
    rank={s:i for i,s in enumerate(sorted(mapping))}
    encodings={'numeric_id':{g:g for g in members},'string_id':{g:str(g) for g in members},
        'v2_style':{g:f'seq-{min(rank[s] for s in ss)}' for g,ss in members.items()},
        'min_sequence':{g:min(ss) for g,ss in members.items()},
        'min_sequence_rank':{g:min(rank[s] for s in ss) for g,ss in members.items()}}
    truth=[set(f['test']) for f in published];result=[]
    def assess(name,folds):
        sets=[set(raw.iloc[te].row_id) for tr,te in folds]
        best=max(sum(len(sets[i]&truth[j]) for i,j in enumerate(perm)) for perm in permutations(range(5)))
        result.append({'control':name,'test_sizes':[len(s) for s in sets],
            'same_numbered_folds':sets==truth,'same_partition_any_numbering':best==len(raw),
            'maximum_matching_rows':best})
    for name,encoding in encodings.items():
        groups=[encoding[mapping[s]] for s in raw.sequence]
        assess('GroupKFold/'+name,GroupKFold(5).split(raw,raw.label,groups))
    for shuffle in (False,True):
        options={'shuffle':shuffle}
        if shuffle: options['random_state']=42
        assess(f'StratifiedGroupKFold/shuffle={shuffle}',StratifiedGroupKFold(5,**options).split(raw,raw.label,raw.sequence.map(mapping)))
    return result

def normalized_matrix(raw,folder):
    sequences=sorted({sequence_key(s) for s in raw.sequence})
    path=folder/'levenshtein.npz';meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        assert file_sha256(path)==read(meta)['sha256']
        with np.load(path) as cache:
            assert cache['sequences'].tolist()==sequences
            matrix=cache['similarities'].copy()
    else:
        matrix=np.eye(len(sequences))
        for i,a in enumerate(sequences):
            for j in range(i):
                matrix[i,j]=matrix[j,i]=1-edit_distance(a,sequences[j])/max(len(a),len(sequences[j]))
            if i%200==0: print(f'Levenshtein similarities {i}/{len(sequences)}',flush=True)
        np.savez_compressed(path,sequences=np.array(sequences),similarities=matrix)
        save(meta,{'sha256':file_sha256(path)})
    return {s:i for i,s in enumerate(sequences)},matrix

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['plan','audit','run','robustness','regenerate-author'],default='plan')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/split_audit')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    p.add_argument('--split-seeds',nargs='+',type=int,default=[42,43,44,45,46])
    a=p.parse_args(argv)
    if any(len(v)!=len(set(v)) for v in (a.variants,a.folds,a.split_seeds)): p.error('Duplicate values')
    with lock(a.output_dir):
        raw,published,cfg=inputs();raw=raw.reset_index(drop=True)
        clean,curation,_=load_dataset(ROOT/'data/AptaBench_dataset.csv')
        clean=clean[FEATURES+['label']].sort_values('row_id').reset_index(drop=True)
        if a.stage=='plan':
            save(a.output_dir/'plan.json',{'variants':list(VARIANTS),'rows':{'raw':len(raw),'clean':len(clean)},
                'baseline_fits':len(a.variants)*len(a.folds),'robustness_fits':2*len(a.split_seeds)*len(a.folds),
                'model':'LightGBM','model_seed':42,'config':cfg,'training_performed':False})
            print('Plan saved; no clustering or training.');return
        ident={'runtime':provenance(),'config':cfg,'input_hashes':curation['dataset_sha256']}
        if (a.output_dir/'identity.json').exists() and read(a.output_dir/'identity.json')!=ident:
            raise ValueError('Source/environment changed; use a separate output directory')
        save(a.output_dir/'identity.json',ident)
        sequences,sm,_=sequence_matrix(raw)
        mappings={k:author_groups(df,sequences,sm) for k,df in [('raw',raw),('clean',clean)]}
        save(a.output_dir/'author_clusters.json',{k:group_summary(df,mappings[k]) for k,df in [('raw',raw),('clean',clean)]})
        if a.stage=='regenerate-author':
            import importlib.metadata as md
            from src import author_splits
            expected={'numpy':'2.2.6','pandas':'2.3.3','scipy':'1.15.3','scikit-learn':'1.7.2'}
            if any(md.version(k)!=v for k,v in expected.items()):
                raise ValueError('Use the separate pinned author environment in requirements-author.txt')
            author_splits._cluster_sequences=lambda seqs,threshold=.8: np.array([active[s] for s in seqs])
            for key,df in [('raw',raw),('clean',clean)]:
                active=mappings[key]
                regenerated=[{'fold':i,'train_idx':df.iloc[tr].row_id.tolist(),'val_idx':df.iloc[te].row_id.tolist()}
                    for i,(tr,te) in enumerate(author_splits.disjoint_aptamer_splits(df))]
                assert regenerated==read(ROOT/f'data/released_generator/{key}_splits.json')
                save(a.output_dir/(key+'_regenerated.json'),regenerated)
            return
        ref=prepare_reference();saved_groups=pd.read_csv(ref/'groups.csv')
        assert saved_groups.row_id.tolist()==clean.row_id.tolist()
        rank={s:i for i,s in enumerate(sorted(mappings['clean']))};roots={}
        for s,g in mappings['clean'].items(): roots[g]=min(roots.get(g,len(rank)),rank[s])
        dgroups=np.array([f"seq-{roots[mappings['clean'][s]]}" for s in clean.sequence])
        cgroups=saved_groups['Aptamer-Disjoint'].to_numpy()
        original=old_rows(published['apt']);keep=set(clean.row_id)
        variants={'A':(raw,original),
            'B':(clean,[dict(f,train=[i for i in f['train'] if i in keep],test=[i for i in f['test'] if i in keep]) for f in original]),
            'C':(clean,allocate(clean,cgroups,42)), 'D':(clean,allocate(clean,dgroups,42)),
            'E':(clean,old_rows(read(ROOT/'data/released_generator/clean_splits.json'))),
            'F':(raw,old_rows(read(ROOT/'data/released_generator/raw_splits.json')))}
        v2map=dict(zip(clean.sequence.map(sequence_key),cgroups))
        save(a.output_dir/'v2_clusters.json',group_summary(clean,v2map,True))
        save(a.output_dir/'curation.json',curation)
        save(a.output_dir/'splits.json',{k:s for k,(df,s) in variants.items()})
        save(a.output_dir/'allocation_controls.json',allocation_controls(raw,mappings['raw'],original))
        idx={s:i for i,s in enumerate(sequences)}
        li,lm=normalized_matrix(raw,a.output_dir)
        cases=[(name,42,df,f) for name,(df,fs) in variants.items() if name in a.variants for f in fs if f['fold'] in a.folds]
        if a.stage=='robustness':
            cases=[(name,seed,clean,f) for seed in a.split_seeds for name,g in [('C',cgroups),('D',dgroups)]
                   for f in allocate(clean,g,seed) if f['fold'] in a.folds]
        diagnostics=[];results=[];neighbors=[]
        for name,seed,df,fold in cases:
            indexed=df.set_index('row_id',drop=False)
            train=indexed.loc[sorted(fold['train'])].reset_index(drop=True)
            test=indexed.loc[sorted(fold['test'])].reset_index(drop=True)
            assert set(train.row_id).isdisjoint(test.row_id) and set(train.row_id)|set(test.row_id)==set(df.row_id)
            record={'variant':name,'split_seed':seed,'fold':fold['fold']}
            for side,part in [('train',train),('test',test)]:
                record[side]={'rows':len(part),'positive':int(part.label.sum()),'negative':int(part.label.eq(0).sum()),
                              'unique_sequences':part.sequence.nunique(),'RNA':int(part.type.eq('RNA').sum())}
            tr=sorted(set(zip(train.type,train.sequence)));te=sorted(set(zip(test.type,test.sequence)))
            for metric,index,matrix,normalize in [('SequenceMatcher',idx,sm,False),('Levenshtein_UT',li,lm,True)]:
                norm=sequence_key if normalize else lambda s:s
                sub=matrix[np.ix_([index[norm(s)] for t,s in te],[index[norm(s)] for t,s in tr])]
                for same_type in (False,True):
                    scores=sub.copy()
                    if same_type: scores[np.array([t for t,s in te])[:,None]!=np.array([t for t,s in tr])[None,:]]=-1
                    best=scores.argmax(axis=1);values=scores[np.arange(len(te)),best]
                    assert (values>=0).all()
                    definition=metric+('_same_type' if same_type else '_any_type')
                    record[definition]={**description(values),'no_neighbor_ge':{str(t):float(np.mean(values<t-1e-12)) for t in (.8,.7,.6)}}
                    neighbors.extend(dict(variant=name,split_seed=seed,fold=fold['fold'],metric=definition,
                        test_type=t,test_sequence=s,neighbor_type=tr[int(j)][0],neighbor_sequence=tr[int(j)][1],similarity=float(v))
                        for (t,s),j,v in zip(te,best,values))
            diagnostics.append(record)
            if a.stage in ('run','robustness'):
                path=a.output_dir/f'trials/{name}_s{seed}_f{fold["fold"]}.json'
                if path.exists():
                    fitted=read(path);assert fitted['row_ids']==test.row_id.tolist() and fitted['train_row_ids']==train.row_id.tolist()
                    pred=np.array(fitted['predictions'])
                else:
                    pred,training=fit_predict(train,test[FEATURES],'LightGBM',42,cfg)
                    fitted={'variant':name,'split_seed':seed,'fold':fold['fold'],'row_ids':test.row_id.tolist(),
                        'train_row_ids':train.row_id.tolist(),'labels':test.label.tolist(),'predictions':pred.tolist(),'training':training}
                    save(path,fitted)
                results.append(dict(variant=name,split_seed=seed,fold=fold['fold'],**metrics(test.label,pred)))
                print(f'{name} split_seed={seed} fold={fold["fold"]}: AUC={results[-1]["ROC-AUC"]:.6f}',flush=True)
        save(a.output_dir/f'{a.stage}_diagnostics.json',diagnostics)
        pd.DataFrame(neighbors).to_csv(a.output_dir/f'{a.stage}_nearest_neighbors.csv',index=False)
        if results:
            table=pd.DataFrame(results);table.to_csv(a.output_dir/f'{a.stage}_metrics.csv',index=False)
            table.groupby(['variant','split_seed'])['ROC-AUC'].agg(['mean','std','count']).to_csv(a.output_dir/f'{a.stage}_summary.csv')
            if a.stage=='robustness':
                means=table.groupby(['variant','split_seed'])['ROC-AUC'].mean().unstack('variant')
                means['C_minus_D']=means.C-means.D;means.to_csv(a.output_dir/'robustness_contrasts.csv')
            if a.stage=='run' and {'A','B'}<=set(a.variants):
                common=[]
                for f in a.folds:
                    ap=read(a.output_dir/f'trials/A_s42_f{f}.json');bp=read(a.output_dir/f'trials/B_s42_f{f}.json')
                    positions={r:i for i,r in enumerate(ap['row_ids'])};ix=[positions[r] for r in bp['row_ids']]
                    ac=metrics(np.array(ap['labels'])[ix],np.array(ap['predictions'])[ix]);bc=metrics(bp['labels'],bp['predictions'])
                    common.append({'fold':f,'A_on_B_test':ac,'B':bc,'delta_auc':bc['ROC-AUC']-ac['ROC-AUC']})
                save(a.output_dir/'common_test_curation.json',common)
        save(a.output_dir/(a.stage+'_status.json'),{'complete':True,'cases':len(cases),'fits':len(results),
             'request':{'variants':a.variants,'folds':a.folds,'split_seeds':a.split_seeds},
             'historical_published_generator_reconstruction':False})

if __name__=='__main__': main()
