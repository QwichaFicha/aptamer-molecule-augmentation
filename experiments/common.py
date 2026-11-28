"""Portable inputs, provenance and resumable similarity cache for all studies."""
from contextlib import contextmanager
from difflib import SequenceMatcher
import fcntl
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['row_id','type','sequence','canonical_smiles']
HASHES={'AptaBench_dataset.csv':'24c25fd7b514ff9b86bf14c415abb1888071a2e91a566af498659b96f5885e44',
        'disjoint_aptamer.json':'4f6de8c318fc4e27c4da65416c255141185ff1933eea722372622c38d122b5cd',
        'disjoint_molecule.json':'2461395504ae33c67f2b7cf348b8400700ab965f37fc21f32a3a4186235e774b'}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def provenance():
    from src.benchmark_data import file_sha256
    files=[*ROOT.glob('run_all.py'),*ROOT.glob('configs/*.json'),*ROOT.glob('data/**/*.json'),
           *ROOT.glob('src/*.py'),*ROOT.glob('experiments/**/*.py')]
    return {'source_files':{p.relative_to(ROOT).as_posix():file_sha256(p) for p in sorted(files)},
            'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in
            ('numpy','pandas','scipy','scikit-learn','lightgbm','rdkit','ViennaRNA','torch')}}

def configuration(): return read(ROOT/'configs/benchmark.json')

def inputs():
    from src.benchmark_data import file_sha256,load_dataset
    for name,checksum in HASHES.items():
        path=ROOT/'data'/name
        if not path.exists(): raise FileNotFoundError(f'Missing {path}. See data/README.md.')
        if file_sha256(path)!=checksum: raise ValueError(f'Input checksum mismatch: {path}')
    clean,audit,raw=load_dataset(ROOT/'data/AptaBench_dataset.csv')
    raw=raw[FEATURES+['label']].set_index('row_id',drop=False)
    if raw.index.tolist()!=list(range(6289)): raise ValueError('Published row IDs changed')
    splits={}
    for key,name in [('apt','disjoint_aptamer.json'),('mol','disjoint_molecule.json')]:
        folds=read(ROOT/'data'/name)
        assert [f['fold'] for f in folds]==list(range(5))
        assert sorted(i for f in folds for i in f['val_idx'])==list(raw.index)
        for f in folds: assert sorted(f['train_idx']+f['val_idx'])==list(raw.index)
        splits[key]=folds
    return raw,splits,configuration()

@contextmanager
def lock(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def sequence_matrix(raw,cache_dir=None):
    """Exact directed ratios in first-occurrence order; no hidden external artifact."""
    from src.benchmark_data import digest,file_sha256
    folder=Path(cache_dir) if cache_dir else ROOT/'results/cache'
    sequences=raw.sequence.drop_duplicates().tolist()
    key=digest({'algorithm':'SequenceMatcher-default-directed-raw-v1','sequences':sequences})[:20]
    path=folder/f'sequence_{key}.npz';meta=path.with_suffix('.json')
    with lock(folder):
        if path.exists() and meta.exists():
            record=read(meta)
            if file_sha256(path)!=record['sha256']: raise ValueError('Similarity cache checksum mismatch')
            with np.load(path,allow_pickle=False) as c:
                if c['sequences'].tolist()!=sequences: raise ValueError('Similarity cache order mismatch')
                matrix=c['similarities'].copy()
            if record['complete']:
                assert matrix.shape==(len(sequences),len(sequences)) and np.isfinite(matrix).all()
                return sequences,matrix,path
        else: matrix=np.full((len(sequences),len(sequences)),np.nan)
        def persist(complete):
            tmp=path.with_suffix('.npz.tmp')
            with tmp.open('wb') as h: np.savez_compressed(h,sequences=np.array(sequences),similarities=matrix)
            tmp.replace(path)
            save(meta,{'sha256':file_sha256(path),'complete':complete,'algorithm':'SequenceMatcher-default-directed-raw-v1'})
        for i,a in enumerate(sequences):
            for j in np.flatnonzero(np.isnan(matrix[i])):
                matrix[i,j]=SequenceMatcher(None,a,sequences[int(j)]).ratio()
            if i%100==0:
                print(f'Sequence similarities {i+1}/{len(sequences)}',flush=True)
                persist(False)
        assert np.isfinite(matrix).all() and np.all(np.diag(matrix)==1)
        persist(True)
        return sequences,matrix,path
