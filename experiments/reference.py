"""Create the v2 data/split reference from inputs, without prerequisite model runs."""
from .common import ROOT,configuration,inputs,lock,provenance,read,save
from src.benchmark_data import load_dataset,entity_groups,build_splits,digest,file_sha256

def prepare_reference():
    import pandas as pd
    from src.benchmark import environment_manifest
    inputs()  # Validate the published dataset and split checksums.
    config=configuration()
    identity={'config':config,'runtime':provenance(),'dataset':file_sha256(ROOT/'data/AptaBench_dataset.csv')}
    folder=ROOT/'results/reference'/digest(identity)[:20]
    with lock(folder):
        if (folder/'ready.json').exists():
            for name,checksum in read(folder/'ready.json')['files'].items():
                if file_sha256(folder/name)!=checksum: raise ValueError(f'Corrupt reference: {name}')
            return folder
        clean,audit,_=load_dataset(ROOT/'data/AptaBench_dataset.csv')
        groups=entity_groups(clean,.8,.8)
        splits,stats=build_splits(clean,groups,5,42)
        serialized={p:[{'fold':f,'train_idx':tr.tolist(),'test_idx':te.tolist(),
            'train_row_ids':clean.iloc[tr].row_id.tolist(),'test_row_ids':clean.iloc[te].row_id.tolist()}
            for f,(tr,te) in enumerate(values)] for p,values in splits.items()}
        save(folder/'splits.json',serialized)
        save(folder/'audit.json',audit)
        pd.DataFrame({'row_id':clean.row_id,**groups}).to_csv(folder/'groups.csv',index=False)
        clean.to_csv(folder/'clean_dataset.csv',index=False)
        pd.DataFrame(stats).to_csv(folder/'fold_statistics.csv',index=False)
        save(folder/'manifest.json',{'config':config,'dataset_sha256':audit['dataset_sha256'],
             'splits_sha256':digest(serialized),'environment':environment_manifest()})
        names=['splits.json','groups.csv','clean_dataset.csv','manifest.json','audit.json','fold_statistics.csv']
        save(folder/'ready.json',{'training_performed':False,'files':{n:file_sha256(folder/n) for n in names}})
    return folder
