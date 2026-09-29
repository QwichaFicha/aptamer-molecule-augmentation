import numpy as np
import torch
from itertools import product
from sklearn.feature_extraction.text import CountVectorizer
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from transformers import AutoTokenizer, AutoModel

MAX_LEN = 150
NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'U': 3, 'N': 4}
AA_GROUP_MAP = {
    "A": "1", "G": "1", "V": "1",
    "I": "2", "L": "2", "F": "2", "P": "2",
    "Y": "3", "M": "3", "T": "3", "S": "3",
    "H": "4", "N": "4", "Q": "4", "W": "4",
    "R": "5", "K": "5",
    "D": "6", "E": "6",
    "C": "7",
}

def seq_to_onehot_spatial(seq: str, max_len: int = MAX_LEN) -> np.ndarray:
    """Encodes sequence into a spatial (6, max_len) tensor for 1D-CNN and Cross-Attention."""
    arr = np.zeros((6, max_len), dtype=np.float32)
    is_rna = 1.0 if "U" in str(seq).upper() else 0.0
    for i, ch in enumerate((seq or "").upper()[:max_len]):
        idx = NUC_TO_IDX.get(ch, 4)
        arr[idx, i] = 1.0
        arr[5, i] = is_rna
    return arr

def onehot_with_type_bit(seqs: list, max_len: int = 216) -> np.ndarray:
    """Encodes sequences into flattened One-Hot vectors with an RNA/DNA indicator bit."""
    alphabet = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    out = np.zeros((len(seqs), max_len * 4 + 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        raw = "".join(ch for ch in (s or "").upper().replace("U", "T") if ch in alphabet)[:max_len]
        for j, ch in enumerate(raw):
            out[i, j * 4 + alphabet[ch]] = 1.0
        out[i, -1] = 1.0 if "U" in str(s).upper() else 0.0
    return out

kmer_vocab = [''.join(p) for p in product('ACGT', repeat=4)]
kmer_vectorizer = CountVectorizer(analyzer='char', ngram_range=(4, 4), lowercase=False, vocabulary=kmer_vocab)

def kmer_freq_with_type_bit(seqs: list) -> np.ndarray:
    """Computes normalized 4-mer frequency histograms with an RNA/DNA type bit."""
    types = ["RNA" if "U" in str(s).upper() else "DNA" for s in seqs]
    seqs_norm = [(s or "").upper().replace("U", "T") for s in seqs]
    X = kmer_vectorizer.fit_transform(seqs_norm).astype(np.float32).toarray()
    row_sum = X.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    X = X / row_sum
    d = np.array([1.0 if t == "RNA" else 0.0 for t in types], dtype=np.float32).reshape(-1, 1)
    return np.concatenate([X, d], axis=1)

morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

def get_morgan_fp(smiles: str) -> np.ndarray:
    """Generates 1024-bit Morgan circular fingerprints (radius=2)."""
    mol = Chem.MolFromSmiles(str(smiles) if smiles else "")
    return morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32) if mol else np.zeros(1024, dtype=np.float32)

# Lazy-loaded transformer models
_CHEMBERTA_TOK = None
_CHEMBERTA_MDL = None

def get_chemberta(device):
    global _CHEMBERTA_TOK, _CHEMBERTA_MDL
    if _CHEMBERTA_TOK is None:
        _CHEMBERTA_TOK = AutoTokenizer.from_pretrained("seyonec/ChemBERTa-zinc-base-v1")
    if _CHEMBERTA_MDL is None:
        _CHEMBERTA_MDL = AutoModel.from_pretrained("seyonec/ChemBERTa-zinc-base-v1").to(device).eval()
    return _CHEMBERTA_TOK, _CHEMBERTA_MDL

@torch.no_grad()
def chemberta_embed_batch(smiles_list: list, device, batch_size: int = 64, max_len: int = 128) -> np.ndarray:
    """Extracts 768-dimensional mean-pooled embeddings from ChemBERTa."""
    tok, mdl = get_chemberta(device)
    out = []
    for i in range(0, len(smiles_list), batch_size):
        batch = [str(s) if s is not None else "" for s in smiles_list[i:i + batch_size]]
        enc = tok(batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt").to(device)
        h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out.append(pooled.cpu().numpy())
    return np.vstack(out).astype(np.float32)

def unimol_embed_batch(smiles_list: list, device) -> np.ndarray:
    """Extracts 512-dimensional Uni-Mol representations with ChemBERTa fallback."""
    try:
        from unimol_tools import UniMolRepr
        clf = UniMolRepr(data_type='molecule', remove_hs=False, model_name='unimolv1', model_size='84m')
        reprs = clf.get_repr(smiles_list, return_atomic_reprs=False)
        return np.array(reprs['cls_repr'], dtype=np.float32)
    except Exception:
        return chemberta_embed_batch(smiles_list, device)

def clamp_embed_batch(smiles_list: list, device, batch_size: int = 64) -> np.ndarray:
    """Extracts 768-dimensional CLAMP representations with ChemBERTa fallback."""
    try:
        import clamp
        from mhnreact.molutils import convert_smiles_to_fp
        model = clamp.CLAMP(device=device)
        model.to(device).eval()
        out = []
        for i in range(0, len(smiles_list), batch_size):
            batch = [s if s is not None else "" for s in smiles_list[i:i+batch_size]]
            fp = convert_smiles_to_fp(batch, which=model.hparams["compound_mode"], fp_size=model.compound_features_size, njobs=1).astype(np.float32)
            fp_tensor = torch.tensor(fp, dtype=torch.float32, device=device)
            with torch.no_grad():
                emb = model.compound_encoder(fp_tensor)
            out.append(emb.detach().cpu().numpy())
        return np.vstack(out).astype(np.float32)
    except Exception:
        return chemberta_embed_batch(smiles_list, device)


def protein_conjoint_triad(sequences: list) -> np.ndarray:
    """Computes Conjoint Triad features for protein sequences (343 dims)."""
    triads = [''.join(p) for p in product('1234567', repeat=3)]
    triad_index = {t: i for i, t in enumerate(triads)}
    out = np.zeros((len(sequences), len(triads)), dtype=np.float32)

    for row_idx, seq in enumerate(sequences):
        mapped = ''.join(AA_GROUP_MAP[ch] for ch in str(seq).upper() if ch in AA_GROUP_MAP)
        if len(mapped) < 3:
            continue
        counts = np.zeros(len(triads), dtype=np.float32)
        for i in range(len(mapped) - 2):
            triad = mapped[i:i + 3]
            counts[triad_index[triad]] += 1.0
        denom = counts.sum()
        out[row_idx] = counts / denom if denom > 0 else counts
    return out