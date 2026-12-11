#!/usr/bin/env python3
"""
generate_pbmc3k.py

Generates PBMC 3K cross-validation dataset aligned to PBMC 68K HVG feature space.
Run: python generate_pbmc3k.py

Saves to: /home/ishika/project/data/PBMC/
  - X_pbmc3k_aligned.npy   : zero-anchored aligned HVG features (shared 6 classes)
  - y_pbmc3k.npy           : string labels (shared 6 classes)
  - X_pbmc3k_all.npy       : all 7 classes including Platelets (open-set testing)
  - y_pbmc3k_all.npy       : labels for all 7 classes
"""
import os
import gc
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/home/ishika/project/data/PBMC'
CACHE_DIR = '/home/ishika/project/data/cache'   # Scanpy data download cache
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

sc.settings.datasetdir = CACHE_DIR

# ------------------------------------------------------------------ #
# 0. Load PBMC 68K reference HVG matrix & gene list
# ------------------------------------------------------------------ #
gene_names_68k = np.load(os.path.join(DATA_DIR, 'gene_names.npy'), allow_pickle=True)
n_hvg = len(gene_names_68k)
print(f"[68K] Loaded {n_hvg} HVG gene names from {DATA_DIR}/gene_names.npy")

# Find the HVG-dimension training matrix
hvg_ref_path = None
for fname in ['X_train_hvg.npy', 'X_train.npy']:
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.exists(fpath):
        shape = np.load(fpath, mmap_mode='r').shape
        if shape[1] == n_hvg:
            hvg_ref_path = fpath
            print(f"[68K] Reference HVG matrix: {shape} from {fpath}")
            break

if hvg_ref_path is None:
    raise FileNotFoundError(f"No {n_hvg}-column HVG matrix found in {DATA_DIR}")

X_68k_ref = np.load(hvg_ref_path).astype(np.float32)

# ------------------------------------------------------------------ #
# 1. Load PBMC 3K raw counts + official Scanpy curated labels
# ------------------------------------------------------------------ #
print("\n[3K] Loading PBMC 3K raw counts + curated labels via Scanpy...")
adata_3k = sc.datasets.pbmc3k()
adata_3k.var_names_make_unique()
adata_3k_proc = sc.datasets.pbmc3k_processed()

# ------------------------------------------------------------------ #
# 2. QC filtering (mirror PBMC 68K Stage 1 thresholds)
# ------------------------------------------------------------------ #
adata_3k.var['mt'] = adata_3k.var_names.str.startswith('MT-')
sc.pp.calculate_qc_metrics(adata_3k, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
sc.pp.filter_cells(adata_3k, min_genes=200)
adata_3k = adata_3k[adata_3k.obs.n_genes_by_counts < 2500].copy()
adata_3k = adata_3k[adata_3k.obs.pct_counts_mt < 5].copy()

common_cells = adata_3k.obs_names.intersection(adata_3k_proc.obs_names)
adata_3k = adata_3k[common_cells].copy()
adata_3k.obs['louvain'] = adata_3k_proc.obs.loc[common_cells, 'louvain'].astype(str)
print(f"[3K] After QC: {adata_3k.n_obs} cells")

# ------------------------------------------------------------------ #
# 3. Map PBMC 3K labels to PBMC 68K lineage vocabulary
# ------------------------------------------------------------------ #
label_map = {
    'CD4 T cells':       'CD4+ T cell',
    'CD8 T cells':       'CD8+ T cell',
    'B cells':           'B cell',
    'NK cells':          'NK cell',
    'CD14+ Monocytes':   'Monocyte',
    'FCGR3A+ Monocytes': 'Monocyte',
    'Dendritic cells':   'Dendritic',
    'Megakaryocytes':    'Platelets'   # Unseen in 68K — open-set test
}

adata_3k.obs['celltype'] = adata_3k.obs['louvain'].map(label_map)
adata_3k = adata_3k[adata_3k.obs['celltype'].notnull()].copy()

print("\n[3K] Label distribution:")
for cls, cnt in adata_3k.obs['celltype'].value_counts().items():
    bar = '█' * int(cnt / 10)
    print(f"  {cls:<22}: {cnt:>4}  {bar}")

# ------------------------------------------------------------------ #
# 4. Normalize & Log1p (identical to 68K Stage 1)
# ------------------------------------------------------------------ #
sc.pp.normalize_total(adata_3k, target_sum=1e4)
sc.pp.log1p(adata_3k)

X_3k_dense = adata_3k.X.toarray() if scipy.sparse.issparse(adata_3k.X) else np.array(adata_3k.X)
df_3k = pd.DataFrame(X_3k_dense, index=adata_3k.obs_names, columns=adata_3k.var_names)

# Align columns to exact 68K HVG order (zero-fill genes absent in 3K)
df_3k_aligned = df_3k.reindex(columns=gene_names_68k, fill_value=0.0)
X_3k_log1p = df_3k_aligned.values.astype(np.float32)
del df_3k, df_3k_aligned, X_3k_dense
gc.collect()

overlap = np.isin(gene_names_68k, adata_3k.var_names).sum()
print(f"\n[3K] Gene overlap with 68K HVGs: {overlap}/{n_hvg} ({overlap/n_hvg*100:.1f}%)")

# ------------------------------------------------------------------ #
# 5. Zero-Anchored Positive-Conditional Alignment
#    Prevents class-proportion shift from corrupting the feature space.
#
#    For each gene g:
#      - zero_val_68k: exact 68K scaled value of a cell expressing 0 UMIs in gene g
#      - pos_mean_68k: mean scaled expression among 68K cells that DO express gene g
#      - scale_g:      ratio of 68K active expression to 3K active expression
#      - Aligned 3K:   zero_val_68k + col_3k * scale_g
#
#    This anchors the "unexpressed" baseline of every gene identically between
#    68K and 3K, while normalizing expression magnitudes by the per-gene
#    conditional (expressed-only) mean — which is INDEPENDENT of cell type prevalence.
# ------------------------------------------------------------------ #
print("\n[3K] Applying Zero-Anchored Positive-Conditional Alignment to 68K scale...")
X_3k_aligned = np.full_like(X_3k_log1p, fill_value=0.0, dtype=np.float32)

for g in range(n_hvg):
    col_68k = X_68k_ref[:, g]
    zero_val_68k = col_68k.min()           # 68K scaled value = 0 raw counts
    pos_68k = col_68k[col_68k > zero_val_68k + 1e-4]

    col_3k = X_3k_log1p[:, g]
    pos_3k = col_3k[col_3k > 1e-6]       # cells that actually express this gene in 3K

    if len(pos_68k) > 0 and len(pos_3k) > 0:
        # scale 3K active expression to match 68K active expression magnitude
        scale_g = (pos_68k.mean() - zero_val_68k) / (pos_3k.mean() + 1e-6)
        X_3k_aligned[:, g] = zero_val_68k + col_3k * scale_g
    else:
        X_3k_aligned[:, g] = zero_val_68k  # gene never expressed in one dataset

X_3k_aligned = np.clip(X_3k_aligned, -10.0, 10.0).astype(np.float32)
del X_68k_ref, X_3k_log1p
gc.collect()

# ------------------------------------------------------------------ #
# 6. Verify alignment on key markers BEFORE saving
# ------------------------------------------------------------------ #
X_68k_check = np.load(hvg_ref_path).astype(np.float32)
print(f"\n[Verify] Per-gene mean comparison on canonical PBMC markers:")
print(f"{'Gene':<10} {'Cell Type':<20} {'68K Mean':>10} {'3K Aligned':>10} {'Ratio':>8}")
print("-" * 60)

for gene, label in [('IL7R','CD4+ T'), ('CD8A','CD8+ T'), ('LYZ','Monocyte'), ('NKG7','NK'), ('MS4A1','B cell')]:
    if gene in gene_names_68k:
        idx = np.where(gene_names_68k == gene)[0][0]
        m68 = X_68k_check[:, idx].mean()
        m3k = X_3k_aligned[:, idx].mean()
        ratio = m3k / (m68 + 1e-6)
        flag = "  ✅" if 0.5 < ratio < 2.0 else "  ⚠️  CHECK"
        print(f"{gene:<10} {label:<20} {m68:>10.4f} {m3k:>10.4f} {ratio:>8.3f}x{flag}")

del X_68k_check
gc.collect()

# ------------------------------------------------------------------ #
# 7. Save aligned arrays
# ------------------------------------------------------------------ #
y_3k_all_labels = adata_3k.obs['celltype'].values
shared_mask = (y_3k_all_labels != 'Platelets')

X_3k_shared = X_3k_aligned[shared_mask]
y_3k_shared = y_3k_all_labels[shared_mask]

np.save(os.path.join(DATA_DIR, 'X_pbmc3k_all.npy'),     X_3k_aligned)
np.save(os.path.join(DATA_DIR, 'y_pbmc3k_all.npy'),     y_3k_all_labels)
np.save(os.path.join(DATA_DIR, 'X_pbmc3k_aligned.npy'), X_3k_shared)
np.save(os.path.join(DATA_DIR, 'y_pbmc3k.npy'),         y_3k_shared)

print("\n" + "="*60)
print("PBMC 3K FILES SAVED")
print("="*60)
print(f"  X_pbmc3k_aligned.npy : {X_3k_shared.shape}")
print(f"  y_pbmc3k.npy         : {y_3k_shared.shape}")
print(f"  X_pbmc3k_all.npy     : {X_3k_aligned.shape}")
print(f"  y_pbmc3k_all.npy     : {y_3k_all_labels.shape}")
print(f"\nAll files saved to: {DATA_DIR}")
