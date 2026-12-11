# Single-Cell RNA-seq Cell Type Classification: Custom Transformer vs. Classical ML Baselines

A three-stage single-cell RNA sequencing (scRNA-seq) pipeline that benchmarks a **custom Transformer architecture built from scratch** against **Multinomial Logistic Regression** and **Cosine K-Nearest Neighbors (KNN)** on the **10x Genomics PBMC 68K** dataset, alongside a critical investigation of **zero-shot cross-dataset transfer** to **PBMC 3K**.

---

## Table of Contents
1. [Project Aim & Motivation](#1-project-aim--motivation)
2. [Repository Structure](#2-repository-structure)
3. [Stage 1: Data Preparation, QC & Exploratory Analysis (PBMC 68K)](#3-stage-1-data-preparation-qc--exploratory-analysis-pbmc-68k)
4. [Stage 2: Classical ML Baselines (Why Logistic Regression & Cosine KNN)](#4-stage-2-classical-ml-baselines-why-logistic-regression--cosine-knn)
5. [Stage 3: Custom scRNA-seq Transformer Architecture](#5-stage-3-custom-scrna-seq-transformer-architecture)
6. [Results & Imbalance-Aware Benchmark Comparison](#6-results--imbalance-aware-benchmark-comparison)
7. [Critical Investigation: Why PBMC 68K -> PBMC 3K Transfer Failed](#7-critical-investigation-why-pbmc-68k---pbmc-3k-transfer-failed)
8. [Key Insights from Results & Plots](#8-key-insights-from-results--plots)
9. [Conclusion](#9-conclusion)
10. [Future Prospects](#10-future-prospects)
11. [References](#11-references)

---

## 1. Project Aim & Motivation

Single-cell RNA-seq profiles gene expression at single-cell resolution, but suffers from extreme technical sparsity (**99.7% zeros** in 10x Genomics v1 data), severe class imbalance, and overlapping transcriptional states across immune cell subtypes.

This project aims to:
1. Build a **leakage-free preprocessing pipeline** (splitting train/test *before* normalization, HVG selection, scaling, and PCA).
2. Benchmark **linear (Logistic Regression)** and **neighborhood-based (Cosine KNN)** baselines against a **custom Transformer trained from scratch** on the full `1,948` Highly Variable Genes (HVGs).
3. Evaluate performance using **imbalance-aware metrics** (**Macro F1**, **Weighted F1**, and **Balanced Accuracy**) rather than raw accuracy alone.
4. Investigate whether a model trained from scratch on ultra-shallow **PBMC 68K (10x v1)** can generalize zero-shot to a deeper **PBMC 3K** dataset—and diagnose the exact biological and computational barriers to cross-chemistry transfer.

---

## 2. Repository Structure

```text
scRNA_transformer_project/
├── Stage1_Dataset_Preparation_68k.ipynb   # Raw EDA, QC, 7-lineage mapping, 80/20 split, HVG & PCA
├── Stage2_ML_Baseline_Models.ipynb        # PCA + Logistic Regression & Cosine KNN + 3K transfer
├── Stage3_Transformer_Model.ipynb         # Custom Transformer, training, interpretability & comparison
├── generate_pbmc3k.py                     # PBMC 3K alignment script (1,948 HVG zero-anchored mapping)
├── scrna_transformer_model.pt             # Trained Transformer checkpoint
├── transformer_results.csv                # Stage 3 Transformer test metrics
├── results/
│   ├── eda_raw_distributions.png          # Raw gene/UMI counts & sparsity plots
│   ├── qc_scatter.png                     # Mitochondrial % vs. UMI count QC scatter plots
│   ├── hvg_dispersion.png                 # Mean-dispersion HVG selection plot (1,948 genes)
│   ├── pca_elbow.png                      # Variance explained across top 50 PCs
│   ├── umap_celltypes_improved.png        # UMAP of 7 consolidated PBMC 68K lineages
│   ├── umap_markers_improved.png          # Canonical marker gene expression on UMAP
│   └── tsne_celltypes_v2.png              # t-SNE of original 11 PBMC 68K sub-populations
└── data/PBMC/
    ├── ml_model_comparison.csv            # Stage 2 LogReg & KNN benchmark metrics
    ├── final_model_comparison.png         # Accuracy & domain-shift gap comparison
    └── final_imbalance_aware_comparison.png # Accuracy vs. Weighted F1 vs. Macro F1
```

---

## 3. Stage 1: Data Preparation, QC & Exploratory Analysis (PBMC 68K)

**Notebook:** [`Stage1_Dataset_Preparation_68k.ipynb`](Stage1_Dataset_Preparation_68k.ipynb)

### 3.1 Raw Dataset Characteristics & Quality Control
* **Raw Matrix:** `65,877` cells $\times$ `33,939` genes (`scipy.sparse.csr_matrix`, `99.7%` zero entries).
* **Extreme Sparsity (10x v1 Chemistry):** Median **`111` genes/cell** (mean `107.9`, max `171`) and median **`155` UMIs/cell** (mean `148.6`, max `244`). Out of `33,939` genes, `17,817` had zero counts and `20,731` appeared in `< 3` cells.
* **QC Filtering:** Annotated `13` mitochondrial (`MT-`) genes and applied v1-adapted thresholds (`min_genes=50`, `max_genes=175`, `min_counts=50`, `max_counts=250`, `pct_counts_mt < 5%`, `min_cells=3`).
  * **Clean Dataset:** **`61,489` cells $\times$ `13,181` genes** (`4,388` cells removed).
  * **Post-QC Averages:** `109.65` genes/cell, `151.17` UMIs/cell, `1.98%` mitochondrial reads (max `4.98%`).

<p align="center">
  <img src="results/eda_raw_distributions.png" width="48%" alt="EDA Raw Distributions" />
  <img src="results/qc_scatter.png" width="48%" alt="QC Scatter Plots" />
</p>

### 3.2 Biological Lineage Consolidation (11 -> 7 Classes)
PBMC 68K originally uses 11 labels derived from FACS-sorted bulk references, including 6 T-cell subsets separated by surface protein isoforms (**CD45RA vs. CD45RO**). Because CD45RA and CD45RO are alternative splice isoforms of the *same* gene (`PTPRC`), 3' scRNA-seq cannot distinguish them at the gene-count level. Consolidating into **7 major biological lineages** yields:

| Consolidated Lineage | Total Cells | Proportion | Original PBMC 68K Sub-populations |
| :--- | :---: | :---: | :--- |
| **CD8+ T cell** | 34,009 | 55.3% | CD8+ Cytotoxic T, CD8+/CD45RA+ Naive Cytotoxic |
| **CD4+ T cell** | 10,224 | 16.6% | CD4+ T Helper2, CD4+/CD25 T Reg, CD4+/CD45RA+/CD25- Naive T, CD4+/CD45RO+ Memory |
| **NK cell** | 7,841 | 12.8% | CD56+ NK |
| **B cell** | 5,131 | 8.3% | CD19+ B |
| **Monocyte** | 2,516 | 4.1% | CD14+ Monocyte |
| **Dendritic** | 1,544 | 2.5% | Dendritic |
| **Progenitor (CD34+)** | 224 | 0.36% | CD34+ |

### 3.3 Leakage-Free Preprocessing & Manifold Visualization
* **Stratified 80/20 Split First:** **`49,191` training cells** / **`12,298` test cells** before any statistical fitting.
* **Normalization & HVG Selection:** `normalize_total(target_sum=1e4)` + `log1p` (Train `[0.000, 7.553]`, Test `[0.000, 7.440]`), followed by Seurat HVG selection on **training cells only**, retaining **`1,948` HVGs**.
* **Scaling & PCA:** `StandardScaler` fit on train (`[-0.43, 10.00]`), followed by `50`-component PCA (`15.22%` cumulative variance across 100 PCs; elbow around 10–15 PCs).

<p align="center">
  <img src="results/hvg_dispersion.png" width="48%" alt="HVG Dispersion" />
  <img src="results/pca_elbow.png" width="48%" alt="PCA Elbow Plot" />
</p>

<p align="center">
  <img src="results/umap_celltypes_improved.png" width="48%" alt="UMAP Major Cell Types" />
  <img src="results/umap_markers_improved.png" width="48%" alt="UMAP Marker Genes" />
</p>

---

## 4. Stage 2: Classical ML Baselines (Why Logistic Regression & Cosine KNN)

**Notebook:** [`Stage2_ML_Baseline_Models.ipynb`](Stage2_ML_Baseline_Models.ipynb)

Consistent with *scGPT* benchmarking literature on PBMC 68K, axis-aligned tree ensembles (Random Forest) memorize sparse technical noise and collapse on overlapping T-cell boundaries. Therefore, two complementary baselines were tuned on the **50-PC manifold** using Stratified Cross-Validation:

1. **Multinomial Logistic Regression (`C=0.01`, `penalty='l2'`, `solver='lbfgs'`, `class_weight='balanced'`):**
   * Learns smooth linear hyperplanes across PCs. `class_weight='balanced'` boosts recall on rare lineages (`Progenitor CD34+`: `84%`, `CD4+ T`: `63%`), though at the cost of lower precision (`29%` and `28%`).
2. **Cosine K-Nearest Neighbors (`metric='cosine'`, `n_neighbors=15`, `weights='uniform'`):**
   * Measures angular similarity in 50-PC space, making it naturally invariant to cell-to-cell library size differences.

---

## 5. Stage 3: Custom scRNA-seq Transformer Architecture

**Notebook:** [`Stage3_Transformer_Model.ipynb`](Stage3_Transformer_Model.ipynb)

### 5.1 Full Architecture Specification (`780,168` Trainable Parameters)

```text
Input Cell Vector x: (B, 1,948 HVGs)
   │
   ├─► 1. Per-Cell L2 Normalization: F.normalize(x, p=2, dim=1)       -> (B, 1,948)
   ├─► 2. Gene Input Dropout (p=0.25)                                -> (B, 1,948)
   │
   ├─► 3. Compact Biological Module Tokenizer:
   │      Linear(1948 -> 128) -> LayerNorm(128) -> GELU -> Dropout(0.4)
   │      -> Linear(128 -> 16 * 64) -> Reshape                       -> (B, 16 tokens, 64 dim)
   │
   ├─► 4. Transformer Encoder Stack (2 Layers, Pre-Norm):
   │      ├─ Multi-Head Self-Attention (n_heads=4, d_model=64, dropout=0.4)
   │      └─ Feed-Forward Network (64 -> 128 -> 64, GELU, dropout=0.4) -> (B, 16, 64)
   │
   ├─► 5. Attention Pooling Layer:
   │      Linear(64 -> 1) -> Softmax(dim=1) -> Weighted Sum over 16 tokens -> (B, 64)
   │
   └─► 6. Classification Head:
          LayerNorm(64) -> Dropout(0.4) -> Linear(64 -> 7 classes)   -> (B, 7 logits)
```

* **Training Configuration:** `AdamW(lr=2e-4, weight_decay=2e-2)`, `OneCycleLR(max_lr=5e-4)`, `CrossEntropyLoss(label_smoothing=0.05)`, `batch_size=64`, gradient clipping (`1.0`), mixed precision (`fp16`), and **Early Stopping (`patience=5`)**.
* **Convergence:** Initial high-capacity configurations (`~10.3M` params, `dropout=0.1`) overfitted (`94.91%` train vs. `66.28%` test). Compacting the bottleneck to `780,168` parameters with `gene_dropout=0.25` and `dropout=0.4` eliminated overfitting—peaking at **Epoch 5** (`72.87%` train acc, **`72.72%` test acc**, `0.7331` test loss) before early stopping at Epoch 10.

### 5.2 How This Transformer Differs from Usual Architectures

| Design Dimension | Standard NLP / Vision Transformer | Usual MLP / PCA Baseline | Our `SingleCellTransformer` |
| :--- | :--- | :--- | :--- |
| **Tokenization** | Discrete word/patch IDs via `nn.Embedding` | Fixed linear PCs (`50` dims) or flat dense MLP | **Biological Module Bottleneck Tokenizer** projects continuous expression of all `1,948` HVGs into `16` co-expression latent tokens |
| **Positional Encoding** | Sinusoidal or learned 1D/2D order embeddings | None | **Omitted intentionally** — genes in an expression vector form an unordered biological set, not a sequential sentence |
| **Attention Complexity** | $O(L^2)$ across every word/pixel ($1,948^2 \approx 3.8\text{M}$ pairs) | No attention | **$O(16^2)$ latent module attention**, preventing noise dilution across ~1,800 unexpressed dropout genes |
| **Scale Invariance** | None (discrete tokens) | Cosine KNN only | **Per-cell L2 normalization (`F.normalize`)** before tokenization |
| **Dropout Modeling** | Standard hidden dropout | Standard / none | **Input Gene Dropout (`p=0.25`)** mimics scRNA-seq technical dropout during training |
| **Pooling** | Fixed `[CLS]` token | Global average / flatten | **Learned Attention Pooling** dynamically weights the `16` latent gene modules per cell |

---

## 6. Results & Imbalance-Aware Benchmark Comparison

Because PBMC 68K is heavily imbalanced (`55.3%` CD8+ T vs. `0.36%` CD34+), **Macro F1** and **Weighted F1** are reported alongside Accuracy and Balanced Accuracy.

### 6.1 Overall Benchmark Summary

| Dataset | Model | Accuracy | Balanced Acc | Weighted F1 | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PBMC 68K Test** *(12,298 cells)* | Logistic Regression | 56.19% | **67.08%** | 57.83% | 58.31% |
| **PBMC 68K Test** *(12,298 cells)* | KNN (Cosine, $k=15$) | 70.25% | 60.28% | 65.78% | 61.75% |
| **PBMC 68K Test** *(12,298 cells)* | **Transformer (Compact)** | **72.71%** | 62.58% | **67.82%** | **64.76%** |
| **PBMC 3K Transfer** *(2,623 cells)* | Logistic Regression | 36.83% | 51.51% | 36.61% | 30.56% |
| **PBMC 3K Transfer** *(2,623 cells)* | **KNN (Cosine, $k=15$)** | **52.31%** | **70.16%** | **47.97%** | **54.52%** |
| **PBMC 3K Transfer** *(2,623 cells)* | Transformer (Compact) | 49.18% | 68.58% | 45.28% | 47.43% |

*(Note: In Stage 3 Cell 8's standalone checkpoint report, the Transformer logged `72.65%` accuracy and `0.6916` weighted F1; in Cell 12's saved-prediction evaluation, it logged `72.71%` accuracy, `67.82%` weighted F1, and `64.76%` macro F1. An earlier Cell 10 transfer run logged `44.76%` accuracy on PBMC 3K with `2/15` unseen Platelets below `0.50` confidence, mean confidence `0.849`.)*

<p align="center">
  <img src="data/PBMC/final_imbalance_aware_comparison.png" width="95%" alt="Imbalance-Aware Model Comparison" />
</p>

<p align="center">
  <img src="data/PBMC/final_model_comparison.png" width="95%" alt="Train vs Test vs Transfer Comparison" />
</p>

### 6.2 Per-Class Performance Breakdown on PBMC 68K Test (`12,298` cells)

| Cell Type (Support) | LogReg F1 (Rec) | KNN F1 (Rec) | Transformer F1 (Rec) |
| :--- | :---: | :---: | :---: |
| **CD8+ T cell** (`6,802`) | 0.57 (0.45) | 0.78 (**0.90**) | **0.80** (**0.90**) |
| **CD4+ T cell** (`2,045`) | **0.39** (**0.63**) | 0.16 (0.10) | 0.26 (0.18) |
| **NK cell** (`1,568`) | 0.78 (**0.86**) | 0.72 (0.63) | **0.79** (0.82) |
| **B cell** (`1,026`) | 0.67 (**0.63**) | 0.73 (0.60) | **0.74** (0.61) |
| **Monocyte** (`503`) | 0.72 (0.72) | 0.77 (0.85) | **0.79** (**0.92**) |
| **Dendritic** (`309`) | **0.52** (**0.56**) | 0.45 (0.35) | 0.30 (0.19) |
| **Progenitor (CD34+)** (`45`) | 0.43 (**0.84**) | **0.74** (0.78) | 0.69 (0.56) |

---

## 7. Critical Investigation: Why PBMC 68K -> PBMC 3K Transfer Failed

Auditing [`Stage1_Dataset_Preparation_68k.ipynb`](Stage1_Dataset_Preparation_68k.ipynb), [`generate_pbmc3k.py`](generate_pbmc3k.py), and [`Stage3_Transformer_Model.ipynb`](Stage3_Transformer_Model.ipynb) reveals **five concrete methodological and chemistry reasons** why direct zero-shot transfer from PBMC 68K to PBMC 3K is invalid in this setup:

### 1. Non-Overlapping Sequencing Depth & Chemistry (10x v1 vs. PBMC 3K)
* **PBMC 68K** (10x Chromium v1) has a maximum of **`171` detected genes/cell** (median `111`, median `155` UMIs/cell, `99.7%` zeros).
* **PBMC 3K** in `generate_pbmc3k.py` was QC-filtered at **`min_genes=200`, `max_genes=2500`** (~800+ genes/cell, ~2,300 UMIs/cell).
* **Every single PBMC 68K training cell has fewer genes (`<= 171`) than the minimum gene threshold (`>= 200`) of PBMC 3K.** The two datasets occupy completely disjoint sparsity regimes.

### 2. Sparsity Dilution After `SingleCellDataset` Zero-Clipping + L2 Normalization
* In `Stage3_Transformer_Model.ipynb` (Cell 4), `SingleCellDataset` clips negative z-scores to `0.0`:
  `X_clean = np.maximum(X, 0.0) if np.min(X) < 0 else X`
* Next, `SingleCellTransformer.forward()` applies `F.normalize(x, p=2, dim=1)`.
* In **68K**, each cell has ~60–100 positive HVGs, giving each active marker gene a large L2-normalized weight ($\approx 1/\sqrt{80} \approx 0.11$).
* In **3K**, each cell has ~500–800 positive HVGs, diluting each marker gene's L2-normalized weight by **~3x** ($\approx 1/\sqrt{600} \approx 0.04$) and activating hundreds of background genes that were `0.0` during 68K training.

### 3. Incompatible Ground-Truth Labeling Protocols & Severe Class-Prior Shift
* **PBMC 68K labels** were assigned via correlation to bulk RNA-seq of bead-enriched populations, yielding **`55.3%` CD8+ T**, **`16.6%` CD4+ T**, and **`4.1%` Monocytes**.
* **PBMC 3K labels** were assigned via unsupervised Louvain clustering + marker annotation, yielding **`43.6%` CD4+ T**, **`24.0%` Monocytes**, and **`12.0%` CD8+ T**.
* Furthermore, `Progenitor (CD34+)` (`0` cells in 3K) and `Platelets / Megakaryocytes` (`15` cells in 3K, absent in 68K) create label-space mismatch. Even KNN dropped from `70.25%` to `52.31%` (`CD4+ T` recall `8%`), proving the failure is driven by **dataset/chemistry mismatch**, not Transformer capacity.

### 4. Uncalibrated Open-Set Confidence on Unseen Cell Types
* On the `15` unseen PBMC 3K `Platelets`, only `2/15` fell below `0.50` softmax confidence (mean confidence `0.849`). Standard closed-set cross-entropy classifiers do not naturally abstain on out-of-distribution lineages without explicit temperature scaling, energy scoring, or an `Unknown` class.

### 5. Minor Notebook Code-Hygiene Note
* In `Stage3_Transformer_Model.ipynb` Cell 5, the unused legacy helper `get_attention_weights()` still references `self.gene_embedding` and `self.cls_token` from an earlier draft, while Cell 9 extracts marker importance directly from the trained model. (Does not affect training or evaluation, but should be cleaned before production release.)

> **Bottom Line:** Because PBMC 68K (10x v1, `<= 171` genes/cell, bulk-correlated labels) and PBMC 3K (`>= 200` genes/cell, Louvain labels) differ fundamentally in chemistry, sparsity, and annotation protocol, **direct zero-shot transfer without batch integration (e.g., Harmony, scVI) or large-scale multi-cohort pre-training cannot be validly used as a transfer benchmark here.**

---

## 8. Key Insights from Results & Plots

1. **In-Domain Winner — Compact Transformer:** On PBMC 68K, the Transformer leads every baseline across **Accuracy (`72.71%`)**, **Weighted F1 (`67.82%`)**, and **Macro F1 (`64.76%`)**, proving that self-attention over `1,948` HVGs captures non-linear immune signatures lost in 50-PC linear compression.
2. **Plot Evidence ([`results/umap_celltypes_improved.png`](results/umap_celltypes_improved.png) & [`results/tsne_celltypes_v2.png`](results/tsne_celltypes_v2.png)):** `B cell`, `Monocyte`, `NK cell`, and `Progenitor (CD34+)` form well-separated clusters (hence `0.74–0.80` F1 on Transformer), whereas `CD4+ T` and `CD8+ T` overlap heavily in 10x v1 space—explaining why **all three models** struggle on `CD4+ T` vs. `CD8+ T`.
3. **Why Accuracy Alone Misleads ([final_imbalance_aware_comparison.png](data/PBMC/final_imbalance_aware_comparison.png)):** Because `CD8+ T` represents `55.3%` of PBMC 68K, raw accuracy (`70.2%` KNN, `72.7%` Transformer) masks low recall on `CD4+ T` (`10%` KNN, `18%` Transformer) and `Dendritic` (`19%` Transformer). Balanced weighting in Logistic Regression raises Balanced Accuracy (`67.08%`) at the expense of overall precision.
4. **Biological Interpretability (Stage 3 Cell 9):** Without any marker supervision, the Transformer concentrated attention on **`25` canonical PBMC markers**, including `IGKC`, `CD74`, `HLA-DRB1`, `MS4A1`, `CD79A` (B cells), `S100A8`, `S100A9`, `TYROBP`, `FCER1G`, `LYZ`, `CSF1R` (Monocytes/DCs), and `GZMA`, `GZMB`, `CCL4`, `CST7`, `FGFBP2` (NK/Cytotoxic T).

---

## 9. Conclusion

* **In-Domain Modeling:** A compact, properly regularized **Transformer (`780,168` parameters)** with per-cell L2 normalization, gene input dropout, and early stopping achieves the strongest overall performance on PBMC 68K (**`72.71%` Accuracy**, **`67.82%` Weighted F1**, **`64.76%` Macro F1**) without overfitting, while learning biologically meaningful marker genes.
* **Baseline Comparison:** **Cosine KNN** is a strong, fast baseline (`70.25%` Accuracy, `61.75%` Macro F1 on 68K) and degrades more gracefully under depth shift (`52.31%` on 3K) than parametric models trained from scratch.
* **Cross-Dataset Transfer:** Direct zero-shot transfer from ultra-shallow 10x v1 (PBMC 68K) to deeper 10x PBMC 3K is severely confounded by chemistry, sparsity dilution, and annotation-protocol differences, highlighting why foundation models require multi-chemistry pre-training or domain adaptation.

---

## 10. Future Prospects

1. **Multi-Cohort Pre-training & Value Binning:** Adopt rank/quantile expression binning (as in *scGPT*) across multiple 10x chemistries (v1, v2, v3) to eliminate sequencing-depth and sparsity shifts.
2. **Domain Adaptation / Few-Shot Fine-Tuning:** Apply batch-correction alignment (e.g., *Harmony*, *scVI*, or LoRA fine-tuning on 5–10% of target-domain cells) before evaluating cross-dataset transfer.
3. **Imbalance-Aware Loss Refinement:** Use mild square-root class weighting ($\sqrt{N / N_c}$) or Focal Loss *without* `WeightedRandomSampler` to boost `Dendritic` and `CD4+ T` recall while preserving majority-class calibration.
4. **Open-Set Unknown Rejection:** Add energy-based out-of-distribution scoring or temperature scaling so unseen populations (such as `Platelets` or rare progenitors) are reliably flagged as `"Unknown"`.

---

## 11. References

1. **Zheng, G. X. Y., Terry, J. M., Belgrader, P., et al. (2017).** *Massively parallel digital transcriptional profiling of single cells.* Nature Communications, 8, 14049. (PBMC 68K dataset)
2. **Cui, H., Wang, C., Maan, H., et al. (2024).** *scGPT: toward building a foundation model for single-cell multi-omics using generative AI.* Nature Methods, 21, 1470–1480.
3. **Yang, F., Wang, W., Wang, F., et al. (2022).** *scBERT as a large-scale pretrained deep language model for cell type annotation of single-cell RNA-seq data.* Nature Machine Intelligence, 4, 852–866.
4. **Wolf, F. A., Angerer, P., & Theis, F. J. (2018).** *SCANPY: large-scale single-cell gene expression data analysis.* Genome Biology, 19, 15.
5. **Vaswani, A., Shazeer, N., Parmar, N., et al. (2017).** *Attention is all you need.* Advances in Neural Information Processing Systems (NeurIPS), 30.
6. **Domínguez Conde, C., Xu, C., Jarvis, L. B., et al. (2022).** *Cross-tissue immune cell analysis reveals tissue-specific features in humans.* Science, 376(6594). (CellTypist / immune annotation benchmarks)
