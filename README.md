# Credit Card Fraud Detection with Graph Convolutional Networks (`GCNConv`)

An experimental **PyTorch Geometric** notebook exploring transductive graph-based credit card fraud classification over a feature-space $k$-Nearest Neighbors ($k=5$) graph using a two-layer **Graph Convolutional Network (GCN)**.

> **Audit & Documentation Notice:** This README reflects the exact code and saved outputs inside [`GNN.ipynb`](GNN.ipynb). Previous summary claims (`96.7%` accuracy, `0.91` precision, `0.90` recall, `1M+ real-time` throughput, XGBoost/Random Forest comparisons, and card/merchant/time graph edges) were removed because they are not implemented or reproducible in the repository.

---

## 1. Problem Statement

Credit card fraud datasets exhibit extreme class imbalance (typically `< 0.3%` positive fraud cases) alongside overlapping tabular feature distributions (`V1`–`V28` PCA components and `Amount`). Standard accuracy (`> 99%`) is misleading because predicting every transaction as non-fraudulent yields near-100% accuracy while missing all fraudulent activity (`Recall = 0`).

## 2. Why Graph-Based Fraud Detection

Graph Neural Networks allow a classifier to aggregate neighborhood representations alongside individual transaction features. In real banking systems, relational edges connect transactions sharing cards, merchants, devices, IP addresses, or narrow time windows.

When relational metadata (`card_id`, `merchant_id`, timestamps) is unavailable — as in anonymized PCA feature tables — an approximate graph can be built via feature-space $k$-NN similarity to test neighborhood smoothing with `GCNConv`.

---

## 3. Pipeline Architecture (`GNN.ipynb`)

<div align="center">
  <img src="./assets/gnn-architecture.svg" alt="Implemented GNN.ipynb Two-Layer GCN Pipeline" width="100%"/>
</div>

---

## 4. Dataset

Inspecting Cell 3 of [`GNN.ipynb`](GNN.ipynb) confirms the notebook loads `Book2.csv` (`100,001` rows × `31` columns):

| Field / Property | Observed in `GNN.ipynb` | Notes |
|---|---|---|
| **Source File Loaded** | `Book2.csv` (uploaded in Google Colab) | `Book2.zip` is present in repo (`4.38 MB`), though malformed for standard `zipfile` extraction |
| **Rows & Columns** | `100,001` rows × `31` columns | Not the `284,807`-row Kaggle file |
| **Features Used (`29`)** | `V1`–`V28` (PCA components) + `Amount` | `id` (`0..100000`) and `Class` dropped from `X`; **`Time` is absent** |
| **Target (`Class`)** | Binary (`0` = Non-Fraud, `1` = Fraud) | Imbalanced (~`99.78%` non-fraud in saved run) |
| **Entity Metadata** | None | No card ID, merchant ID, or timestamp columns |

---

## 5. Preprocessing & Split Methodology

1. **Feature Extraction (Cell 4):** Drops `id` and `Class`, producing `features` with shape `(100001, 29)`.
2. **Standardization:** Fits `sklearn.preprocessing.StandardScaler().fit_transform(features)` across all `100,001` rows **prior to splitting**, converting features to `torch.float32` tensors (`torch.Size([100001, 29])`).
3. **Train/Test Mask Split (Cell 6):** Stratified 80/20 split via `train_test_split(np.arange(X.shape[0]), test_size=0.2, random_state=42, stratify=labels)`:
   - `train_mask`: **`80,000`** node indices
   - `test_mask`: **`20,001`** node indices

---

## 6. Graph Construction Methodology

Cell 5 constructs an undirected/connectivity $k$-NN graph directly from the standardized `29`-dimensional feature matrix using `sklearn.neighbors.kneighbors_graph(features_np, n_neighbors=5, mode='connectivity', include_self=False)`:

- **Nodes:** `100,001` transactions
- **Edges:** `500,005` feature-space $k$-NN edges ($k = 5$ neighbors per node)
- **Container:** `torch_geometric.data.Data(x=features, edge_index=edge_index, y=labels)`

> **Clarification:** Edges reflect **feature-space similarity** in `(V1..V28, Amount)`, not shared cardholders, merchants, or temporal proximity.

---

## 7. Model Architecture — Two-Layer `GCNConv`

Cell 7 defines a two-layer **Graph Convolutional Network** (`GNN` subclass of `torch.nn.Module`), not a Graph Attention Network:

```python
class GNN(nn.Module):
    def __init__(self, in_features, hidden_dim, out_features):
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden_dim)   # 29 -> 16
        self.conv2 = GCNConv(hidden_dim, out_features)  # 16 -> 2

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
```

### GCN vs. GAT Distinction

- **Implemented here (`GCNConv`):** Spectral-inspired isotropic neighborhood aggregation where all neighbor features are normalized symmetrically by node degree ($\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$).
- **Not implemented (`GATConv`):** Graph Attention Networks learn pairwise attention coefficients $\alpha_{ij}$ over neighbor edges. This project uses `GCNConv` exclusively and is **unrelated** to the separate conference publication *"Crime Hotspot Prediction in Indian Districts Using Graph Attention Networks"*.

---

## 8. Training & Evaluation Workflow

- **Optimizer & Loss (Cell 7–8):** `Adam(lr=0.01, weight_decay=5e-4)`, `50` epochs, unweighted `nn.CrossEntropyLoss()` evaluated on `out[train_mask]` (training loss converges from `0.4668` -> `0.0083`; `test_mask` loss from `0.3920` -> `0.0074`).
- **Evaluation Scope (Cells 10–12):** Forward pass runs on the full `Data` graph and computes `accuracy_score`, `precision_score(..., zero_division=1)`, `recall_score(..., zero_division=1)`, `f1_score(..., zero_division=1)`, `roc_auc_score`, ROC curve, and confusion matrix across `data.y`.

---

## 9. Saved Notebook Results (Reproducible Observations from `GNN.ipynb`)

Directly observed saved output from **Cell 11** of [`GNN.ipynb`](GNN.ipynb):

| Metric | Saved Output (`GNN.ipynb` Cell 11) | Engineering Interpretation |
|---|---|---|
| **Accuracy** | `0.9978` | Reflects majority non-fraud class balance (~99.78%) rather than fraud detection skill |
| **Precision** | `1.0000` | Artifact of `zero_division=1` in `precision_score` when **`0` positive fraud predictions** occur |
| **Recall** | **`0.0000`** | **Majority-class collapse:** model predicted `0` fraud cases at default `argmax` threshold |
| **F1 Score** | **`0.0000`** | Zero positive fraud classifications |
| **AUC-ROC Score** | `0.9063` | Rank-order probability separation measured across combined `data.y` (subject to pre-split leakage) |

---

## 10. Known Limitations & Audit Findings

1. **Class Imbalance Collapse (`Recall = 0.0000`):** Unweighted cross-entropy loss with no class weighting (`weight` / `pos_weight`), focal loss, or threshold tuning caused the classifier to predict all samples as class `0` (`Not Fraud`).
2. **Data Leakage Before Split:** Both `StandardScaler` (Cell 4) and full-graph `kneighbors_graph` construction (Cell 5) execute across all `100,001` rows *before* `train_test_split`, and transductive message passing shares test node features/neighborhoods during training.
3. **Evaluation Mixes Train + Test Nodes:** Cells 10–12 compute metrics over `data.y` (all `100,001` nodes) instead of isolating `test_mask` (`20,001` unseen nodes).
4. **Loss / Logits Mismatch:** `GNN.forward()` returns `F.log_softmax(x, dim=1)`, while Cell 7 uses `nn.CrossEntropyLoss()` (applying `log_softmax` twice instead of `nn.NLLLoss()`), and Cell 11 passes `out` through `torch.softmax(out, dim=1)`.
5. **Precision Reporting Artifact:** Passing `zero_division=1` masked zero fraud predictions as `1.0000` precision in Cell 11.
6. **Dataset & Packaging Gaps:** Repository does not include `requirements.txt`, and `Book2.zip` fails standard ZIP decompression.

---

## 11. Installation & Execution

This repository is a self-contained Google Colab / Jupyter experiment (`GNN.ipynb`). It uses standard PyTorch, PyTorch Geometric, scikit-learn, pandas, NumPy, matplotlib, and seaborn:

```bash
git clone https://github.com/Aritrraa/CreditCardFraudDetection_GNN.git
cd CreditCardFraudDetection_GNN
pip install torch torch-geometric scikit-learn pandas numpy matplotlib seaborn
```

Provide a `Book2.csv` (or Kaggle PCA credit card CSV adapted to match `id`, `V1`–`V28`, `Amount`, `Class`) when executing Cell 3 in Google Colab or local Jupyter (`jupyter notebook GNN.ipynb`).

---

## 12. Planned Improvements

- **Leakage-Free Splits & Inductive Inference:** Fit `StandardScaler` strictly on `train_mask`, construct separate train/test graphs or use inductive `GraphSAGE` (`SAGEConv`) neighbor sampling.
- **Imbalance-Aware Optimization:** Replace raw cross-entropy with class-weighted `NLLLoss` / `BCEWithLogitsLoss(pos_weight=...)` or focal loss, plus precision-recall threshold optimization (`PR-AUC`, `F1`, `Recall` on held-out `test_mask` only).
- **Honest Tabular Baselines:** Benchmark directly against XGBoost, LightGBM, and Random Forest on identical post-split features.
- **True Relational Graph Schema:** Replace feature-space $k$-NN with bipartite/heterogeneous entity edges (cardholder <-> merchant <-> terminal <-> time window) when entity identifiers are available, and compare `GCNConv` vs. `GATConv`.
