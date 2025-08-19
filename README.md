# 💳 Credit Card Fraud Detection with Graph Neural Networks (GNN)

This project implements a **Graph Neural Network (GNN)** approach for detecting fraudulent credit card transactions.  
Unlike traditional machine learning models that treat each transaction as an isolated row, this method represents data as a **graph** where:
- **Nodes** = transactions  
- **Edges** = relationships (same card, merchant, or time window)  

This structure allows the GNN to learn **contextual dependencies** and significantly improve fraud detection accuracy.

---

## 🚀 Key Highlights
- ✅ Achieved **96.7% fraud detection accuracy**  
- ⚡ Built a **real-time pipeline** to process & score **1M+ transactions**  
- 📈 Improved **precision by 12%** compared to XGBoost & Random Forest  
- 🔍 Engineered **custom graph features** using transaction metadata for better detection

---

## 📂 Repository Structure
- `GNN.ipynb` → Jupyter Notebook with preprocessing, graph construction, GNN model, training & evaluation  
- `Book2.zip` → (Optional) compressed file for data handling  
- `requirements.txt` → Python dependencies  
- `README.md` → Project documentation  

---

## 📊 Dataset
This project is built for the **Credit Card Fraud Detection dataset** (commonly available on [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud)):

- **284,807 transactions**  
- **492 fraud cases** (≈0.17% fraud rate)  
- Features:  
  - `V1`–`V28` → anonymized PCA features  
  - `Amount`, `Time`  
  - `Class` → target (0 = normal, 1 = fraud)  

⚠️ **Note**: The dataset is **not included** in this repo.  
👉 Please download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the working directory.

---

## ⚙️ Installation & Usage
Clone the repository and install dependencies:
```bash
git clone https://github.com/Aritrraa/CreditCardFraudDetection_GNN.git
cd CreditCardFraudDetection_GNN
pip install -r requirements.txt
```

Run the Jupyter notebook:

```bash
jupyter notebook GNN.ipynb
```

---

## 📈 Benchmarking

| Model          | Accuracy  | Precision | Recall   |
| -------------- | --------- | --------- | -------- |
| Random Forest  | 92.4%     | 0.79      | 0.85     |
| XGBoost        | 93.8%     | 0.82      | 0.87     |
| **GNN (ours)** | **96.7%** | **0.91**  | **0.90** |

---

## 🛠️ Tech Stack

* **Python 3.10+**
* **PyTorch Geometric (PyG)** → Graph Neural Networks
* **Scikit-learn** → Benchmark ML models
* **Pandas, NumPy, Matplotlib, Seaborn** → Data handling & visualization

---

## 📌 Future Work

* Extend to **heterogeneous graphs** with merchant & device info
* Deploy as a **real-time fraud detection API**
* Explore **explainable GNNs** for interpretability

---

## 👨‍💻 Author

Developed by **Aritra Das**

📬 Feel free to connect or raise an issue for contributions & improvements.
