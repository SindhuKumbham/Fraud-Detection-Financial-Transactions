# Fraud Detection in Financial Transactions

## 📌 Project Overview
This project detects suspicious and fraudulent financial transactions using anomaly detection techniques and supervised classification models on anonymized transaction data (V1–V28 features, similar to the Kaggle Credit Card Fraud dataset).

## 📊 Features
- Exploratory Data Analysis (EDA) on anonymized transaction data
- Anomaly Detection using Isolation Forest and AutoEncoder
- Class Imbalance handling using SMOTE, Undersampling, and Combined approach
- Supervised Classification using SMOTE + XGBoost
- Alert-based Dashboard with Critical / High / Medium / Low risk levels
- ROC Curve, Precision-Recall Curve, and Confusion Matrix

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn, Imbalanced-learn
- XGBoost
- TensorFlow / Keras (AutoEncoder)

## 🤖 Models Used
| Model | ROC-AUC | Approach |
|---|---|---|
| SMOTE + XGBoost | 0.978 | Supervised |
| Isolation Forest | 0.921 | Unsupervised |
| AutoEncoder (NN) | 0.904 | Unsupervised |

## 📁 Files
- `fraud_detection.py` — Main detection script
- `fraud_dashboard.png` — 6-panel analytics dashboard
- `fraud_confusion_matrix.png` — Model confusion matrices

## 🚀 How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost tensorflow
python fraud_detection.py
```

## 📂 Dataset
Uses synthetic anonymized data (V1–V28 PCA features) by default.
To use the real dataset, download from:
[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
and uncomment line 1 under "Load Data" in the script.

## ⚠️ Key Challenge
The dataset is highly imbalanced — only **0.173% fraud rate**.
This project tackles it using SMOTE oversampling, undersampling, and class weighting.
