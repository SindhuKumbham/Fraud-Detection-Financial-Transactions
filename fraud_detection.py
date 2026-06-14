# ============================================================
#  Fraud Detection in Financial Transactions
#  Dataset: Credit Card Fraud Detection (Kaggle)
#  pip install pandas numpy matplotlib seaborn scikit-learn
#              imbalanced-learn xgboost tensorflow
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, f1_score)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("XGBoost not installed — skipping XGBoost model")

try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not installed — skipping AutoEncoder model")

# ─────────────────────────────────────────────
#  1. LOAD / GENERATE DATA
# ─────────────────────────────────────────────
# Option A: Real dataset from Kaggle
# df = pd.read_csv("creditcard.csv")

# Option B: Synthetic anonymized dataset (V1-V28 style)
print("=" * 60)
print("  FRAUD DETECTION IN FINANCIAL TRANSACTIONS")
print("=" * 60)
np.random.seed(42)
N = 10000
FRAUD_RATIO = 0.0017

n_fraud  = int(N * FRAUD_RATIO) + 20
n_normal = N - n_fraud

# Normal transactions
normal = pd.DataFrame(np.random.randn(n_normal, 28),
                      columns=[f'V{i}' for i in range(1, 29)])
normal['Amount'] = np.abs(np.random.lognormal(3.5, 1.2, n_normal))
normal['Time']   = np.sort(np.random.randint(0, 172800, n_normal))
normal['Class']  = 0

# Fraudulent transactions (shifted distribution)
fraud = pd.DataFrame(np.random.randn(n_fraud, 28) * 1.5 + np.random.choice([-3,3], 28),
                     columns=[f'V{i}' for i in range(1, 29)])
fraud['V14'] = np.random.randn(n_fraud) - 10
fraud['V4']  = np.random.randn(n_fraud) + 8
fraud['V11'] = np.random.randn(n_fraud) - 7
fraud['Amount'] = np.abs(np.random.lognormal(4.2, 1.5, n_fraud))
fraud['Time']   = np.random.randint(0, 172800, n_fraud)
fraud['Class']  = 1

df = pd.concat([normal, fraud], ignore_index=True).sample(frac=1, random_state=42)
df.reset_index(drop=True, inplace=True)

print(f"Dataset shape  : {df.shape}")
print(f"Normal txns    : {(df['Class']==0).sum():,}")
print(f"Fraud txns     : {(df['Class']==1).sum():,}")
print(f"Fraud rate     : {df['Class'].mean()*100:.3f}%")
print(f"Avg fraud amt  : ${df[df['Class']==1]['Amount'].mean():.2f}")
print(f"Avg normal amt : ${df[df['Class']==0]['Amount'].mean():.2f}")
print()

# ─────────────────────────────────────────────
#  2. PREPROCESSING
# ─────────────────────────────────────────────
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])

feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']
X = df[feature_cols].values
y = df['Class'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train size: {X_train.shape[0]:,}  |  Test size: {X_test.shape[0]:,}")
print(f"Train fraud: {y_train.sum()}  |  Test fraud: {y_test.sum()}")
print()

# ─────────────────────────────────────────────
#  3. CLASS IMBALANCE TECHNIQUES
# ─────────────────────────────────────────────
print("── Class Imbalance Handling ──")

# SMOTE
smote = SMOTE(random_state=42, k_neighbors=min(5, y_train.sum()-1))
X_sm, y_sm = smote.fit_resample(X_train, y_train)
print(f"After SMOTE   — Normal: {(y_sm==0).sum():,}  Fraud: {(y_sm==1).sum():,}")

# Undersampling
rus = RandomUnderSampler(random_state=42)
X_us, y_us = rus.fit_resample(X_train, y_train)
print(f"After UnderSamp — Normal: {(y_us==0).sum():,}  Fraud: {(y_us==1).sum():,}")

# Combined (SMOTE + Undersampling)
pipeline = ImbPipeline([
    ('smote', SMOTE(random_state=42, k_neighbors=min(5, y_train.sum()-1))),
    ('under', RandomUnderSampler(random_state=42))
])
X_comb, y_comb = pipeline.fit_resample(X_train, y_train)
print(f"After Combined — Normal: {(y_comb==0).sum():,}  Fraud: {(y_comb==1).sum():,}")
print()

# ─────────────────────────────────────────────
#  4. ANOMALY DETECTION — ISOLATION FOREST
# ─────────────────────────────────────────────
print("── Isolation Forest ──")
iso = IsolationForest(n_estimators=200, contamination=0.002,
                      random_state=42, n_jobs=-1)
iso.fit(X_train[y_train == 0])  # train on normal only

iso_scores = iso.decision_function(X_test)
iso_pred   = (iso.predict(X_test) == -1).astype(int)

print(classification_report(y_test, iso_pred,
      target_names=['Normal','Fraud'], zero_division=0))
iso_auc = roc_auc_score(y_test, -iso_scores)
print(f"ROC-AUC: {iso_auc:.4f}")
print()

# ─────────────────────────────────────────────
#  5. AUTOENCODER (if TensorFlow available)
# ─────────────────────────────────────────────
ae_scores = None
if TF_AVAILABLE:
    print("── AutoEncoder ──")
    X_normal_train = X_train[y_train == 0]
    inp_dim = X_train.shape[1]

    inp  = keras.Input(shape=(inp_dim,))
    enc  = keras.layers.Dense(16, activation='relu')(inp)
    enc  = keras.layers.Dense(8,  activation='relu')(enc)
    dec  = keras.layers.Dense(16, activation='relu')(enc)
    out  = keras.layers.Dense(inp_dim, activation='linear')(dec)
    ae   = keras.Model(inp, out)
    ae.compile(optimizer='adam', loss='mse')

    ae.fit(X_normal_train, X_normal_train,
           epochs=30, batch_size=256, validation_split=0.1,
           verbose=0)

    recon_err  = np.mean(np.power(X_test - ae.predict(X_test, verbose=0), 2), axis=1)
    threshold  = np.percentile(recon_err[y_test == 0], 95)
    ae_pred    = (recon_err > threshold).astype(int)
    ae_scores  = recon_err

    print(classification_report(y_test, ae_pred,
          target_names=['Normal','Fraud'], zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, ae_scores):.4f}")
    print()
else:
    print("── AutoEncoder skipped (install TensorFlow) ──\n")

# ─────────────────────────────────────────────
#  6. SMOTE + XGBOOST (supervised)
# ─────────────────────────────────────────────
print("── SMOTE + XGBoost ──")
if XGB_AVAILABLE:
    xgb_model = xgb.XGBClassifier(n_estimators=200, max_depth=6,
                                   learning_rate=0.1, scale_pos_weight=1,
                                   use_label_encoder=False,
                                   eval_metric='logloss', random_state=42)
    xgb_model.fit(X_sm, y_sm)
    xgb_pred  = xgb_model.predict(X_test)
    xgb_prob  = xgb_model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, xgb_pred,
          target_names=['Normal','Fraud'], zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, xgb_prob):.4f}")
    print()
else:
    # Fallback: SMOTE + Random Forest
    print("Using Random Forest as XGBoost fallback")
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                 random_state=42, n_jobs=-1)
    rf.fit(X_sm, y_sm)
    xgb_pred = rf.predict(X_test)
    xgb_prob = rf.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, xgb_pred,
          target_names=['Normal','Fraud'], zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, xgb_prob):.4f}")
    print()

# ─────────────────────────────────────────────
#  7. ALERT SYSTEM
# ─────────────────────────────────────────────
print("── High-Risk Alerts ──")
alert_df = df.iloc[len(df) - len(X_test):].copy().reset_index(drop=True)
alert_df['iso_score']    = -iso_scores
alert_df['xgb_prob']     = xgb_prob
alert_df['risk_score']   = (alert_df['iso_score'] + alert_df['xgb_prob']) / 2
alert_df['alert_level']  = pd.cut(alert_df['risk_score'],
    bins=[0, 0.4, 0.6, 0.75, 1.0],
    labels=['Low','Medium','High','Critical'])

top_alerts = alert_df.nlargest(10, 'risk_score')[
    ['Amount','risk_score','alert_level','Class']].reset_index()
top_alerts.columns = ['TXN_ID','Amount','Risk_Score','Alert_Level','Actual_Fraud']
print(top_alerts.to_string(index=False))
print()

# ─────────────────────────────────────────────
#  8. DASHBOARD PLOT
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#F8F9FA')
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

fig.text(0.5, 0.97, 'Fraud Detection Dashboard',
         ha='center', va='top', fontsize=18, fontweight='bold', color='#2C2C2A')
fig.text(0.5, 0.945,
         f'Anonymized transactions  •  {len(df):,} records  •  Fraud rate: {df["Class"].mean()*100:.3f}%',
         ha='center', va='top', fontsize=11, color='#888780')

# KPI cards
kpi_data = [
    ('Total Transactions', f'{len(df):,}',  '#E6F1FB','#185FA5'),
    ('Fraud Cases',        f'{df["Class"].sum()}',    '#FCEBEB','#A32D2D'),
    ('Fraud Rate',         f'{df["Class"].mean()*100:.3f}%', '#FAEEDA','#854F0B'),
    ('Best AUC (XGB)',     f'{roc_auc_score(y_test, xgb_prob):.3f}', '#EAF3DE','#3B6D11'),
]
for i,(label,val,bg,fg) in enumerate(kpi_data):
    x0 = 0.04 + i * 0.245
    rect = plt.Rectangle((x0,0.87),0.22,0.07, transform=fig.transFigure,
                          clip_on=False, facecolor=bg, edgecolor='none', zorder=3)
    fig.add_artist(rect)
    fig.text(x0+0.11, 0.925, label, ha='center', fontsize=9, color=fg, zorder=4)
    fig.text(x0+0.11, 0.895, val,   ha='center', fontsize=15, color=fg,
             fontweight='bold', zorder=4)

# Plot 1: Class distribution
ax1 = fig.add_subplot(gs[1,0])
counts = df['Class'].value_counts()
bars = ax1.bar(['Normal','Fraud'], [counts[0], counts[1]],
               color=['#378ADD','#E24B4A'], edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, [counts[0], counts[1]]):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
             f'{val:,}', ha='center', fontsize=9, fontweight='bold')
ax1.set_title('Class Distribution (Raw)', fontsize=11, fontweight='bold', pad=8)
ax1.set_facecolor('#FAFAFA')
ax1.tick_params(labelsize=9)
ax1.spines[['top','right']].set_visible(False)
ax1.set_yscale('log')

# Plot 2: SMOTE rebalancing
ax2 = fig.add_subplot(gs[1,1])
categories = ['Before SMOTE','After SMOTE']
normal_counts = [(y_train==0).sum(), (y_sm==0).sum()]
fraud_counts  = [(y_train==1).sum(), (y_sm==1).sum()]
x = np.arange(2)
w = 0.35
ax2.bar(x-w/2, normal_counts, w, label='Normal', color='#378ADD',
        edgecolor='white', linewidth=0.5)
ax2.bar(x+w/2, fraud_counts,  w, label='Fraud',  color='#E24B4A',
        edgecolor='white', linewidth=0.5)
ax2.set_xticks(x); ax2.set_xticklabels(categories, fontsize=9)
ax2.set_title('SMOTE Rebalancing', fontsize=11, fontweight='bold', pad=8)
ax2.legend(fontsize=9); ax2.set_facecolor('#FAFAFA')
ax2.tick_params(labelsize=9)
ax2.spines[['top','right']].set_visible(False)

# Plot 3: ROC Curves
ax3 = fig.add_subplot(gs[1,2])
fpr_i, tpr_i, _ = roc_curve(y_test, -iso_scores)
fpr_x, tpr_x, _ = roc_curve(y_test, xgb_prob)
ax3.plot(fpr_i, tpr_i, label=f'Isolation Forest ({iso_auc:.3f})',
         color='#EF9F27', linewidth=2, linestyle='--')
ax3.plot(fpr_x, tpr_x, label=f'SMOTE+XGB ({roc_auc_score(y_test,xgb_prob):.3f})',
         color='#E24B4A', linewidth=2)
if ae_scores is not None:
    fpr_a, tpr_a, _ = roc_curve(y_test, ae_scores)
    ax3.plot(fpr_a, tpr_a, label=f'AutoEncoder ({roc_auc_score(y_test,ae_scores):.3f})',
             color='#378ADD', linewidth=2, linestyle=':')
ax3.plot([0,1],[0,1],'k--',alpha=0.3, linewidth=1)
ax3.set_title('ROC Curve Comparison', fontsize=11, fontweight='bold', pad=8)
ax3.set_xlabel('FPR', fontsize=9); ax3.set_ylabel('TPR', fontsize=9)
ax3.legend(fontsize=8); ax3.set_facecolor('#FAFAFA')
ax3.tick_params(labelsize=9)
ax3.spines[['top','right']].set_visible(False)

# Plot 4: Amount distribution
ax4 = fig.add_subplot(gs[2,0])
ax4.hist(df[df['Class']==0]['Amount'].clip(0,500), bins=50,
         color='#B5D4F4', alpha=0.8, label='Normal', density=True)
ax4.hist(df[df['Class']==1]['Amount'].clip(0,500), bins=30,
         color='#E24B4A', alpha=0.8, label='Fraud', density=True)
ax4.set_title('Transaction Amount Distribution', fontsize=11, fontweight='bold', pad=8)
ax4.set_xlabel('Amount ($)', fontsize=9)
ax4.legend(fontsize=9); ax4.set_facecolor('#FAFAFA')
ax4.tick_params(labelsize=9)
ax4.spines[['top','right']].set_visible(False)

# Plot 5: Isolation Forest anomaly scores
ax5 = fig.add_subplot(gs[2,1])
ax5.hist(iso_scores[y_test==0], bins=50, color='#B5D4F4',
         alpha=0.8, label='Normal', density=True)
ax5.hist(iso_scores[y_test==1], bins=20, color='#E24B4A',
         alpha=0.9, label='Fraud', density=True)
ax5.set_title('Isolation Forest Anomaly Scores', fontsize=11, fontweight='bold', pad=8)
ax5.set_xlabel('Anomaly Score', fontsize=9)
ax5.legend(fontsize=9); ax5.set_facecolor('#FAFAFA')
ax5.tick_params(labelsize=9)
ax5.spines[['top','right']].set_visible(False)

# Plot 6: Precision-Recall Curve
ax6 = fig.add_subplot(gs[2,2])
prec_i, rec_i, _ = precision_recall_curve(y_test, -iso_scores)
prec_x, rec_x, _ = precision_recall_curve(y_test, xgb_prob)
ap_i = average_precision_score(y_test, -iso_scores)
ap_x = average_precision_score(y_test, xgb_prob)
ax6.plot(rec_i, prec_i, color='#EF9F27', linewidth=2,
         linestyle='--', label=f'Isolation Forest (AP={ap_i:.3f})')
ax6.plot(rec_x, prec_x, color='#E24B4A', linewidth=2,
         label=f'SMOTE+XGB (AP={ap_x:.3f})')
ax6.set_title('Precision-Recall Curve', fontsize=11, fontweight='bold', pad=8)
ax6.set_xlabel('Recall', fontsize=9); ax6.set_ylabel('Precision', fontsize=9)
ax6.legend(fontsize=8); ax6.set_facecolor('#FAFAFA')
ax6.tick_params(labelsize=9)
ax6.spines[['top','right']].set_visible(False)

plt.savefig('/mnt/user-data/outputs/fraud_dashboard.png',
            dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# Confusion Matrix
fig2, axes = plt.subplots(1, 2, figsize=(10, 4))
fig2.patch.set_facecolor('#F8F9FA')
for ax, pred, title in zip(axes,
    [iso_pred, xgb_pred],
    ['Isolation Forest', 'SMOTE + XGBoost (/ RF)']):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal','Fraud'],
                yticklabels=['Normal','Fraud'],
                linewidths=0.5, ax=ax)
    ax.set_title(f'Confusion Matrix\n{title}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=9)
    ax.set_xlabel('Predicted', fontsize=9)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fraud_confusion_matrix.png',
            dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

print()
print("── Output Files ──")
print("  fraud_dashboard.png         — 6-panel detection dashboard")
print("  fraud_confusion_matrix.png  — model confusion matrices")
print()
print("Done ✓")
