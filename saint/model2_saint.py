# ============================================================
#  MODEL 2: SAINT — Self-Attention and Intersample Attention
#  Transformer for Tabular Data (Google Research, NeurIPS 2021)
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install torch torchvision pandas scikit-learn numpy requests einops
# ============================================================

import os
import math
import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve, auc as sk_auc

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ─── CONFIGURATION ────────────────────────────────────────────
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "saint_asthma_model.pt"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALERT_MESSAGES = {
    "High":   "🔴 DANGER - Stay indoors. Take your inhaler. Contact your doctor immediately.",
    "Medium": "🟡 CAUTION - Limit outdoor activity. Keep inhaler ready. Monitor symptoms.",
    "Low":    "🟢 SAFE - Pollution and health indicators are within safe range today."
}

print(f"\n  Device: {DEVICE}")

# ─── SECTION 1: REAL-TIME POLLUTION FETCHER ──────────────────
def fetch_pollution(city: str) -> dict:
    print(f"\n  [API] Fetching pollution data for: {city}")
    url = f"https://api.waqi.info/feed/{city}/?token={WAQI_API_KEY}"
    try:
        res  = requests.get(url, timeout=10)
        data = res.json()
        if data["status"] == "ok":
            iaqi = data["data"].get("iaqi", {})
            result = {
                "city":       city,
                "PM2_5":      round(float(iaqi.get("pm25", {}).get("v", 35.0)), 2),
                "CO2":        round(float(iaqi.get("co",   {}).get("v", 0.5)) * 1000, 2),
                "NOx":        round(float(iaqi.get("no2",  {}).get("v", 20.0)), 2),
                "dust":       round(float(iaqi.get("pm10", {}).get("v", 30.0)), 2),
                "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            print(f"  [OK]  PM2.5={result['PM2_5']} | CO2={result['CO2']} | NOx={result['NOx']} | Dust={result['dust']}")
            return result
        print(f"  [WARN] {data['status']} — fallback")
    except Exception as e:
        print(f"  [ERR] {e} — fallback")
    return {"city": city, "PM2_5": 35.0, "CO2": 600.0, "NOx": 25.0, "dust": 30.0,
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

# ─── SECTION 2: RISK LABEL ENGINEERING ───────────────────────
def create_risk_label(row) -> str:
    score = 0
    pm25 = row["PM2_5"]
    if pm25 > 75:    score += 3
    elif pm25 > 45:  score += 2
    elif pm25 > 25:  score += 1
    fev1 = row["FEV1"]
    if fev1 < 1.5:   score += 3
    elif fev1 < 2.0: score += 2
    elif fev1 < 2.5: score += 1
    pefr = row["PEFR"]
    if pefr < 200:   score += 3
    elif pefr < 300: score += 2
    elif pefr < 400: score += 1
    if row["asthma_stage"] == "Asthma": score += 2
    if row["age"] > 50:                 score += 1
    if row["smoking"] == "Yes":         score += 1
    if score >= 8:   return "High"
    elif score >= 4: return "Medium"
    return "Low"

# ─── SECTION 3: DATA LOADING & ENCODING ──────────────────────
class AsthmaDataProcessor:
    def __init__(self):
        self.gender_enc       = LabelEncoder()
        self.smoking_enc      = LabelEncoder()
        self.asthma_stage_enc = LabelEncoder()  # ✅
        self.label_enc        = LabelEncoder()
        self.scaler           = StandardScaler()
        self.num_classes      = 3
        self.classes_         = None

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()
        df["gender_enc"]       = self.gender_enc.fit_transform(df["gender"])
        df["smoking_enc"]      = self.smoking_enc.fit_transform(df["smoking"])
        df["asthma_stage_enc"] = self.asthma_stage_enc.fit_transform(df["asthma_stage"])  # ✅
        df["label"]            = self.label_enc.fit_transform(df["risk_level"])
        self.classes_          = self.label_enc.classes_

        num_features = ["age", "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
        cat_features = ["gender_enc", "smoking_enc", "asthma_stage_enc"]  # ✅
        all_features = num_features + cat_features

        df[num_features] = self.scaler.fit_transform(df[num_features])
        X = df[all_features].values.astype(np.float32)
        y = df["label"].values.astype(np.int64)
        return X, y

    def transform_single(self, row: dict) -> np.ndarray:
        gender_enc       = self.gender_enc.transform([row["gender"]])[0]
        smoking_enc      = self.smoking_enc.transform([row["smoking"]])[0]
        asthma_stage_enc = self.asthma_stage_enc.transform([row["asthma_stage"]])[0]  # ✅
        num_vals         = [[row["age"], row["PM2_5"], row["dust"],
                             row["FEV1"], row["FVC"], row["PEFR"]]]
        scaled           = self.scaler.transform(num_vals)[0]
        return np.array([*scaled, gender_enc, smoking_enc, asthma_stage_enc],  # ✅
                        dtype=np.float32)


def load_data(path: str):
    print("\n" + "="*60)
    print("  STEP 1: Load & Prepare Data")
    print("="*60)
    df = pd.read_csv(path)
    df["risk_level"] = df.apply(create_risk_label, axis=1)
    print(f"  Loaded: {df.shape[0]} rows")
    print(f"  Risk Distribution:\n{df['risk_level'].value_counts().to_string()}")
    processor = AsthmaDataProcessor()
    X, y = processor.fit_transform(df)
    print(f"  Feature shape: {X.shape}  |  Labels: {np.unique(y)}")
    return X, y, processor, df

# ─── SECTION 4: SAINT ARCHITECTURE ───────────────────────────
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.heads   = heads
        self.scale   = (dim // heads) ** -0.5
        self.qkv     = nn.Linear(dim, dim * 3, bias=False)
        self.proj    = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        H       = self.heads
        qkv     = self.qkv(x).reshape(B, N, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn    = (q @ k.transpose(-2, -1)) * self.scale
        attn    = self.dropout(attn.softmax(dim=-1))
        out     = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class IntersampleAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.heads   = heads
        self.scale   = (dim // heads) ** -0.5
        self.qkv     = nn.Linear(dim, dim * 3, bias=False)
        self.proj    = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x        = x.transpose(0, 1)
        F_, B, D = x.shape
        H        = self.heads
        qkv      = self.qkv(x).reshape(F_, B, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k, v  = qkv.unbind(0)
        attn     = (q @ k.transpose(-2, -1)) * self.scale
        attn     = self.dropout(attn.softmax(dim=-1))
        out      = (attn @ v).transpose(1, 2).reshape(F_, B, D)
        return out.transpose(0, 1)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class SAINTLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.self_attn        = MultiHeadSelfAttention(dim, heads, dropout)
        self.intersample_attn = IntersampleAttention(dim, heads, dropout)
        self.ffn1 = FeedForward(dim, dropout=dropout)
        self.ffn2 = FeedForward(dim, dropout=dropout)

    def forward(self, x):
        x = x + self.self_attn(self.norm1(x))
        x = x + self.ffn1(self.norm2(x))
        x = x + self.intersample_attn(self.norm3(x))
        x = x + self.ffn2(self.norm4(x))
        return x


class SAINTClassifier(nn.Module):
    def __init__(self, num_features, num_classes, dim=64,
                 depth=6, heads=8, dropout=0.1):
        super().__init__()
        self.num_features  = num_features
        self.feature_embed = nn.Sequential(
            nn.Linear(1, dim), nn.LayerNorm(dim), nn.GELU()
        )
        self.pos_embed = nn.Parameter(torch.randn(1, num_features, dim))
        self.layers    = nn.ModuleList([
            SAINTLayer(dim, heads, dropout) for _ in range(depth)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(dim * num_features),
            nn.Linear(dim * num_features, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        B, F   = x.shape
        tokens = self.feature_embed(x.unsqueeze(-1))
        tokens = tokens + self.pos_embed
        for layer in self.layers:
            tokens = layer(tokens)
        return self.head(tokens.reshape(B, -1))

# ─── SECTION 5: TRAINING ─────────────────────────────────────
def train_saint(X, y, num_classes: int = 3):
    print("\n" + "="*60)
    print("  STEP 2: Train SAINT Model")
    print(f"  Device: {DEVICE}")
    print("="*60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    class_counts   = np.bincount(y_train)
    class_weights  = 1.0 / class_counts
    class_weights  = class_weights / class_weights.sum() * num_classes
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds  = TensorDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True,  drop_last=True)
    test_dl  = DataLoader(test_ds,  batch_size=64, shuffle=False)

    model = SAINTClassifier(
        num_features=X.shape[1], num_classes=num_classes,
        dim=64, depth=6, heads=8, dropout=0.1
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}")

    optimizer  = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
                     optimizer, T_max=100, eta_min=1e-5)
    criterion  = nn.CrossEntropyLoss(weight=weights_tensor)

    best_val_acc = 0.0
    best_state   = None
    patience     = 20
    patience_cnt = 0
    EPOCHS       = 100

    print(f"\n  {'Epoch':>6}  {'Train Loss':>11}  {'Train Acc':>10}  {'Val Acc':>8}")
    print(f"  {'─'*45}")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
            correct    += (out.argmax(1) == yb).sum().item()
            total      += xb.size(0)
        scheduler.step()
        train_acc = correct / total
        avg_loss  = train_loss / total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb in test_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_correct += (model(xb).argmax(1) == yb).sum().item()
                val_total   += xb.size(0)
        val_acc = val_correct / val_total

        if epoch % 10 == 0:
            print(f"  {epoch:>6}  {avg_loss:>11.4f}  {train_acc*100:>9.2f}%  {val_acc*100:>7.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"\n  Early stopping at epoch {epoch}. Best: {best_val_acc*100:.2f}%")
                break

    model.load_state_dict(best_state)
    return model, X_train, X_test, y_train, y_test, test_dl

# ─── SECTION 6: EVALUATION ───────────────────────────────────
def evaluate(model, X_test, y_test, label_classes):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test).to(DEVICE))
        proba  = F.softmax(logits, dim=-1).cpu().numpy()
        preds  = logits.argmax(1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    print(f"\n  Accuracy : {acc*100:.2f}%")
    try:
        auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro")
        print(f"  ROC-AUC  : {auc:.4f}")
    except: pass

    pred_labels = label_classes[preds]
    true_labels = label_classes[y_test]
    print(f"\n  Classification Report:\n{classification_report(true_labels, pred_labels)}")
    return proba

# ─── SECTION 7: CROSS VALIDATION ─────────────────────────────
def cross_validate(X, y, num_classes: int = 3):
    print("\n" + "="*60)
    print("  STEP 4: 5-Fold Stratified Cross Validation")
    print("="*60)
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model = SAINTClassifier(X.shape[1], num_classes,
                                   dim=32, depth=3, heads=4).to(DEVICE)
        opt  = torch.optim.AdamW(cv_model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        ds   = TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr]))
        dl   = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True)

        cv_model.train()
        for _ in range(30):
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                crit(cv_model(xb), yb).backward()
                opt.step()

        cv_model.eval()
        with torch.no_grad():
            out = cv_model(torch.tensor(X[val]).to(DEVICE))
        acc = accuracy_score(y[val], out.argmax(1).cpu().numpy())
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")
    print(f"\n  Mean: {np.mean(scores)*100:.2f}%  Std: ±{np.std(scores)*100:.2f}%")

# ─── SECTION 8: BATCH PREDICTION ─────────────────────────────
def predict_all(model, df, processor):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    features = ["age", "gender", "smoking", "PM2_5", "dust",
                "FEV1", "FVC", "PEFR", "asthma_stage"]
    
    # Re-transform full dataset
    X_all, _ = processor.fit_transform(df)
    
    # Get predictions and probabilities
    model.eval()
    with torch.no_grad():
        tensor        = torch.tensor(X_all).to(DEVICE)
        logits        = model(tensor)
        probabilities = F.softmax(logits, dim=-1).cpu().numpy()
        predictions   = logits.argmax(1).cpu().numpy()

    classes = processor.classes_

    # Build result dataframe
    results = df.copy()
    results["predicted_risk"] = classes[predictions]
    results["actual_risk"]    = df["risk_level"]
    results["correct"]        = results["predicted_risk"] == results["actual_risk"]

    for i, cls in enumerate(classes):
        results[f"prob_{cls}"] = (probabilities[:, i] * 100).round(1)

    results["alert"] = results["predicted_risk"].map(ALERT_MESSAGES)

    # Print summary
    print(f"\n  Total patients : {len(results)}")
    print(f"  Correct        : {results['correct'].sum()}")
    print(f"  Accuracy       : {results['correct'].mean()*100:.2f}%")
    print(f"\n  Risk Distribution (Predicted):")
    print(results["predicted_risk"].value_counts().to_string())

    # Show first 10 rows
    display_cols = ["age", "gender", "smoking", "asthma_stage",
                    "FEV1", "PEFR", "PM2_5",
                    "actual_risk", "predicted_risk", "correct"]
    print(f"\n  Sample (first 10 rows):")
    print(results[display_cols].head(10).to_string(index=False))

    # Save to CSV
    output_path = "saint_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")

    return results

# ─── SECTION 8: LIVE PREDICTION + ALERT ──────────────────────
def predict_and_alert(model, processor, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 5: Live Prediction & Alert")
    print("="*60)

    poll = fetch_pollution(city)
    patient_with_poll = {
        **patient,
        "PM2_5": poll["PM2_5"],
        "dust":  poll["dust"]
    }
    x_row = processor.transform_single(patient_with_poll)

    model.eval()
    with torch.no_grad():
        tensor   = torch.tensor(x_row).unsqueeze(0).to(DEVICE)
        logits   = model(tensor)
        proba    = F.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = logits.argmax(1).item()

    classes  = processor.classes_
    risk     = classes[pred_idx]
    prob_map = {c: f"{float(p)*100:.1f}%" for c, p in zip(classes, proba)}
    alert    = ALERT_MESSAGES.get(risk, "Unknown")

    print(f"\n  Patient      : Age={patient['age']} | Gender={patient['gender']} | Smoking={patient['smoking']}")
    print(f"  Asthma Stage : {patient['asthma_stage']}")
    print(f"  Lungs        : FEV1={patient['FEV1']} | FVC={patient['FVC']} | PEFR={patient['PEFR']}")
    print(f"  City         : {city}")
    print(f"  PM2.5        : {poll['PM2_5']} µg/m³ | Dust: {poll['dust']} | NOx: {poll['NOx']}")
    print(f"\n  RISK LEVEL   : >>> {risk} <<<")
    print(f"  PROBABILITIES: {prob_map}")
    print(f"\n  ALERT        : {alert}")
    print(f"  Fetched at   : {poll['fetched_at']}")
    return {"risk": risk, "probabilities": prob_map, "alert": alert, "pollution": poll}

# ─── SECTION 9: SAVE / LOAD ──────────────────────────────────
def save_model(model, path: str):
    torch.save(model.state_dict(), path)
    print(f"\n  Model saved: {path}")

def load_model(path, num_features, num_classes):
    model = SAINTClassifier(num_features, num_classes).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    print(f"  Model loaded: {path}")
    return model

# ─── SECTION 10: VISUALIZATION ───────────────────────────────
def generate_visualizations(model, X_test, y_test, X, y, processor):
    print("\n" + "=" * 60)
    print("  STEP 6: Generating Visualization Graphs")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    display_order = ["High", "Medium", "Low"]
    feature_names = ["age", "PM2_5", "dust", "FEV1", "FVC", "PEFR",
                     "gender", "smoking", "asthma_stage"]

    model.eval()

    # --- Graph 1: Confusion Matrix Heatmap ---
    with torch.no_grad():
        logits = model(torch.tensor(X_test).to(DEVICE))
        preds = logits.argmax(1).cpu().numpy()

    from sklearn.metrics import confusion_matrix
    true_labels = processor.classes_[y_test]
    pred_labels = processor.classes_[preds]
    cm = confusion_matrix(true_labels, pred_labels, labels=display_order)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=display_order, yticklabels=display_order)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("SAINT — Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(base_dir, "saint_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    # --- Graph 2: Feature Importance (Permutation) ---
    with torch.no_grad():
        baseline_preds = model(torch.tensor(X_test).to(DEVICE)).argmax(1).cpu().numpy()
    baseline_acc = accuracy_score(y_test, baseline_preds)

    importances = []
    for i in range(X_test.shape[1]):
        X_permuted = X_test.copy()
        np.random.shuffle(X_permuted[:, i])
        with torch.no_grad():
            perm_preds = model(torch.tensor(X_permuted).to(DEVICE)).argmax(1).cpu().numpy()
        perm_acc = accuracy_score(y_test, perm_preds)
        importances.append(baseline_acc - perm_acc)

    sorted_idx = np.argsort(importances)
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_vals = [importances[i] for i in sorted_idx]

    plt.figure(figsize=(8, 6))
    plt.barh(sorted_names, sorted_vals, color='darkorange')
    plt.xlabel("Accuracy Drop")
    plt.title("SAINT — Permutation Feature Importance")
    plt.tight_layout()
    path = os.path.join(base_dir, "saint_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    # --- Graph 3: ROC Curve (multi-class) ---
    with torch.no_grad():
        logits = model(torch.tensor(X_test).to(DEVICE))
        proba = F.softmax(logits, dim=-1).cpu().numpy()

    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(processor.classes_):
        y_binary = (y_test == i).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, proba[:, i])
        roc_auc_val = sk_auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cls} (AUC = {roc_auc_val:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("SAINT — ROC Curve (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(base_dir, "saint_roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    # --- Graph 4: Risk Distribution (Actual vs Predicted) ---
    with torch.no_grad():
        full_logits = model(torch.tensor(X).to(DEVICE))
        full_preds = full_logits.argmax(1).cpu().numpy()

    actual_labels = processor.classes_[y]
    predicted_labels = processor.classes_[full_preds]

    categories = display_order
    actual_counts = [np.sum(actual_labels == c) for c in categories]
    pred_counts = [np.sum(predicted_labels == c) for c in categories]

    x_pos = np.arange(len(categories))
    width = 0.35

    plt.figure(figsize=(8, 6))
    plt.bar(x_pos - width / 2, actual_counts, width, label='Actual', color='steelblue')
    plt.bar(x_pos + width / 2, pred_counts, width, label='Predicted', color='darkorange')
    plt.xticks(x_pos, categories)
    plt.xlabel("Risk Level")
    plt.ylabel("Count")
    plt.title("SAINT — Risk Distribution (Actual vs Predicted)")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(base_dir, "saint_risk_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    # --- Graph 5: Cross-Validation Scores ---
    num_classes = len(processor.classes_)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model = SAINTClassifier(X.shape[1], num_classes,
                                   dim=32, depth=3, heads=4).to(DEVICE)
        opt = torch.optim.AdamW(cv_model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        ds = TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr]))
        dl = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True)

        cv_model.train()
        for _ in range(30):
            for xb, yb in dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                crit(cv_model(xb), yb).backward()
                opt.step()

        cv_model.eval()
        with torch.no_grad():
            out = cv_model(torch.tensor(X[val]).to(DEVICE))
        acc = accuracy_score(y[val], out.argmax(1).cpu().numpy())
        cv_scores.append(acc)

    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    mean_acc = np.mean(cv_scores)

    plt.figure(figsize=(8, 6))
    bars = plt.bar(folds, cv_scores, color='darkorange', edgecolor='black')
    plt.axhline(y=mean_acc, color='red', linestyle='--',
                label=f"Mean = {mean_acc*100:.2f}%")
    plt.ylim(0.9, 1.0)
    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.title("SAINT — 5-Fold Cross Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(base_dir, "saint_cv_scores.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    print("\n  All visualizations saved successfully.")


# ─── MAIN ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 2: SAINT — Self-Attention Intersample Transformer")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    X, y, processor, df = load_data(DATA_PATH)
    num_classes = len(processor.classes_)

    model, X_train, X_test, y_train, y_test, test_dl = train_saint(X, y, num_classes)
    evaluate(model, X_test, y_test, processor.classes_)
    cross_validate(X, y, num_classes)
    save_model(model, MODEL_SAVE)

    results = predict_all(model, df, processor)

    generate_visualizations(model, X_test, y_test, X, y, processor)

    # ── LIVE PREDICTION ──────────────────────────────────────
    patient = {
        "age":          52,
        "gender":       "Female",
        "smoking":      "Yes",
        "asthma_stage": "Asthma",   # ✅ added
        "FEV1":         1.8,
        "FVC":          2.5,
        "PEFR":         220.0
    }
    predict_and_alert(model, processor, patient, city="Chennai")

    print("\n" + "█"*60)
    print("   SAINT pipeline complete.")
    print("█"*60)