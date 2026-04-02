# ============================================================
#  MODEL 5: GRANDE — Gradient-Based Neural Decision Tree
#  Ensemble for Tabular Data (NeurIPS 2024)
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install GRANDE scikit-learn pandas numpy requests tensorflow
# ============================================================

import warnings
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

from GRANDE import GRANDE

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)
from sklearn.metrics import roc_curve, auc as sk_auc

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── CONFIGURATION ────────────────────────────────────────────
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "grande_asthma_model"

ALERT_MESSAGES = {
    "High":   "🔴 DANGER - Stay indoors. Take your inhaler. Contact your doctor immediately.",
    "Medium": "🟡 CAUTION - Limit outdoor activity. Keep inhaler ready. Monitor symptoms.",
    "Low":    "🟢 SAFE - Pollution and health indicators are within safe range today."
}

# ─── SECTION 1: REAL-TIME POLLUTION FETCHER ──────────────────
def fetch_pollution(city: str) -> dict:
    """Fetch live PM2.5, CO2, NOx, dust from WAQI API."""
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
    """
    Correlates pollution + clinical data → risk label.
    Same scoring logic across all models for fair comparison.
    """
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

# ─── SECTION 3: DATA PROCESSOR ───────────────────────────────
class AsthmaDataProcessor:
    """
    GRANDE requires:
    - All features numerical
    - OrdinalEncoder for categorical columns
    - StandardScaler for numerical columns
    - cat_idx list telling GRANDE which columns are categorical
    """
    def __init__(self):
        self.ordinal_enc  = OrdinalEncoder(
            handle_unknown = "use_encoded_value",
            unknown_value  = -1
        )
        self.scaler       = StandardScaler()
        self.label_enc    = LabelEncoder()
        self.classes_     = None

        self.num_cols     = ["age", "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
        self.cat_cols     = ["gender", "smoking", "asthma_stage"]
        self.all_cols     = self.num_cols + self.cat_cols

        # GRANDE needs to know which column indices are categorical
        self.cat_idx      = list(range(
            len(self.num_cols),
            len(self.num_cols) + len(self.cat_cols)
        ))

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()

        # Scale numerical features
        df[self.num_cols] = self.scaler.fit_transform(df[self.num_cols])

        # Encode categorical features → numbers
        df[self.cat_cols] = self.ordinal_enc.fit_transform(df[self.cat_cols])

        # Encode target labels
        y = self.label_enc.fit_transform(df["risk_level"])
        self.classes_ = self.label_enc.classes_

        X = df[self.all_cols].values.astype(np.float32)
        return X, y

    def transform_single(self, row: dict) -> np.ndarray:
        """Transform a single patient row for live prediction."""
        num_vals = [[row["age"], row["PM2_5"], row["dust"],
                     row["FEV1"], row["FVC"],  row["PEFR"]]]
        scaled   = self.scaler.transform(num_vals)[0]

        cat_vals = [[row["gender"], row["smoking"], row["asthma_stage"]]]
        encoded  = self.ordinal_enc.transform(cat_vals)[0]

        return np.array([*scaled, *encoded], dtype=np.float32)

# ─── SECTION 4: LOAD DATA ────────────────────────────────────
def load_data(path: str):
    print("\n" + "="*60)
    print("  STEP 1: Load & Prepare Data")
    print("="*60)

    df = pd.read_csv(path)

    # Correlate pollution + health → risk label
    df["risk_level"] = df.apply(create_risk_label, axis=1)

    print(f"  Loaded : {df.shape[0]} rows")
    print(f"  Risk Distribution:\n{df['risk_level'].value_counts().to_string()}")

    processor = AsthmaDataProcessor()
    X, y = processor.fit_transform(df)

    print(f"  Feature shape  : {X.shape}")
    print(f"  Cat column idx : {processor.cat_idx}")
    print(f"  Classes        : {processor.classes_}")

    return X, y, processor, df

# ─── SECTION 5: TRAIN ────────────────────────────────────────
def train_grande(X, y, processor):
    """
    GRANDE Training:
    ──────────────────────────────────────────────────────────
    Each tree is DIFFERENTIABLE — trained with backpropagation.

    Unlike XGBoost/CatBoost where splits are hard (yes/no),
    GRANDE uses SOFT splits — gradients flow through the tree.

    Hard split (CatBoost):       Soft split (GRANDE):
    PEFR < 300? YES or NO        PEFR weight = 0.87 (learned)
    Fixed boundary               Smooth boundary
    No gradient                  Backprop flows through

    Key params:
      depth             → how deep each neural tree grows
      n_estimators      → how many neural trees in ensemble
      learning_rate_*   → separate LR for weights/splits/values
      use_class_weights → handles Medium class imbalance
      selected_variables→ feature subsampling per tree
    ──────────────────────────────────────────────────────────
    """
    print("\n" + "="*60)
    print("  STEP 2: Train GRANDE Neural Decision Tree Ensemble")
    print("="*60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train : {len(X_train)} | Test : {len(X_test)}")

    params = {
        "depth":                    5,
        "n_estimators":          2048,
        "learning_rate_weights": 0.005,
        "learning_rate_index":   0.01,
        "learning_rate_values":  0.01,
        "learning_rate_leaf":    0.01,
        "optimizer":             "adam",
        "cosine_decay_steps":    0,
        "loss":                  "crossentropy",
        "focal_loss":            False,
        "temperature":           0.0,
        "from_logits":           True,
        "use_class_weights":     True,   # ✅ handles Medium imbalance
        "dropout":               0.0,
        "selected_variables":    0.8,    # 80% features per tree
        "data_subset_fraction":  1.0,
    }

    args = {
        "cat_idx":              processor.cat_idx,
        "objective":            "classification",
        "verbose":              1,
        "epochs":               1000,
        "early_stopping_epochs": 25,
        "batch_size":           64,
    }

    model = GRANDE(params=params, args=args)

    print(f"\n  Training {params['n_estimators']} neural trees...")
    print(f"  Each tree uses backpropagation through soft splits\n")

    model.fit(
        X_train, y_train,
        X_val = X_test,
        y_val = y_test,
    )

    print(f"\n  ✅ GRANDE training complete")
    return model, X_train, X_test, y_train, y_test

# ─── SECTION 6: EVALUATE ─────────────────────────────────────
def evaluate(model, X_test, y_test, label_classes):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)

    y_prob = model.predict(X_test)        # returns probabilities
    y_pred = np.argmax(y_prob, axis=1)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy : {acc*100:.2f}%")

    try:
        auc = roc_auc_score(y_test, y_prob,
                            multi_class="ovr", average="macro")
        print(f"  ROC-AUC  : {auc:.4f}")
    except: pass

    pred_labels = label_classes[y_pred]
    true_labels = label_classes[y_test]
    print(f"\n  Classification Report:\n"
          f"{classification_report(true_labels, pred_labels)}")

    labels = ["High", "Medium", "Low"]
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)
    print("  Confusion Matrix (Actual → rows, Predicted → cols):")
    print(f"  {'':10}" + "".join(f"{l:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:10}" + "".join(f"{cm[i][j]:>8}" for j in range(3)))

    return y_prob

# ─── SECTION 7: FEATURE IMPORTANCE ──────────────────────────
def feature_importance(model, processor, X_train, y_train):
    """
    GRANDE instance-wise feature importance.
    Shows which features the neural trees relied on most
    across all patients — using permutation importance.
    """
    print("\n" + "="*60)
    print("  STEP 4: Feature Importance")
    print("="*60)

    feature_names = processor.num_cols + processor.cat_cols
    baseline_prob = model.predict(X_train)
    baseline_acc  = accuracy_score(y_train, np.argmax(baseline_prob, axis=1))

    importances = []
    print(f"\n  Computing permutation importance...")
    print(f"  Baseline accuracy: {baseline_acc*100:.2f}%\n")

    for i, fname in enumerate(feature_names):
        X_permuted       = X_train.copy()
        X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
        perm_prob        = model.predict(X_permuted)
        perm_acc         = accuracy_score(y_train, np.argmax(perm_prob, axis=1))
        drop             = baseline_acc - perm_acc   # accuracy drop = importance
        importances.append(drop)

    pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])

    print(f"  {'Feature':<14} {'Importance':>12}  {'Bar'}")
    print(f"  {'─'*50}")
    for n, s in pairs:
        bar = "█" * max(1, int(abs(s) * 300))
        print(f"  {n:<14} {s:>11.4f}  {bar}")

# ─── SECTION 8: CROSS VALIDATION ─────────────────────────────
def cross_validate(X, y, processor):
    print("\n" + "="*60)
    print("  STEP 5: 5-Fold Stratified Cross Validation")
    print("="*60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    # Smaller params for CV speed
    cv_params = {
        "depth":                    5,
        "n_estimators":           512,   # smaller for CV speed
        "learning_rate_weights": 0.005,
        "learning_rate_index":   0.01,
        "learning_rate_values":  0.01,
        "learning_rate_leaf":    0.01,
        "optimizer":             "adam",
        "cosine_decay_steps":    0,
        "loss":                  "crossentropy",
        "focal_loss":            False,
        "temperature":           0.0,
        "from_logits":           True,
        "use_class_weights":     True,
        "dropout":               0.0,
        "selected_variables":    0.8,
        "data_subset_fraction":  1.0,
    }

    cv_args = {
        "cat_idx":              processor.cat_idx,
        "objective":            "classification",
        "verbose":              0,
        "epochs":               200,
        "early_stopping_epochs": 20,
        "batch_size":           64,
    }

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model = GRANDE(params=cv_params, args=cv_args)
        cv_model.fit(
            X[tr], y[tr],
            X_val = X[val],
            y_val = y[val],
        )
        y_prob = cv_model.predict(X[val])
        y_pred = np.argmax(y_prob, axis=1)
        acc    = accuracy_score(y[val], y_pred)
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")

    print(f"\n  Mean : {np.mean(scores)*100:.2f}%")
    print(f"  Std  : ±{np.std(scores)*100:.2f}%")

# ─── SECTION 9: UNCERTAINTY ESTIMATION ───────────────────────
def uncertainty_estimation(model, X_test, y_test, label_classes):
    """
    GRANDE unique feature — confidence per prediction.
    Flags patients the model is uncertain about.
    These patients need extra medical attention.
    """
    print("\n" + "="*60)
    print("  STEP 6: Uncertainty Estimation")
    print("="*60)

    y_prob      = model.predict(X_test)
    y_pred      = np.argmax(y_prob, axis=1)
    confidence  = np.max(y_prob, axis=1)
    uncertainty = 1 - confidence

    pred_labels = label_classes[y_pred]
    true_labels = label_classes[y_test]

    uncertain_idx = np.where(uncertainty > 0.3)[0]

    print(f"\n  Total test patients      : {len(X_test)}")
    print(f"  High uncertainty ( >30%) : {len(uncertain_idx)}")
    print(f"\n  Patients needing extra medical review:\n")
    print(f"  {'#':<5} {'True':>8} {'Predicted':>12} "
          f"{'Confidence':>12} {'Uncertainty':>13}")
    print(f"  {'─'*55}")
    for i in uncertain_idx[:10]:
        print(f"  {i:<5} {true_labels[i]:>8} {pred_labels[i]:>12} "
              f"{confidence[i]*100:>11.1f}% {uncertainty[i]*100:>12.1f}%")

# ─── SECTION 10: BATCH PREDICTION ────────────────────────────
def predict_all(model, df, processor):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    # Re-transform full dataset
    X_all, _ = processor.fit_transform(df)

    # Get predictions and probabilities
    y_prob  = model.predict(X_all)
    y_pred  = np.argmax(y_prob, axis=1)
    classes = processor.classes_

    # Build result dataframe
    results = df.copy()
    results["predicted_risk"] = classes[y_pred]
    results["actual_risk"]    = df["risk_level"]
    results["correct"]        = results["predicted_risk"] == results["actual_risk"]
    results["confidence"]     = (np.max(y_prob, axis=1) * 100).round(1)

    # Add probability per class
    for i, cls in enumerate(classes):
        results[f"prob_{cls}"] = (y_prob[:, i] * 100).round(1)

    # Add alert messages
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
                    "actual_risk", "predicted_risk", "confidence", "correct"]
    print(f"\n  Sample (first 10 rows):")
    print(results[display_cols].head(10).to_string(index=False))

    # Save full results to CSV
    output_path = "grande_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")

    return results

# ─── SECTION 11: LIVE PREDICTION + ALERT ─────────────────────
def predict_and_alert(model, processor, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 7: Live Prediction & Alert")
    print("="*60)

    # Fetch real-time pollution
    poll = fetch_pollution(city)

    # Combine patient data + live pollution
    patient_with_poll = {
        **patient,
        "PM2_5": poll["PM2_5"],
        "dust":  poll["dust"]
    }

    x_row      = processor.transform_single(patient_with_poll).reshape(1, -1)
    y_prob     = model.predict(x_row)[0]
    pred_idx   = np.argmax(y_prob)
    confidence = float(np.max(y_prob)) * 100

    classes  = processor.classes_
    risk     = classes[pred_idx]
    prob_map = {c: f"{float(p)*100:.1f}%" for c, p in zip(classes, y_prob)}
    alert    = ALERT_MESSAGES.get(risk, "Unknown")

    print(f"\n  Patient      : Age={patient['age']} | Gender={patient['gender']} | Smoking={patient['smoking']}")
    print(f"  Asthma Stage : {patient['asthma_stage']}")
    print(f"  Lungs        : FEV1={patient['FEV1']} | FVC={patient['FVC']} | PEFR={patient['PEFR']}")
    print(f"  City         : {city}")
    print(f"  PM2.5        : {poll['PM2_5']} µg/m³ | Dust: {poll['dust']} | NOx: {poll['NOx']}")
    print(f"\n  RISK LEVEL   : >>> {risk} <<<")
    print(f"  CONFIDENCE   : {confidence:.1f}%")
    print(f"  PROBABILITIES: {prob_map}")
    print(f"\n  ALERT        : {alert}")
    print(f"  Fetched at   : {poll['fetched_at']}")

    return {"risk": risk, "confidence": confidence,
            "probabilities": prob_map, "alert": alert,
            "pollution": poll}

# ─── SECTION 12: SAVE / LOAD ──────────────────────────────────
def save_model(model, path: str):
    model.save_weights(path + ".weights.h5")
    print(f"\n  ✅ Model weights saved: {path}.weights.h5")

def load_model(path: str, processor):
    """Re-create a GRANDE model and load saved weights."""
    params = {
        "depth": 5, "n_estimators": 2048,
        "learning_rate_weights": 0.005, "learning_rate_index": 0.01,
        "learning_rate_values": 0.01, "learning_rate_leaf": 0.01,
        "optimizer": "adam", "cosine_decay_steps": 0,
        "loss": "crossentropy", "focal_loss": False,
        "temperature": 0.0, "from_logits": True,
        "use_class_weights": True, "dropout": 0.0,
        "selected_variables": 0.8, "data_subset_fraction": 1.0,
    }
    args = {
        "cat_idx": processor.cat_idx,
        "objective": "classification",
        "verbose": 0,
    }
    model = GRANDE(params=params, args=args)
    model.load_weights(path + ".weights.h5")
    print(f"  ✅ Model weights loaded: {path}.weights.h5")
    return model

# ─── SECTION 13: VISUALIZATION ───────────────────────────────
def generate_visualizations(model, X_test, y_test, X_train, y_train, X, y, processor):
    """Generate and save 5 matplotlib/seaborn visualization graphs."""
    print("\n" + "=" * 60)
    print("  STEP 8: Generating Visualizations")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    labels = ["High", "Medium", "Low"]
    label_classes = processor.classes_

    # ── Graph 1: Confusion Matrix ────────────────────────────
    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)
    true_labels = label_classes[y_test]
    pred_labels = label_classes[y_pred]

    cm = confusion_matrix(true_labels, pred_labels, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("GRANDE — Confusion Matrix")
    plt.tight_layout()
    path1 = os.path.join(base_dir, "grande_confusion_matrix.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path1}")

    # ── Graph 2: Feature Importance (Permutation) ────────────
    feature_names = processor.num_cols + processor.cat_cols
    baseline_prob = model.predict(X_train)
    baseline_acc = accuracy_score(y_train, np.argmax(baseline_prob, axis=1))

    importances = []
    for i in range(len(feature_names)):
        X_permuted = X_train.copy()
        X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
        perm_prob = model.predict(X_permuted)
        perm_acc = accuracy_score(y_train, np.argmax(perm_prob, axis=1))
        importances.append(baseline_acc - perm_acc)

    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1])
    feat_names_sorted = [p[0] for p in pairs]
    imp_sorted = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_names_sorted, imp_sorted, color="teal")
    ax.set_xlabel("Accuracy Drop (Importance)")
    ax.set_title("GRANDE — Permutation Feature Importance")
    plt.tight_layout()
    path2 = os.path.join(base_dir, "grande_feature_importance.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path2}")

    # ── Graph 3: ROC Curve (One-vs-Rest) ─────────────────────
    from sklearn.preprocessing import label_binarize
    n_classes = len(label_classes)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc_val = sk_auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{label_classes[i]} (AUC = {roc_auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("GRANDE — ROC Curve (One-vs-Rest)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path3 = os.path.join(base_dir, "grande_roc_curve.png")
    plt.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path3}")

    # ── Graph 4: Risk Distribution (Actual vs Predicted) ─────
    y_prob_all = model.predict(X)
    y_pred_all = np.argmax(y_prob_all, axis=1)
    actual_labels = label_classes[y]
    predicted_labels = label_classes[y_pred_all]

    actual_counts = pd.Series(actual_labels).value_counts().reindex(labels, fill_value=0)
    pred_counts = pd.Series(predicted_labels).value_counts().reindex(labels, fill_value=0)

    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x_pos - width / 2, actual_counts.values, width, label="Actual", color="steelblue")
    ax.bar(x_pos + width / 2, pred_counts.values, width, label="Predicted", color="coral")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count")
    ax.set_title("GRANDE — Risk Distribution (Actual vs Predicted)")
    ax.legend()
    plt.tight_layout()
    path4 = os.path.join(base_dir, "grande_risk_distribution.png")
    plt.savefig(path4, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path4}")

    # ── Graph 5: 5-Fold Cross Validation Accuracy ────────────
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    cv_params = {
        "depth":                    5,
        "n_estimators":           512,
        "learning_rate_weights": 0.005,
        "learning_rate_index":   0.01,
        "learning_rate_values":  0.01,
        "learning_rate_leaf":    0.01,
        "optimizer":             "adam",
        "cosine_decay_steps":    0,
        "loss":                  "crossentropy",
        "focal_loss":            False,
        "temperature":           0.0,
        "from_logits":           True,
        "use_class_weights":     True,
        "dropout":               0.0,
        "selected_variables":    0.8,
        "data_subset_fraction":  1.0,
    }
    cv_args = {
        "cat_idx":              processor.cat_idx,
        "objective":            "classification",
        "verbose":              0,
        "epochs":               200,
        "early_stopping_epochs": 20,
        "batch_size":           64,
    }

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model = GRANDE(params=cv_params, args=cv_args)
        cv_model.fit(X[tr], y[tr], X_val=X[val], y_val=y[val])
        fold_prob = cv_model.predict(X[val])
        fold_pred = np.argmax(fold_prob, axis=1)
        acc = accuracy_score(y[val], fold_pred)
        cv_scores.append(acc)
        print(f"  [Viz CV] Fold {fold}: {acc*100:.2f}%")

    folds = [f"Fold {i}" for i in range(1, 6)]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(folds, cv_scores, color="mediumseagreen", edgecolor="black")
    ax.axhline(y=np.mean(cv_scores), color="red", linestyle="--",
               label=f"Mean = {np.mean(cv_scores)*100:.2f}%")
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("GRANDE — 5-Fold Cross Validation Accuracy")
    ax.legend()
    for bar, score in zip(bars, cv_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{score*100:.2f}%", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    path5 = os.path.join(base_dir, "grande_cv_scores.png")
    plt.savefig(path5, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path5}")

    print("\n  All 5 visualizations saved successfully.")

# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 5: GRANDE — Neural Decision Tree Ensemble")
    print("   NeurIPS 2024 · Differentiable Trees + Uncertainty")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    # 1. Load & prepare data
    X, y, processor, df = load_data(DATA_PATH)

    # 2. Train GRANDE
    model, X_train, X_test, y_train, y_test = train_grande(X, y, processor)

    # 3. Evaluate on test set
    evaluate(model, X_test, y_test, processor.classes_)

    # 4. Feature importance (permutation-based)
    feature_importance(model, processor, X_train, y_train)

    # 5. Cross validation
    cross_validate(X, y, processor)

    # 6. Uncertainty estimation (GRANDE unique feature)
    uncertainty_estimation(model, X_test, y_test, processor.classes_)

    # 7. Save model
    save_model(model, MODEL_SAVE)

    # 8. Batch predict ALL patients → saves grande_all_predictions.csv
    results = predict_all(model, df, processor)

    # 9. Generate visualizations
    generate_visualizations(model, X_test, y_test, X_train, y_train, X, y, processor)

    # 10. Live prediction
    patient = {
        "age":          52,
        "gender":       "Female",
        "smoking":      "Yes",
        "asthma_stage": "Asthma",
        "FEV1":         1.8,
        "FVC":          2.5,
        "PEFR":         220.0
    }
    predict_and_alert(model, processor, patient, city="Chennai")

    print("\n" + "█"*60)
    print("   GRANDE pipeline complete.")
    print("█"*60)
