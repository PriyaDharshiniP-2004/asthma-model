# ============================================================
#  MODEL 6: TabNet -- Attentive Interpretable Tabular Learning
#  Google Research, AAAI 2021
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install pytorch-tabnet scikit-learn pandas numpy requests torch
# ============================================================

import warnings
import requests
import numpy as np
import pandas as pd
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score,
                             roc_curve, auc as sk_auc)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")
np.random.seed(42)

# --- CONFIGURATION -----------------------------------------------------------
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "tabnet_asthma_model.zip"

ALERT_MESSAGES = {
    "High":   "[DANGER] Stay indoors. Take your inhaler. Contact your doctor immediately.",
    "Medium": "[CAUTION] Limit outdoor activity. Keep inhaler ready. Monitor symptoms.",
    "Low":    "[SAFE] Pollution and health indicators are within safe range today."
}

# --- SECTION 1: REAL-TIME POLLUTION FETCHER -----------------------------------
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
        print(f"  [WARN] {data['status']} -- fallback")
    except Exception as e:
        print(f"  [ERR] {e} -- fallback")
    return {"city": city, "PM2_5": 35.0, "CO2": 600.0, "NOx": 25.0, "dust": 30.0,
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

# --- SECTION 2: RISK LABEL ENGINEERING ---------------------------------------
def create_risk_label(row) -> str:
    """
    Correlates pollution + clinical data -> risk label.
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

# --- SECTION 3: DATA PROCESSOR -----------------------------------------------
class AsthmaDataProcessor:
    """
    TabNet requires:
    - All features numerical (float32)
    - OrdinalEncoder for categorical columns
    - StandardScaler for numerical columns
    - cat_idxs and cat_dims for TabNet's built-in categorical embedding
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

        # TabNet needs categorical column indices and their dimensions
        self.cat_idxs     = list(range(
            len(self.num_cols),
            len(self.num_cols) + len(self.cat_cols)
        ))
        self.cat_dims     = []  # filled during fit_transform

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()

        # Scale numerical features
        df[self.num_cols] = self.scaler.fit_transform(df[self.num_cols])

        # Encode categorical features -> numbers
        df[self.cat_cols] = self.ordinal_enc.fit_transform(df[self.cat_cols])

        # Compute category dimensions (number of unique values per cat column)
        self.cat_dims = [int(df[col].nunique()) for col in self.cat_cols]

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

# --- SECTION 4: LOAD DATA ----------------------------------------------------
def load_data(path: str):
    print("\n" + "="*60)
    print("  STEP 1: Load & Prepare Data")
    print("="*60)

    df = pd.read_csv(path)

    # Correlate pollution + health -> risk label
    df["risk_level"] = df.apply(create_risk_label, axis=1)

    print(f"  Loaded : {df.shape[0]} rows")
    print(f"  Risk Distribution:\n{df['risk_level'].value_counts().to_string()}")

    processor = AsthmaDataProcessor()
    X, y = processor.fit_transform(df)

    print(f"  Feature shape  : {X.shape}")
    print(f"  Cat column idx : {processor.cat_idxs}")
    print(f"  Cat dimensions : {processor.cat_dims}")
    print(f"  Classes        : {processor.classes_}")

    return X, y, processor, df

# --- SECTION 5: TRAIN --------------------------------------------------------
def train_tabnet(X, y, processor):
    """
    TabNet Training:
    ----------------------------------------------------------
    TabNet uses SEQUENTIAL ATTENTION to decide which features
    to focus on at each decision step.

    How a doctor thinks:          How TabNet thinks:
    1. Check lung function        Step 1: Attend to FEV1, PEFR
    2. Check pollution            Step 2: Attend to PM2.5, dust
    3. Check patient history      Step 3: Attend to age, smoking
    4. Final diagnosis            Output: Risk = High

    Key params:
      n_d / n_a          -> width of decision/attention layers
      n_steps            -> number of sequential attention steps
      gamma              -> coefficient for feature reusage
      cat_idxs/cat_dims  -> tells TabNet which columns are categorical
      lambda_sparse      -> sparsity regularization (higher = fewer features per step)
      mask_type          -> "sparsemax" (sharp attention) or "entmax" (sharper)
    ----------------------------------------------------------
    """
    print("\n" + "="*60)
    print("  STEP 2: Train TabNet Attentive Model")
    print("="*60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train : {len(X_train)} | Test : {len(X_test)}")

    # Compute sample weights to handle class imbalance (Medium = only 141 samples)
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    model = TabNetClassifier(
        n_d              = 32,           # width of decision prediction layer
        n_a              = 32,           # width of attention layer
        n_steps          = 5,            # number of sequential attention steps
        gamma            = 1.5,          # feature reusage coefficient
        cat_idxs         = processor.cat_idxs,
        cat_dims         = processor.cat_dims,
        cat_emb_dim      = 2,            # embedding dimension per categorical feature
        lambda_sparse    = 1e-3,         # sparsity regularization
        momentum         = 0.3,          # batch momentum for BatchNorm
        mask_type        = "sparsemax",  # sharp attention mask
        optimizer_fn     = torch.optim.Adam,
        scheduler_fn     = torch.optim.lr_scheduler.StepLR,
        scheduler_params = {"step_size": 10, "gamma": 0.9},
        seed             = 42,
        verbose          = 1,
    )

    print(f"\n  Training TabNet with {5} attention steps...")
    print(f"  Each step learns WHICH features to focus on\n")

    model.fit(
        X_train, y_train,
        eval_set         = [(X_test, y_test)],
        eval_name        = ["val"],
        eval_metric      = ["accuracy"],
        max_epochs       = 200,
        patience         = 25,           # early stopping patience
        batch_size       = 256,
        virtual_batch_size = 128,        # Ghost Batch Norm size
        weights          = sample_weights,
    )

    print(f"\n  TabNet training complete")
    return model, X_train, X_test, y_train, y_test

# --- SECTION 6: EVALUATE -----------------------------------------------------
def evaluate(model, X_test, y_test, label_classes):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)

    y_prob = model.predict_proba(X_test)
    y_pred = model.predict(X_test)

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
    print("  Confusion Matrix (Actual -> rows, Predicted -> cols):")
    print(f"  {'':10}" + "".join(f"{l:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:10}" + "".join(f"{cm[i][j]:>8}" for j in range(3)))

    return y_prob

# --- SECTION 7: FEATURE IMPORTANCE (TABNET ATTENTION) -------------------------
def feature_importance(model, processor, X_train):
    """
    TabNet unique feature -- ATTENTION-BASED feature importance.
    Unlike permutation importance (used in GRANDE), TabNet
    directly tells you what it focused on via learned attention masks.

    This is instance-wise: each patient gets a different attention pattern.
    We aggregate across all training patients for a global view.
    """
    print("\n" + "="*60)
    print("  STEP 4: Feature Importance (Attention Masks)")
    print("="*60)

    feature_names = processor.num_cols + processor.cat_cols

    # TabNet's built-in feature importance (aggregated attention)
    importances = model.feature_importances_

    pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])

    print(f"\n  {'Feature':<14} {'Importance':>12}  {'Bar'}")
    print(f"  {'-'*50}")
    for n, s in pairs:
        bar = "#" * max(1, int(s * 50))
        print(f"  {n:<14} {s:>12.4f}  {bar}")

    # Show per-step attention masks (TabNet unique: what it looks at per step)
    print(f"\n  Per-Step Attention (what TabNet focuses on at each step):")
    explain_matrix, masks = model.explain(X_train[:100])

    print(f"\n  {'Step':<8}", end="")
    for n in feature_names:
        print(f"{n:>12}", end="")
    print()
    print(f"  {'-'*104}")

    if isinstance(masks, dict):
        for step_idx in sorted(masks.keys()):
            avg_mask = np.array(masks[step_idx]).mean(axis=0)
            print(f"  Step {step_idx+1:<3}", end="")
            for val in avg_mask:
                print(f"{val:>12.4f}", end="")
            print()
    elif isinstance(masks, list):
        for step_idx, mask in enumerate(masks):
            avg_mask = np.array(mask).mean(axis=0)
            print(f"  Step {step_idx+1:<3}", end="")
            for val in avg_mask:
                print(f"{val:>12.4f}", end="")
            print()

# --- SECTION 8: CROSS VALIDATION ---------------------------------------------
def cross_validate(X, y, processor):
    print("\n" + "="*60)
    print("  STEP 5: 5-Fold Stratified Cross Validation")
    print("="*60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        sample_weights = compute_sample_weight(class_weight="balanced", y=y[tr])

        cv_model = TabNetClassifier(
            n_d           = 32,
            n_a           = 32,
            n_steps       = 5,
            gamma         = 1.5,
            cat_idxs      = processor.cat_idxs,
            cat_dims      = processor.cat_dims,
            cat_emb_dim   = 2,
            lambda_sparse = 1e-3,
            momentum      = 0.3,
            mask_type     = "sparsemax",
            seed          = 42,
            verbose       = 0,
        )
        cv_model.fit(
            X[tr], y[tr],
            eval_set         = [(X[val], y[val])],
            eval_name        = ["val"],
            eval_metric      = ["accuracy"],
            max_epochs       = 200,
            patience         = 25,
            batch_size       = 256,
            virtual_batch_size = 128,
            weights          = sample_weights,
        )
        y_pred = cv_model.predict(X[val])
        acc    = accuracy_score(y[val], y_pred)
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")

    print(f"\n  Mean : {np.mean(scores)*100:.2f}%")
    print(f"  Std  : +/-{np.std(scores)*100:.2f}%")

# --- SECTION 9: UNCERTAINTY ESTIMATION ----------------------------------------
def uncertainty_estimation(model, X_test, y_test, label_classes):
    """
    Confidence per prediction using TabNet's softmax probabilities.
    Flags patients the model is uncertain about.
    These patients need extra medical attention.
    """
    print("\n" + "="*60)
    print("  STEP 6: Uncertainty Estimation")
    print("="*60)

    y_prob      = model.predict_proba(X_test)
    y_pred      = model.predict(X_test)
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
    print(f"  {'-'*55}")
    for i in uncertain_idx[:10]:
        print(f"  {i:<5} {true_labels[i]:>8} {pred_labels[i]:>12} "
              f"{confidence[i]*100:>11.1f}% {uncertainty[i]*100:>12.1f}%")

# --- SECTION 10: BATCH PREDICTION --------------------------------------------
def predict_all(model, df, processor):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    # Re-transform full dataset
    X_all, _ = processor.fit_transform(df)

    # Get predictions and probabilities
    y_prob  = model.predict_proba(X_all)
    y_pred  = model.predict(X_all)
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
    output_path = "tabnet_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  Full results saved to: {output_path}")

    return results

# --- SECTION 11: LIVE PREDICTION + ALERT -------------------------------------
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
    y_prob     = model.predict_proba(x_row)[0]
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
    print(f"  PM2.5        : {poll['PM2_5']} ug/m3 | Dust: {poll['dust']} | NOx: {poll['NOx']}")
    print(f"\n  RISK LEVEL   : >>> {risk} <<<")
    print(f"  CONFIDENCE   : {confidence:.1f}%")
    print(f"  PROBABILITIES: {prob_map}")
    print(f"\n  ALERT        : {alert}")
    print(f"  Fetched at   : {poll['fetched_at']}")

    return {"risk": risk, "confidence": confidence,
            "probabilities": prob_map, "alert": alert,
            "pollution": poll}

# --- SECTION 12: SAVE / LOAD -------------------------------------------------
def save_model(model, path: str):
    model.save_model(path)
    print(f"\n  Model saved: {path}")

def load_model(path: str):
    model = TabNetClassifier()
    model.load_model(path)
    print(f"  Model loaded: {path}")
    return model

# --- SECTION 13: VISUALIZATION ------------------------------------------------
def generate_visualizations(model, X_test, y_test, X_train, X, y, processor):
    """Generate 5 matplotlib/seaborn visualization graphs for TabNet."""
    print("\n" + "="*60)
    print("  STEP 8: Generating Visualizations")
    print("="*60)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    labels = ["High", "Medium", "Low"]
    feature_names = processor.num_cols + processor.cat_cols
    classes = processor.classes_

    # --- Graph 1: Confusion Matrix ---
    y_pred = model.predict(X_test)
    pred_labels = classes[y_pred]
    true_labels = classes[y_test]
    cm = confusion_matrix(true_labels, pred_labels, labels=labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=labels, yticklabels=labels)
    plt.title("TabNet — Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path1 = os.path.join(base_dir, "tabnet_confusion_matrix.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path1}")

    # --- Graph 2: Feature Importance (Attention Masks) ---
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_vals = importances[sorted_idx]

    plt.figure(figsize=(10, 6))
    plt.barh(sorted_names, sorted_vals, color=sns.color_palette("viridis", len(sorted_names)))
    plt.title("TabNet — Feature Importance (Attention Masks)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    path2 = os.path.join(base_dir, "tabnet_feature_importance.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path2}")

    # --- Graph 3: ROC Curve (One-vs-Rest) ---
    y_prob = model.predict_proba(X_test)
    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(classes):
        y_bin = (y_test == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
        roc_auc_val = sk_auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cls} (AUC = {roc_auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("TabNet — ROC Curve (One-vs-Rest)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path3 = os.path.join(base_dir, "tabnet_roc_curve.png")
    plt.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path3}")

    # --- Graph 4: Risk Distribution (Actual vs Predicted) ---
    y_pred_all = model.predict(X)
    pred_all_labels = classes[y_pred_all]
    actual_all_labels = classes[y]

    actual_counts = pd.Series(actual_all_labels).value_counts().reindex(labels, fill_value=0)
    pred_counts = pd.Series(pred_all_labels).value_counts().reindex(labels, fill_value=0)

    x_pos = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 6))
    plt.bar(x_pos - width/2, actual_counts.values, width, label="Actual", color="#7b2cbf")
    plt.bar(x_pos + width/2, pred_counts.values, width, label="Predicted", color="#c77dff")
    plt.xticks(x_pos, labels)
    plt.title("TabNet — Risk Distribution (Actual vs Predicted)")
    plt.xlabel("Risk Level")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    path4 = os.path.join(base_dir, "tabnet_risk_distribution.png")
    plt.savefig(path4, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path4}")

    # --- Graph 5: 5-Fold Cross Validation Accuracy ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        sample_weights = compute_sample_weight(class_weight="balanced", y=y[tr])

        cv_model = TabNetClassifier(
            n_d           = 32,
            n_a           = 32,
            n_steps       = 5,
            gamma         = 1.5,
            cat_idxs      = processor.cat_idxs,
            cat_dims      = processor.cat_dims,
            cat_emb_dim   = 2,
            lambda_sparse = 1e-3,
            momentum      = 0.3,
            mask_type     = "sparsemax",
            seed          = 42,
            verbose       = 0,
        )
        cv_model.fit(
            X[tr], y[tr],
            eval_set         = [(X[val], y[val])],
            eval_name        = ["val"],
            eval_metric      = ["accuracy"],
            max_epochs       = 200,
            patience         = 25,
            batch_size       = 256,
            virtual_batch_size = 128,
            weights          = sample_weights,
        )
        y_cv_pred = cv_model.predict(X[val])
        acc = accuracy_score(y[val], y_cv_pred)
        cv_scores.append(acc)
        print(f"  CV Fold {fold}: {acc*100:.2f}%")

    plt.figure(figsize=(8, 6))
    folds = list(range(1, 6))
    plt.bar(folds, cv_scores, color=sns.color_palette("mako", 5), edgecolor="black")
    plt.axhline(y=np.mean(cv_scores), color="red", linestyle="--",
                label=f"Mean = {np.mean(cv_scores)*100:.2f}%")
    plt.title("TabNet — 5-Fold Cross Validation Accuracy")
    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.ylim(0.9, 1.0)
    plt.xticks(folds)
    plt.legend()
    plt.tight_layout()
    path5 = os.path.join(base_dir, "tabnet_cv_scores.png")
    plt.savefig(path5, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path5}")

    print("\n  All 5 visualizations generated successfully.")

# --- MAIN ---------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("   MODEL 6: TabNet -- Attentive Interpretable Tabular Learning")
    print("   Google Research, AAAI 2021 -- Sequential Attention")
    print("   Pollution + Patient Health -> Risk Level Alert")
    print("="*60)

    # 1. Load & prepare data
    X, y, processor, df = load_data(DATA_PATH)

    # 2. Train TabNet
    model, X_train, X_test, y_train, y_test = train_tabnet(X, y, processor)

    # 3. Evaluate on test set
    evaluate(model, X_test, y_test, processor.classes_)

    # 4. Feature importance (attention-based -- TabNet unique feature)
    feature_importance(model, processor, X_train)

    # 5. Cross validation
    cross_validate(X, y, processor)

    # 6. Uncertainty estimation
    uncertainty_estimation(model, X_test, y_test, processor.classes_)

    # 7. Save model
    save_model(model, MODEL_SAVE)

    # 8. Batch predict ALL patients -> saves tabnet_all_predictions.csv
    results = predict_all(model, df, processor)

    # 9. Generate visualizations
    generate_visualizations(model, X_test, y_test, X_train, X, y, processor)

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

    print("\n" + "="*60)
    print("   TabNet pipeline complete.")
    print("="*60)
