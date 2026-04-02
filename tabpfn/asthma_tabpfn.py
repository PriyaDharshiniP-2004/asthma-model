# ============================================================
#  MODEL 3: TabPFN v2 — Prior-Fitted Networks v2
#  In-Context Learning for Tabular Data (Prior Labs, 2024)
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install tabpfn scikit-learn pandas numpy requests
# ============================================================

import warnings
import requests
import numpy as np
import pandas as pd
from datetime import datetime

from tabpfn import TabPFNClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── CONFIGURATION ────────────────────────────────────────────
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "tabpfn_asthma_model.pkl"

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
    Same scoring logic used across all models for fair comparison.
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
    Handles encoding for TabPFN.
    TabPFN requires all features to be numerical —
    so we encode categorical columns using OrdinalEncoder.
    """
    def __init__(self):
        self.ordinal_enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
        self.label_enc   = LabelEncoder()
        self.classes_    = None
        self.cat_cols    = ["gender", "smoking", "asthma_stage"]
        self.num_cols    = ["age", "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
        self.all_cols    = self.num_cols + self.cat_cols

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()

        # Encode categorical columns
        df[self.cat_cols] = self.ordinal_enc.fit_transform(df[self.cat_cols])

        # Encode target labels
        y = self.label_enc.fit_transform(df["risk_level"])
        self.classes_ = self.label_enc.classes_

        X = df[self.all_cols].values.astype(np.float32)
        return X, y

    def transform_single(self, row: dict) -> np.ndarray:
        """Transform a single patient row for live prediction."""
        cat_vals = [[row["gender"], row["smoking"], row["asthma_stage"]]]
        cat_enc  = self.ordinal_enc.transform(cat_vals)[0]
        num_vals = [row["age"], row["PM2_5"], row["dust"],
                    row["FEV1"], row["FVC"], row["PEFR"]]
        return np.array([*num_vals, *cat_enc], dtype=np.float32)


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

    print(f"  Feature shape : {X.shape}")
    print(f"  Classes       : {processor.classes_}")
    return X, y, processor, df

# ─── SECTION 5: TRAIN ────────────────────────────────────────
def train_tabpfn(X, y):
    """
    TabPFN v2 Training:
    ─────────────────────────────────────────────
    NO training loop needed.
    TabPFN was pre-trained on 10M+ synthetic datasets.
    It uses in-context learning — your training data
    becomes the "context" and it predicts instantly.

    fit() just stores the training data as context.
    predict() does all the heavy lifting at inference.
    ─────────────────────────────────────────────
    """
    print("\n" + "="*60)
    print("  STEP 2: Fit TabPFN v2")
    print("="*60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train : {len(X_train)} | Test : {len(X_test)}")
    print(f"\n  ⚡ TabPFN requires NO training loop.")
    print(f"  ⚡ Training data is used as in-context memory.")
    print(f"  ⚡ Fitting now...")

    # TabPFN v2 — N_ensemble_configurations controls
    # how many ensemble forward passes to run
    # More = better accuracy, slower inference
    model = TabPFNClassifier(
        n_estimators          = 32,    # ensemble configurations
        ignore_pretraining_limits = True  # allow > 1000 rows
    )

    import time
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\n  ✅ Fit complete in {elapsed:.2f} seconds")
    print(f"  (No epochs, no backprop — pure in-context learning)")

    return model, X_train, X_test, y_train, y_test

# ─── SECTION 6: EVALUATE ─────────────────────────────────────
def evaluate(model, X_test, y_test, label_classes):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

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
def feature_importance(model, processor):
    """
    TabPFN doesn't have built-in feature importance.
    We use permutation importance — shuffle one feature
    at a time and measure accuracy drop.
    Bigger drop = more important feature.
    """
    print("\n" + "="*60)
    print("  STEP 4: Permutation Feature Importance")
    print("="*60)

    from sklearn.inspection import permutation_importance

    # Use stored training data for importance calculation
    X_tr = model.X_train_ if hasattr(model, 'X_train_') else None
    if X_tr is None:
        print("  [SKIP] Feature importance requires stored training data.")
        return

    y_tr = model.y_train_
    result = permutation_importance(
        model, X_tr, y_tr,
        n_repeats=10,
        random_state=42,
        scoring="accuracy"
    )

    feature_names = processor.num_cols + processor.cat_cols
    pairs = sorted(
        zip(feature_names, result.importances_mean),
        key=lambda x: -x[1]
    )

    print(f"\n  {'Feature':<14} {'Score':>8}  {'Bar'}")
    print(f"  {'─'*45}")
    for n, s in pairs:
        bar = "█" * max(1, int(s * 200))
        print(f"  {n:<14} {s:>7.4f}  {bar}")

# ─── SECTION 8: CROSS VALIDATION ─────────────────────────────
def cross_validate(X, y, label_classes):
    print("\n" + "="*60)
    print("  STEP 5: 5-Fold Stratified Cross Validation")
    print("="*60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model = TabPFNClassifier(
            n_estimators=16,
            ignore_pretraining_limits=True
        )
        cv_model.fit(X[tr], y[tr])
        acc = accuracy_score(y[val], cv_model.predict(X[val]))
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")

    print(f"\n  Mean : {np.mean(scores)*100:.2f}%")
    print(f"  Std  : ±{np.std(scores)*100:.2f}%")

# ─── SECTION 9: BATCH PREDICTION ─────────────────────────────
def predict_all(model, df, processor):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    X_all, _ = processor.fit_transform(df)

    predictions   = model.predict(X_all)
    probabilities = model.predict_proba(X_all)
    classes       = processor.classes_

    results = df.copy()
    results["predicted_risk"] = classes[predictions]
    results["actual_risk"]    = df["risk_level"]
    results["correct"]        = results["predicted_risk"] == results["actual_risk"]

    for i, cls in enumerate(classes):
        results[f"prob_{cls}"] = (probabilities[:, i] * 100).round(1)

    results["alert"] = results["predicted_risk"].map(ALERT_MESSAGES)

    print(f"\n  Total patients : {len(results)}")
    print(f"  Correct        : {results['correct'].sum()}")
    print(f"  Accuracy       : {results['correct'].mean()*100:.2f}%")
    print(f"\n  Risk Distribution (Predicted):")
    print(results["predicted_risk"].value_counts().to_string())

    display_cols = ["age", "gender", "smoking", "asthma_stage",
                    "FEV1", "PEFR", "PM2_5",
                    "actual_risk", "predicted_risk", "correct"]
    print(f"\n  Sample (first 10 rows):")
    print(results[display_cols].head(10).to_string(index=False))

    output_path = "tabpfn_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")
    return results

# ─── SECTION 10: LIVE PREDICTION + ALERT ─────────────────────
def predict_and_alert(model, processor, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 6: Live Prediction & Alert")
    print("="*60)

    # Fetch real-time pollution
    poll = fetch_pollution(city)

    # Combine patient data + live pollution
    patient_with_poll = {
        **patient,
        "PM2_5": poll["PM2_5"],
        "dust":  poll["dust"]
    }

    x_row = processor.transform_single(patient_with_poll).reshape(1, -1)

    # Predict
    pred_idx = model.predict(x_row)[0]
    proba    = model.predict_proba(x_row)[0]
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

    return {"risk": risk, "probabilities": prob_map,
            "alert": alert, "pollution": poll}

# ─── SECTION 11: SAVE / LOAD ──────────────────────────────────
def save_model(model, path: str):
    import pickle
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n  ✅ Model saved: {path}")

def load_model(path: str):
    import pickle
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"  ✅ Model loaded: {path}")
    return model

# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 3: TabPFN v2 — In-Context Learning")
    print("   Prior Labs 2024 · No Training Loop Required")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    # 1. Load & prepare data
    X, y, processor, df = load_data(DATA_PATH)

    # 2. Fit TabPFN (no training loop — instant!)
    model, X_train, X_test, y_train, y_test = train_tabpfn(X, y)

    # 3. Evaluate on test set
    evaluate(model, X_test, y_test, processor.classes_)

    # 4. Feature importance (permutation-based)
    feature_importance(model, processor)

    # 5. Cross validation
    cross_validate(X, y, processor.classes_)

    # 6. Save model
    save_model(model, MODEL_SAVE)

    # 7. Batch predict all patients
    results = predict_all(model, df, processor)

    # 8. Live prediction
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
    print("   TabPFN v2 pipeline complete.")
    print("█"*60)
