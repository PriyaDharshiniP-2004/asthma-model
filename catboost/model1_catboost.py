# ============================================================
#  MODEL 1: CatBoost + Real-Time Pollution + Risk Alerts
#  Asthma Risk Prediction: High / Medium / Low
#  Correlates Patient Health Data + Real-Time Pollution Data
# ============================================================
# INSTALL: pip install catboost scikit-learn pandas numpy requests
# ============================================================

import pandas as pd
import numpy as np
import requests
import warnings
from datetime import datetime
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve, auc)
import matplotlib.pyplot as plt
import seaborn as sns
import os

warnings.filterwarnings("ignore")

# ─── CONFIGURATION ───────────────────────────────────────────
WAQI_API_KEY = "demo"          # FREE key from https://aqicn.org/api/
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "catboost_asthma_model.cbm"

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
        print(f"  [WARN] API: {data['status']} — using fallback")
    except Exception as e:
        print(f"  [ERR] {e} — using fallback")
    return {"city": city, "PM2_5": 35.0, "CO2": 600.0, "NOx": 25.0, "dust": 30.0,
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

# ─── SECTION 2: RISK LABEL ENGINEERING ───────────────────────
def create_risk_label(row) -> str:
    """
    Correlates pollution + clinical data to create risk label.
    This is the CORE of the problem statement:
      - Real-time pollution (PM2.5, dust)
      - Lung function (FEV1, PEFR)
      - Patient history (asthma_stage, age, smoking)
    """
    score = 0

    # --- Pollution Scoring (WHO thresholds) ---
    pm25 = row["PM2_5"]
    if pm25 > 75:    score += 3   # Very High pollution
    elif pm25 > 45:  score += 2   # High pollution
    elif pm25 > 25:  score += 1   # Moderate pollution

    # --- Lung Function Scoring ---
    fev1 = row["FEV1"]
    if fev1 < 1.5:   score += 3   # Severely reduced
    elif fev1 < 2.0: score += 2   # Moderately reduced
    elif fev1 < 2.5: score += 1   # Mildly reduced

    pefr = row["PEFR"]
    if pefr < 200:   score += 3   # Severely reduced
    elif pefr < 300: score += 2   # Moderately reduced
    elif pefr < 400: score += 1   # Mildly reduced

    # --- Patient Risk Factors ---
    if row["asthma_stage"] == "Asthma": score += 2  # Diagnosed asthma
    if row["age"] > 50:                 score += 1  # Older age
    if row["smoking"] == "Yes":         score += 1  # Smoker

    # --- Final Risk Label ---
    if score >= 8:   return "High"
    elif score >= 4: return "Medium"
    return "Low"

# ─── SECTION 3: LOAD DATA ────────────────────────────────────
def load_data(path):
    print("\n" + "="*60)
    print("  STEP 1: Load & Prepare Data")
    print("="*60)
    df = pd.read_csv(path)

    # Create risk label by correlating pollution + health data
    df["risk_level"] = df.apply(create_risk_label, axis=1)

    print(f"  Loaded: {df.shape[0]} rows")
    print(f"  Risk Distribution:\n{df['risk_level'].value_counts().to_string()}")

    # Features: patient details + lung function + pollution + medical history
    features = ["age", "gender", "smoking", "asthma_stage",
                "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
    cat_cols  = ["gender", "smoking", "asthma_stage"]

    return df[features], df["risk_level"], cat_cols, df

# ─── SECTION 4: TRAIN ────────────────────────────────────────
def train_model(X, y, cat_cols):
    print("\n" + "="*60)
    print("  STEP 2: Train CatBoost")
    print("="*60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = CatBoostClassifier(
        iterations            = 1000,
        learning_rate         = 0.05,
        depth                 = 8,
        l2_leaf_reg           = 3,
        loss_function         = "MultiClass",
        eval_metric           = "Accuracy",
        boosting_type         = "Ordered",
        bootstrap_type        = "Bayesian",
        bagging_temperature   = 1.0,
        one_hot_max_size      = 10,
        task_type             = "CPU",
        thread_count          = -1,
        random_seed           = 42,
        verbose               = 100,
        early_stopping_rounds = 50,
    )
    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    test_pool  = Pool(X_test,  y_test,  cat_features=cat_cols)
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)
    return model, X_train, X_test, y_train, y_test

# ─── SECTION 5: EVALUATE ─────────────────────────────────────
def evaluate(model, X_test, y_test):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)
    y_pred = model.predict(X_test).flatten()
    y_prob = model.predict_proba(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy : {acc*100:.2f}%")
    try:
        le  = LabelEncoder().fit(y_test)
        auc = roc_auc_score(le.transform(y_test), y_prob,
                            multi_class="ovr", average="macro")
        print(f"  ROC-AUC  : {auc:.4f}")
    except: pass
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")
    labels = ["High", "Medium", "Low"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("  Confusion Matrix (Actual → rows, Predicted → cols):")
    print(f"  {'':10}" + "".join(f"{l:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:10}" + "".join(f"{cm[i][j]:>8}" for j in range(3)))

# ─── SECTION 6: FEATURE IMPORTANCE ──────────────────────────
def feature_importance(model):
    print("\n" + "="*60)
    print("  STEP 4: Feature Importance")
    print("="*60)
    names  = model.feature_names_
    scores = model.get_feature_importance()
    pairs  = sorted(zip(names, scores), key=lambda x: -x[1])
    print(f"\n  {'Feature':<14} {'Score':>8}  {'Bar'}")
    print(f"  {'─'*45}")
    for n, s in pairs:
        bar = "█" * int(s / 3)
        print(f"  {n:<14} {s:>7.1f}%  {bar}")

# ─── SECTION 7: CROSS VALIDATION ─────────────────────────────
def cross_validate(X, y, cat_cols):
    print("\n" + "="*60)
    print("  STEP 5: 5-Fold Stratified Cross Validation")
    print("="*60)
    skf      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_model = CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=6,
        loss_function="MultiClass", cat_features=cat_cols,
        random_seed=42, verbose=0)
    scores = []
    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model.fit(X.iloc[tr], y.iloc[tr], cat_features=cat_cols, verbose=0)
        acc = accuracy_score(y.iloc[val],
                             cv_model.predict(X.iloc[val]).flatten())
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")
    print(f"\n  Mean: {np.mean(scores)*100:.2f}%  Std: ±{np.std(scores)*100:.2f}%")

# ─── SECTION 8: BATCH PREDICTION ─────────────────────────────
def predict_all(model, df):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    features = ["age", "gender", "smoking", "asthma_stage",
                "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
    X_all = df[features]

    predictions   = model.predict(X_all).flatten()
    probabilities = model.predict_proba(X_all)
    classes       = model.classes_

    results = df.copy()
    results["predicted_risk"] = predictions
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

    output_path = "all_patient_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")
    return results

# ─── SECTION 9: LIVE PREDICTION + ALERT ──────────────────────
def predict_and_alert(model, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 6: Live Prediction & Alert")
    print("="*60)

    # Fetch real-time pollution for the city
    poll = fetch_pollution(city)

    # Combine patient health data + live pollution data
    row = {
        "age":          patient["age"],
        "gender":       patient["gender"],
        "smoking":      patient["smoking"],
        "asthma_stage": patient["asthma_stage"],  # medical history
        "PM2_5":        poll["PM2_5"],             # live pollution
        "dust":         poll["dust"],              # live pollution
        "FEV1":         patient["FEV1"],
        "FVC":          patient["FVC"],
        "PEFR":         patient["PEFR"]
    }

    df_in    = pd.DataFrame([row])
    risk     = model.predict(df_in)[0][0]
    proba    = model.predict_proba(df_in)[0]
    classes  = model.classes_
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

# ─── SECTION 10: VISUALIZATIONS ──────────────────────────────
def generate_visualizations(model, X_test, y_test, X, y, cat_cols, df):
    """Generate and save 5 visualization graphs as PNG files."""
    save_dir = os.path.dirname(os.path.abspath(__file__))
    print("\n" + "=" * 60)
    print("  VISUALIZATIONS: Generating graphs")
    print("=" * 60)

    # --- Graph 1: Confusion Matrix Heatmap ---
    labels = ["High", "Medium", "Low"]
    y_pred = model.predict(X_test).flatten()
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title("CatBoost \u2014 Confusion Matrix", fontsize=14)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(save_dir, "catboost_confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [VIZ] Saved: catboost_confusion_matrix.png")

    # --- Graph 2: Feature Importance Bar Chart ---
    importance = model.get_feature_importance()
    names = model.feature_names_
    pairs = sorted(zip(names, importance), key=lambda x: x[1], reverse=True)
    sorted_names = [p[0] for p in pairs]
    sorted_scores = [p[1] for p in pairs]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_names)))
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(sorted_names)), sorted_scores, color=colors)
    plt.yticks(range(len(sorted_names)), sorted_names)
    for bar, score in zip(bars, sorted_scores):
        plt.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{score:.1f}%", va='center', fontsize=10)
    plt.xlabel("Importance (%)")
    plt.title("CatBoost \u2014 Feature Importance", fontsize=14)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    path = os.path.join(save_dir, "catboost_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [VIZ] Saved: catboost_feature_importance.png")

    # --- Graph 3: ROC Curve (multi-class, one-vs-rest) ---
    le = LabelEncoder().fit(labels)
    y_test_enc = le.transform(y_test)
    y_prob = model.predict_proba(X_test)
    class_colors = ['#e74c3c', '#f39c12', '#27ae60']
    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(labels):
        y_bin = (y_test_enc == i).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=class_colors[i], lw=2,
                 label=f"{cls} (AUC = {roc_auc_val:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("CatBoost \u2014 ROC Curve (One-vs-Rest)", fontsize=14)
    plt.legend(loc='lower right')
    plt.tight_layout()
    path = os.path.join(save_dir, "catboost_roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [VIZ] Saved: catboost_roc_curve.png")

    # --- Graph 4: Risk Distribution (Actual vs Predicted) ---
    actual_counts = df["risk_level"].value_counts()
    pred_all = model.predict(X).flatten()
    pred_counts = pd.Series(pred_all).value_counts()
    risk_labels = ["High", "Medium", "Low"]
    actual_vals = [actual_counts.get(r, 0) for r in risk_labels]
    pred_vals = [pred_counts.get(r, 0) for r in risk_labels]
    x_pos = np.arange(len(risk_labels))
    width = 0.35
    plt.figure(figsize=(8, 6))
    plt.bar(x_pos - width / 2, actual_vals, width, label='Actual', color='#3498db')
    plt.bar(x_pos + width / 2, pred_vals, width, label='Predicted', color='#e67e22')
    plt.xticks(x_pos, risk_labels)
    plt.ylabel("Count")
    plt.title("CatBoost \u2014 Risk Distribution (Actual vs Predicted)", fontsize=14)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "catboost_risk_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [VIZ] Saved: catboost_risk_distribution.png")

    # --- Graph 5: Cross-Validation Scores ---
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_model = CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=6,
        loss_function="MultiClass", cat_features=cat_cols,
        random_seed=42, verbose=0)
    cv_scores = []
    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        cv_model.fit(X.iloc[tr], y.iloc[tr], cat_features=cat_cols, verbose=0)
        acc = accuracy_score(y.iloc[val], cv_model.predict(X.iloc[val]).flatten())
        cv_scores.append(acc)
    mean_score = np.mean(cv_scores)
    plt.figure(figsize=(8, 5))
    bars = plt.bar(range(1, 6), cv_scores, color='#2ecc71', edgecolor='#27ae60', linewidth=1.5)
    plt.axhline(y=mean_score, color='#e74c3c', linestyle='--', linewidth=2,
                label=f"Mean = {mean_score * 100:.2f}%")
    for bar, score in zip(bars, cv_scores):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                 f"{score * 100:.2f}%", ha='center', va='bottom', fontsize=10)
    plt.xlabel("Fold")
    plt.ylabel("Accuracy")
    plt.title("CatBoost \u2014 5-Fold Cross Validation Accuracy", fontsize=14)
    plt.ylim(0.9, 1.0)
    plt.xticks(range(1, 6))
    plt.legend()
    plt.tight_layout()
    path = os.path.join(save_dir, "catboost_cv_scores.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [VIZ] Saved: catboost_cv_scores.png")

    print("\n  All 5 visualizations saved successfully.")

# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 1: CatBoost — Asthma Risk Prediction")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    X, y, cat_cols, df = load_data(DATA_PATH)
    model, X_train, X_test, y_train, y_test = train_model(X, y, cat_cols)
    evaluate(model, X_test, y_test)
    feature_importance(model)
    cross_validate(X, y, cat_cols)
    model.save_model(MODEL_SAVE)
    print(f"\n  Model saved: {MODEL_SAVE}")

    results = predict_all(model, df)

    generate_visualizations(model, X_test, y_test, X, y, cat_cols, df)

    # ── LIVE PREDICTION — change patient details + city here ──
    patient = {
        "age":          52,
        "gender":       "Female",
        "smoking":      "Yes",
        "asthma_stage": "Asthma",   # Asthma / At-Risk / Healthy
        "FEV1":         1.8,
        "FVC":          2.5,
        "PEFR":         220.0
    }
    predict_and_alert(model, patient, city="Chennai")
    # Other cities: "Delhi", "Mumbai", "Kolkata", "Bangalore"

    print("\n" + "█"*60)
    print("   CatBoost pipeline complete.")
    print("█"*60)