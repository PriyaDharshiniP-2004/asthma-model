# ============================================================
#  MODEL 4: AutoGluon Tabular — Multi-Layer Ensemble Stacking
#  Amazon Research, 2024
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install autogluon.tabular requests pandas numpy scikit-learn
# ============================================================

import warnings
import requests
import numpy as np
import pandas as pd
from datetime import datetime

from autogluon.tabular import TabularDataset, TabularPredictor

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─── CONFIGURATION ────────────────────────────────────────────
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "autogluon_asthma_model"   # folder, not file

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
    Same scoring logic across all 5 models for fair comparison.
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

# ─── SECTION 3: LOAD DATA ────────────────────────────────────
def load_data(path: str):
    """
    AutoGluon works directly with pandas DataFrames —
    no manual encoding or scaling needed at all.
    It handles everything internally.
    """
    print("\n" + "="*60)
    print("  STEP 1: Load & Prepare Data")
    print("="*60)

    df = pd.read_csv(path)
    df["risk_level"] = df.apply(create_risk_label, axis=1)

    print(f"  Loaded : {df.shape[0]} rows")
    print(f"  Risk Distribution:\n{df['risk_level'].value_counts().to_string()}")

    # AutoGluon uses raw DataFrame — keep all features as-is
    features = ["age", "gender", "smoking", "asthma_stage",
                "PM2_5", "dust", "FEV1", "FVC", "PEFR", "risk_level"]

    df_model = df[features].copy()
    print(f"\n  Features : {features[:-1]}")
    print(f"  Target   : risk_level")
    return df_model, df

# ─── SECTION 4: TRAIN ────────────────────────────────────────
def train_autogluon(df_model: pd.DataFrame):
    """
    AutoGluon Training:
    ─────────────────────────────────────────────────────────
    Automatically trains 15+ models:
      CatBoost, XGBoost, LightGBM, RandomForest,
      ExtraTrees, Neural Nets, KNN, and more.

    Then stacks them in multiple layers:
      Layer 1 → individual models
      Layer 2 → stacking model learns from L1 predictions
      Layer 3 → weighted ensemble of everything

    presets options:
      "medium_quality"  → fast, good accuracy
      "good_quality"    → balanced (recommended)
      "best_quality"    → maximum accuracy, slower
    ─────────────────────────────────────────────────────────
    """
    print("\n" + "="*60)
    print("  STEP 2: Train AutoGluon Multi-Layer Ensemble")
    print("="*60)

    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df_model, test_size=0.2, random_state=42,
        stratify=df_model["risk_level"]
    )

    print(f"  Train : {len(train_df)} | Test : {len(test_df)}")
    print(f"\n  AutoGluon will automatically train 15+ models")
    print(f"  and stack them in multiple layers...\n")

    train_data = TabularDataset(train_df)

    predictor = TabularPredictor(
        label       = "risk_level",
        path        = MODEL_SAVE,
        eval_metric = "accuracy",
        problem_type= "multiclass"
    ).fit(
        train_data,
        presets          = "best_quality",   # maximum accuracy
        time_limit       = 300,              # 5 minutes max
        num_stack_levels = 2,                # 2 stacking layers
        num_bag_folds    = 5,                # 5-fold bagging
        verbosity        = 2
    )

    print(f"\n  ✅ AutoGluon training complete")
    return predictor, train_df, test_df

# ─── SECTION 5: EVALUATE ─────────────────────────────────────
def evaluate(predictor, test_df: pd.DataFrame):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)

    test_data  = TabularDataset(test_df)
    y_test     = test_df["risk_level"].values
    y_pred     = predictor.predict(test_data).values
    y_prob_df  = predictor.predict_proba(test_data)
    y_prob     = y_prob_df.values

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy : {acc*100:.2f}%")

    try:
        from sklearn.preprocessing import LabelEncoder
        le  = LabelEncoder().fit(y_test)
        auc = roc_auc_score(
            le.transform(y_test), y_prob,
            multi_class="ovr", average="macro"
        )
        print(f"  ROC-AUC  : {auc:.4f}")
    except: pass

    print(f"\n  Classification Report:\n"
          f"{classification_report(y_test, y_pred)}")

    labels = ["High", "Medium", "Low"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("  Confusion Matrix (Actual → rows, Predicted → cols):")
    print(f"  {'':10}" + "".join(f"{l:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  {l:10}" + "".join(f"{cm[i][j]:>8}" for j in range(3)))

    return y_prob_df

# ─── SECTION 6: LEADERBOARD ──────────────────────────────────
def show_leaderboard(predictor):
    """
    AutoGluon's unique feature — shows accuracy of every
    individual model it trained, ranked best to worst.
    """
    print("\n" + "="*60)
    print("  STEP 4: Model Leaderboard")
    print("="*60)
    lb = predictor.leaderboard(silent=True)
    print(f"\n  {'Rank':<6} {'Model':<45} {'Val Acc':>9}")
    print(f"  {'─'*65}")
    for i, row in lb.iterrows():
        print(f"  {i+1:<6} {row['model']:<45} {row['score_val']*100:>8.2f}%")

# ─── SECTION 7: FEATURE IMPORTANCE ──────────────────────────
def feature_importance(predictor):
    print("\n" + "="*60)
    print("  STEP 5: Feature Importance")
    print("="*60)

    importance = predictor.feature_importance(
        data           = None,
        feature_stage  = "transformed",
        subsample_size = 500
    )

    print(f"\n  {'Feature':<14} {'Importance':>12}  {'Bar'}")
    print(f"  {'─'*50}")
    for feat, row in importance.iterrows():
        score = row["importance"]
        bar   = "█" * max(1, int(score * 30))
        print(f"  {feat:<14} {score:>12.4f}  {bar}")

# ─── SECTION 8: CROSS VALIDATION ─────────────────────────────
def cross_validate(df_model: pd.DataFrame):
    """
    Manual 5-fold CV since AutoGluon's internal bagging
    already does this — but we run it explicitly for
    fair comparison with other models.
    """
    print("\n" + "="*60)
    print("  STEP 6: 5-Fold Stratified Cross Validation")
    print("="*60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X      = df_model.drop(columns=["risk_level"])
    y      = df_model["risk_level"].values
    scores = []

    for fold, (tr, val) in enumerate(skf.split(X, y), 1):
        train_fold = df_model.iloc[tr]
        val_fold   = df_model.iloc[val]

        cv_pred = TabularPredictor(
            label        = "risk_level",
            path         = f"autogluon_cv_fold{fold}",
            eval_metric  = "accuracy",
            verbosity    = 0
        ).fit(
            TabularDataset(train_fold),
            presets    = "medium_quality",
            time_limit = 60
        )

        preds = cv_pred.predict(TabularDataset(val_fold)).values
        acc   = accuracy_score(val_fold["risk_level"].values, preds)
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")

    print(f"\n  Mean : {np.mean(scores)*100:.2f}%")
    print(f"  Std  : ±{np.std(scores)*100:.2f}%")

# ─── SECTION 9: BATCH PREDICTION ─────────────────────────────
def predict_all(predictor, df: pd.DataFrame):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    features  = ["age", "gender", "smoking", "asthma_stage",
                 "PM2_5", "dust", "FEV1", "FVC", "PEFR"]
    X_all     = TabularDataset(df[features])

    predictions   = predictor.predict(X_all).values
    probabilities = predictor.predict_proba(X_all)

    results = df.copy()
    results["predicted_risk"] = predictions
    results["actual_risk"]    = df["risk_level"]
    results["correct"]        = results["predicted_risk"] == results["actual_risk"]

    for cls in probabilities.columns:
        results[f"prob_{cls}"] = (probabilities[cls].values * 100).round(1)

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

    output_path = "autogluon_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")
    return results

# ─── SECTION 10: LIVE PREDICTION + ALERT ─────────────────────
def predict_and_alert(predictor, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 7: Live Prediction & Alert")
    print("="*60)

    poll = fetch_pollution(city)

    row = {
        "age":          patient["age"],
        "gender":       patient["gender"],
        "smoking":      patient["smoking"],
        "asthma_stage": patient["asthma_stage"],
        "PM2_5":        poll["PM2_5"],
        "dust":         poll["dust"],
        "FEV1":         patient["FEV1"],
        "FVC":          patient["FVC"],
        "PEFR":         patient["PEFR"]
    }

    df_in    = TabularDataset(pd.DataFrame([row]))
    risk     = predictor.predict(df_in).values[0]
    proba_df = predictor.predict_proba(df_in)
    prob_map = {c: f"{float(proba_df[c].values[0])*100:.1f}%"
                for c in proba_df.columns}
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

# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 4: AutoGluon — Multi-Layer Ensemble Stacking")
    print("   Amazon Research 2024 · 15+ Models Auto-Stacked")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    # 1. Load data
    df_model, df = load_data(DATA_PATH)

    # 2. Train AutoGluon ensemble
    predictor, train_df, test_df = train_autogluon(df_model)

    # 3. Evaluate
    evaluate(predictor, test_df)

    # 4. Leaderboard — see all models ranked
    show_leaderboard(predictor)

    # 5. Feature importance
    feature_importance(predictor)

    # 6. Cross validation
    cross_validate(df_model)

    # 7. Batch predict all patients
    results = predict_all(predictor, df)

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
    predict_and_alert(predictor, patient, city="Chennai")

    print("\n" + "█"*60)
    print("   AutoGluon pipeline complete.")
    print("█"*60)