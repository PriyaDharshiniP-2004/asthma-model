# ============================================================
#  MODEL 7: FT-Transformer — Feature Tokenizer + Transformer
#  Gorishniy et al., NeurIPS 2021
#  Asthma Risk Prediction: High / Medium / Low
# ============================================================
# INSTALL:
#   pip install torch scikit-learn pandas numpy requests
# ============================================================

import warnings
import requests
import math
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                            accuracy_score, roc_auc_score, roc_curve,
                            auc as sk_auc)
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── CONFIGURATION ────────────────────────────────────────────
WAQI_API_KEY = "demo"
DATA_PATH    = "asthma_dataset_corrected.csv"
MODEL_SAVE   = "ft_transformer_asthma_model.pt"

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
    FT-Transformer requires:
    - Numerical features scaled with StandardScaler
    - Categorical features encoded with OrdinalEncoder (used as embedding indices)
    - Separate handling: numerical → linear projection, categorical → embedding lookup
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

        self.cat_dims     = []   # filled during fit_transform

    def fit_transform(self, df: pd.DataFrame):
        df = df.copy()

        # Scale numerical features
        df[self.num_cols] = self.scaler.fit_transform(df[self.num_cols])

        # Encode categorical features → integer indices
        df[self.cat_cols] = self.ordinal_enc.fit_transform(df[self.cat_cols])

        # Category dimensions (number of unique values per categorical column)
        self.cat_dims = [int(df[col].nunique()) for col in self.cat_cols]

        # Encode target labels
        y = self.label_enc.fit_transform(df["risk_level"])
        self.classes_ = self.label_enc.classes_

        X_num = df[self.num_cols].values.astype(np.float32)
        X_cat = df[self.cat_cols].values.astype(np.int64)
        return X_num, X_cat, y

    def transform_single(self, row: dict):
        """Transform a single patient row for live prediction."""
        num_vals = [[row["age"], row["PM2_5"], row["dust"],
                    row["FEV1"], row["FVC"],  row["PEFR"]]]
        scaled   = self.scaler.transform(num_vals).astype(np.float32)

        cat_vals = [[row["gender"], row["smoking"], row["asthma_stage"]]]
        encoded  = self.ordinal_enc.transform(cat_vals).astype(np.int64)

        return scaled, encoded

# ─── SECTION 4: FT-TRANSFORMER MODEL ────────────────────────
class NumericalTokenizer(nn.Module):
    """
    Converts each numerical feature into a d_token-dimensional vector.
    Each feature gets its own linear projection: scalar → token.

    Example (d_token=64):
    age=52      → [0.12, -0.34, ..., 0.87]  (64-dim token)
    PM2_5=82.1  → [0.45, 0.22, ..., -0.11]  (64-dim token)
    FEV1=1.8    → [-0.67, 0.91, ..., 0.33]  (64-dim token)
    """
    def __init__(self, n_num_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_num_features, d_token))
        self.bias   = nn.Parameter(torch.empty(n_num_features, d_token))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_num_features)
        # output: (batch, n_num_features, d_token)
        return x.unsqueeze(-1) * self.weight[None] + self.bias[None]


class FTTransformer(nn.Module):
    """
    FT-Transformer Architecture (Gorishniy et al., NeurIPS 2021):
    ──────────────────────────────────────────────────────────────
    Each feature becomes a TOKEN — just like words in NLP.

    Numerical features: scalar → learned linear projection → token
    Categorical features: index → learned embedding lookup → token
    [CLS] token: special learnable token for classification

    All tokens go through standard Transformer encoder layers.
    The [CLS] token's final representation → classification head.

    Why this works for tabular data:
    - Self-attention captures feature-feature interactions
    - Each feature "sees" every other feature at every layer
    - Unlike TabNet (sequential attention), FT-Transformer uses
    FULL attention — all features attend to all features at once

    Architecture:
    Input:    [CLS] [age] [PM2.5] [dust] [FEV1] [FVC] [PEFR] [gender] [smoking] [asthma]
                ↓      ↓      ↓      ↓     ↓      ↓     ↓       ↓        ↓         ↓
    Tokenize: [cls] [tok1] [tok2] [tok3] [tok4] [tok5] [tok6]  [tok7]  [tok8]    [tok9]
                ↓      ↓      ↓      ↓     ↓      ↓     ↓       ↓        ↓         ↓
    Transformer Encoder (multi-head self-attention × N layers)
                ↓
            [CLS output] → Linear → Softmax → [High, Medium, Low]
    ──────────────────────────────────────────────────────────────
    """
    def __init__(
        self,
        n_num_features: int,      # number of numerical features (6)
        cat_dims: list,           # [n_unique per categorical feature]
        n_classes: int,           # number of output classes (3)
        d_token: int    = 64,    # dimensionality of each feature token
        n_heads: int    = 4,     # number of attention heads
        n_layers: int   = 3,     # number of transformer encoder layers
        d_ffn: int      = 128,   # feed-forward hidden dimension
        dropout: float  = 0.1,   # dropout rate
        cat_emb_dim: int = 64,   # embedding dim per categorical feature
    ):
        super().__init__()

        self.n_num_features = n_num_features
        self.cat_dims       = cat_dims
        self.d_token        = d_token

        # ── Numerical Tokenizer ──
        self.num_tokenizer = NumericalTokenizer(n_num_features, d_token)

        # ── Categorical Embeddings ──
        # Each categorical feature gets its own embedding table
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_categories, d_token)
            for num_categories in cat_dims
        ])

        # ── [CLS] Token ──
        # Learnable classification token (like BERT's [CLS])
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        # ── Transformer Encoder ──
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_token,
            nhead           = n_heads,
            dim_feedforward  = d_ffn,
            dropout         = dropout,
            activation      = "gelu",
            batch_first     = True,
            norm_first      = True,    # Pre-LayerNorm (more stable)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = n_layers,
        )

        # ── Classification Head ──
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
            nn.Linear(d_token, n_classes),
        )

        # ── Feature Attention Storage (for interpretability) ──
        self.last_attention_weights = None

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """
        x_num: (batch, n_num_features)  — scaled numerical values
        x_cat: (batch, n_cat_features)  — integer category indices
        """
        batch_size = x_num.size(0)

        # Tokenize numerical features → (batch, n_num, d_token)
        num_tokens = self.num_tokenizer(x_num)

        # Embed categorical features → (batch, n_cat, d_token)
        cat_tokens = torch.stack([
            emb(x_cat[:, i])
            for i, emb in enumerate(self.cat_embeddings)
        ], dim=1)

        # Prepend [CLS] token → (batch, 1 + n_num + n_cat, d_token)
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)

        # Pass through Transformer encoder
        transformed = self.transformer(tokens)

        # Extract [CLS] token output → (batch, d_token)
        cls_output = transformed[:, 0]

        # Classification head → (batch, n_classes)
        logits = self.head(cls_output)
        return logits

    def get_attention_map(self, x_num: torch.Tensor, x_cat: torch.Tensor):
        """
        Extract attention weights from last transformer layer.
        Shows which features the model attends to for each prediction.
        """
        batch_size = x_num.size(0)

        num_tokens = self.num_tokenizer(x_num)
        cat_tokens = torch.stack([
            emb(x_cat[:, i])
            for i, emb in enumerate(self.cat_embeddings)
        ], dim=1)

        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)

        # Hook into the last transformer layer's self-attention
        attn_weights = []
        def hook_fn(module, input, output):
            # For nn.MultiheadAttention, we need to call it differently
            pass

        # Manual forward through transformer layers to capture attention
        x = tokens
        for layer in self.transformer.layers:
            # Pre-norm
            x_norm = layer.norm1(x)
            # Self-attention with attention weights
            attn_out, weights = layer.self_attn(
                x_norm, x_norm, x_norm,
                need_weights=True,
                average_attn_weights=True
            )
            x = x + layer.dropout1(attn_out)
            # Feed-forward
            x_norm2 = layer.norm2(x)
            x = x + layer.dropout2(layer.linear2(
                layer.dropout(layer.activation(layer.linear1(x_norm2)))
            ))
            attn_weights.append(weights)

        # Return attention from [CLS] token in last layer
        # Shape: (batch, n_tokens) — how much CLS attends to each feature
        last_attn = attn_weights[-1][:, 0, 1:]  # skip CLS-to-CLS
        return last_attn.detach().cpu().numpy()

# ─── SECTION 5: LOAD DATA ────────────────────────────────────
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
    X_num, X_cat, y = processor.fit_transform(df)

    print(f"  Num feature shape : {X_num.shape}")
    print(f"  Cat feature shape : {X_cat.shape}")
    print(f"  Cat dimensions    : {processor.cat_dims}")
    print(f"  Classes           : {processor.classes_}")

    return X_num, X_cat, y, processor, df

# ─── SECTION 6: TRAINING UTILITIES ──────────────────────────
class TabularDataset(torch.utils.data.Dataset):
    """PyTorch dataset for FT-Transformer (separate num + cat inputs)."""
    def __init__(self, X_num, X_cat, y):
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.y     = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_num[idx], self.X_cat[idx], self.y[idx]

# ─── SECTION 7: TRAIN ────────────────────────────────────────
def train_ft_transformer(X_num, X_cat, y, processor):
    """
    FT-Transformer Training:
    ──────────────────────────────────────────────────────────
    Unlike TabPFN (no training) or AutoGluon (auto-everything),
    FT-Transformer is trained end-to-end with backpropagation.

    Each feature is projected into a token. All tokens go through
    multi-head self-attention. The [CLS] token learns to aggregate
    information from ALL features simultaneously.

    Training uses:
    - AdamW optimizer with weight decay
    - Cosine annealing learning rate schedule
    - Class-weighted cross-entropy for imbalance handling
    - Early stopping on validation accuracy
    ──────────────────────────────────────────────────────────
    """
    print("\n" + "="*60)
    print("  STEP 2: Train FT-Transformer")
    print("="*60)

    # Split data
    indices = np.arange(len(y))
    tr_idx, te_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )

    X_num_train, X_num_test = X_num[tr_idx], X_num[te_idx]
    X_cat_train, X_cat_test = X_cat[tr_idx], X_cat[te_idx]
    y_train, y_test         = y[tr_idx], y[te_idx]

    print(f"  Train : {len(tr_idx)} | Test : {len(te_idx)}")
    print(f"  Device: {DEVICE}")

    # DataLoaders
    train_ds = TabularDataset(X_num_train, X_cat_train, y_train)
    test_ds  = TabularDataset(X_num_test, X_cat_test, y_test)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=128, shuffle=True, drop_last=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=256, shuffle=False
    )

    # Build model
    n_classes = len(processor.classes_)
    model = FTTransformer(
        n_num_features = len(processor.num_cols),   # 6
        cat_dims       = processor.cat_dims,         # [2, 3, 2]
        n_classes      = n_classes,                   # 3
        d_token        = 64,        # token dimension
        n_heads        = 4,         # attention heads
        n_layers       = 3,         # transformer layers
        d_ffn          = 128,       # feed-forward hidden dim
        dropout        = 0.1,
        cat_emb_dim    = 64,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model parameters : {total_params:,}")
    print(f"  Architecture     : {len(processor.num_cols)} num + "
        f"{len(processor.cat_cols)} cat → {n_classes} classes")
    print(f"  Token dim: 64 | Heads: 4 | Layers: 3 | FFN: 128")

    # Class weights for imbalance
    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=200, eta_min=1e-6
    )

    # Training loop with early stopping
    best_val_acc = 0.0
    patience     = 25
    patience_ctr = 0
    best_state   = None

    print(f"\n  Training with early stopping (patience={patience})...\n")

    for epoch in range(1, 201):
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total   = 0

        for x_num_b, x_cat_b, y_b in train_loader:
            x_num_b = x_num_b.to(DEVICE)
            x_cat_b = x_cat_b.to(DEVICE)
            y_b     = y_b.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x_num_b, x_cat_b)
            loss   = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item() * len(y_b)
            train_correct += (logits.argmax(1) == y_b).sum().item()
            train_total   += len(y_b)

        scheduler.step()

        # ── Validate ──
        model.eval()
        val_correct = 0
        val_total   = 0

        with torch.no_grad():
            for x_num_b, x_cat_b, y_b in test_loader:
                x_num_b = x_num_b.to(DEVICE)
                x_cat_b = x_cat_b.to(DEVICE)
                y_b     = y_b.to(DEVICE)

                logits = model(x_num_b, x_cat_b)
                val_correct += (logits.argmax(1) == y_b).sum().item()
                val_total   += len(y_b)

        train_acc = train_correct / train_total
        val_acc   = val_correct / val_total

        if epoch % 10 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch:>3} | "
                f"Loss: {train_loss/train_total:.4f} | "
                f"Train Acc: {train_acc*100:.2f}% | "
                f"Val Acc: {val_acc*100:.2f}% | "
                f"LR: {lr:.6f}")

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_ctr = 0
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\n  Early stopping at epoch {epoch} "
                    f"(best val acc: {best_val_acc*100:.2f}%)")
                break

    # Load best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\n  ✅ FT-Transformer training complete")
    print(f"  Best validation accuracy: {best_val_acc*100:.2f}%")

    return model, X_num_train, X_cat_train, X_num_test, X_cat_test, y_train, y_test

# ─── SECTION 8: EVALUATE ─────────────────────────────────────
def evaluate(model, X_num_test, X_cat_test, y_test, label_classes):
    print("\n" + "="*60)
    print("  STEP 3: Evaluation")
    print("="*60)

    model.eval()
    with torch.no_grad():
        x_num = torch.tensor(X_num_test, dtype=torch.float32).to(DEVICE)
        x_cat = torch.tensor(X_cat_test, dtype=torch.long).to(DEVICE)
        logits = model(x_num, x_cat)
        y_prob = F.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(1).cpu().numpy()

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

# ─── SECTION 9: FEATURE IMPORTANCE ──────────────────────────
def feature_importance(model, processor, X_num_train, X_cat_train, y_train):
    """
    FT-Transformer feature importance via TWO methods:

    Method 1: Attention-based (unique to FT-Transformer)
    - Extract [CLS] token's attention weights from the last layer
    - Shows which feature tokens the classifier token attends to

    Method 2: Permutation importance (for comparison with other models)
    - Shuffle one feature at a time, measure accuracy drop
    """
    print("\n" + "="*60)
    print("  STEP 4: Feature Importance")
    print("="*60)

    feature_names = processor.num_cols + processor.cat_cols

    # ── Method 1: Attention-based importance ──
    print(f"\n  Method 1: Attention-Based (CLS → Feature attention)")
    model.eval()
    with torch.no_grad():
        x_num = torch.tensor(X_num_train[:500], dtype=torch.float32).to(DEVICE)
        x_cat = torch.tensor(X_cat_train[:500], dtype=torch.long).to(DEVICE)
        attn_map = model.get_attention_map(x_num, x_cat)
        # Average across all samples
        avg_attn = attn_map.mean(axis=0)

    attn_pairs = sorted(zip(feature_names, avg_attn), key=lambda x: -x[1])

    print(f"\n  {'Feature':<14} {'Attention':>12}  {'Bar'}")
    print(f"  {'─'*50}")
    for n, s in attn_pairs:
        bar = "█" * max(1, int(s * 100))
        print(f"  {n:<14} {s:>12.4f}  {bar}")

    # ── Method 2: Permutation importance ──
    print(f"\n  Method 2: Permutation Importance (accuracy drop)")
    model.eval()

    with torch.no_grad():
        x_num = torch.tensor(X_num_train, dtype=torch.float32).to(DEVICE)
        x_cat = torch.tensor(X_cat_train, dtype=torch.long).to(DEVICE)
        baseline_pred = model(x_num, x_cat).argmax(1).cpu().numpy()
    baseline_acc = accuracy_score(y_train, baseline_pred)

    importances = []
    for i, fname in enumerate(feature_names):
        if i < len(processor.num_cols):
            # Permute numerical feature
            X_num_perm = X_num_train.copy()
            X_num_perm[:, i] = np.random.permutation(X_num_perm[:, i])
            x_num_p = torch.tensor(X_num_perm, dtype=torch.float32).to(DEVICE)
            x_cat_p = torch.tensor(X_cat_train, dtype=torch.long).to(DEVICE)
        else:
            # Permute categorical feature
            cat_i = i - len(processor.num_cols)
            X_cat_perm = X_cat_train.copy()
            X_cat_perm[:, cat_i] = np.random.permutation(X_cat_perm[:, cat_i])
            x_num_p = torch.tensor(X_num_train, dtype=torch.float32).to(DEVICE)
            x_cat_p = torch.tensor(X_cat_perm, dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            perm_pred = model(x_num_p, x_cat_p).argmax(1).cpu().numpy()
        perm_acc = accuracy_score(y_train, perm_pred)
        importances.append(baseline_acc - perm_acc)

    perm_pairs = sorted(zip(feature_names, importances), key=lambda x: -x[1])

    print(f"\n  {'Feature':<14} {'Importance':>12}  {'Bar'}")
    print(f"  {'─'*50}")
    for n, s in perm_pairs:
        bar = "█" * max(1, int(abs(s) * 300))
        print(f"  {n:<14} {s:>11.4f}  {bar}")

# ─── SECTION 10: CROSS VALIDATION ────────────────────────────
def cross_validate(X_num, X_cat, y, processor):
    print("\n" + "="*60)
    print("  STEP 5: 5-Fold Stratified Cross Validation")
    print("="*60)

    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    for fold, (tr, val) in enumerate(skf.split(X_num, y), 1):
        # Build fold model (smaller for CV speed)
        cv_model = FTTransformer(
            n_num_features = len(processor.num_cols),
            cat_dims       = processor.cat_dims,
            n_classes      = len(processor.classes_),
            d_token        = 48,
            n_heads        = 4,
            n_layers       = 2,
            d_ffn          = 96,
            dropout        = 0.1,
        ).to(DEVICE)

        # Class weights
        class_weights = compute_class_weight(
            class_weight="balanced", classes=np.unique(y[tr]), y=y[tr]
        )
        class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)
        optimizer = torch.optim.AdamW(cv_model.parameters(), lr=1e-3, weight_decay=1e-4)

        train_ds = TabularDataset(X_num[tr], X_cat[tr], y[tr])
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=128, shuffle=True
        )

        # Train for 100 epochs (no early stopping for CV simplicity)
        cv_model.train()
        for epoch in range(100):
            for x_num_b, x_cat_b, y_b in train_loader:
                x_num_b = x_num_b.to(DEVICE)
                x_cat_b = x_cat_b.to(DEVICE)
                y_b     = y_b.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(cv_model(x_num_b, x_cat_b), y_b)
                loss.backward()
                optimizer.step()

        # Evaluate fold
        cv_model.eval()
        with torch.no_grad():
            x_num_v = torch.tensor(X_num[val], dtype=torch.float32).to(DEVICE)
            x_cat_v = torch.tensor(X_cat[val], dtype=torch.long).to(DEVICE)
            preds   = cv_model(x_num_v, x_cat_v).argmax(1).cpu().numpy()

        acc = accuracy_score(y[val], preds)
        scores.append(acc)
        print(f"  Fold {fold}: {acc*100:.2f}%")

    print(f"\n  Mean : {np.mean(scores)*100:.2f}%")
    print(f"  Std  : ±{np.std(scores)*100:.2f}%")

# ─── SECTION 11: UNCERTAINTY ESTIMATION ──────────────────────
def uncertainty_estimation(model, X_num_test, X_cat_test, y_test, label_classes):
    """
    Confidence per prediction using softmax probabilities.
    Flags patients the model is uncertain about.
    These patients need extra medical attention.
    """
    print("\n" + "="*60)
    print("  STEP 6: Uncertainty Estimation")
    print("="*60)

    model.eval()
    with torch.no_grad():
        x_num = torch.tensor(X_num_test, dtype=torch.float32).to(DEVICE)
        x_cat = torch.tensor(X_cat_test, dtype=torch.long).to(DEVICE)
        logits = model(x_num, x_cat)
        y_prob = F.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(1).cpu().numpy()

    confidence  = np.max(y_prob, axis=1)
    uncertainty = 1 - confidence

    pred_labels = label_classes[y_pred]
    true_labels = label_classes[y_test]

    uncertain_idx = np.where(uncertainty > 0.3)[0]

    print(f"\n  Total test patients      : {len(X_num_test)}")
    print(f"  High uncertainty ( >30%) : {len(uncertain_idx)}")
    print(f"\n  Patients needing extra medical review:\n")
    print(f"  {'#':<5} {'True':>8} {'Predicted':>12} "
        f"{'Confidence':>12} {'Uncertainty':>13}")
    print(f"  {'─'*55}")
    for i in uncertain_idx[:10]:
        print(f"  {i:<5} {true_labels[i]:>8} {pred_labels[i]:>12} "
            f"{confidence[i]*100:>11.1f}% {uncertainty[i]*100:>12.1f}%")

# ─── SECTION 12: BATCH PREDICTION ────────────────────────────
def predict_all(model, df, processor):
    print("\n" + "="*60)
    print("  BATCH PREDICTION: All Patients")
    print("="*60)

    X_num_all, X_cat_all, _ = processor.fit_transform(df)

    model.eval()
    with torch.no_grad():
        x_num = torch.tensor(X_num_all, dtype=torch.float32).to(DEVICE)
        x_cat = torch.tensor(X_cat_all, dtype=torch.long).to(DEVICE)
        logits = model(x_num, x_cat)
        y_prob = F.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(1).cpu().numpy()

    classes = processor.classes_

    results = df.copy()
    results["predicted_risk"] = classes[y_pred]
    results["actual_risk"]    = df["risk_level"]
    results["correct"]        = results["predicted_risk"] == results["actual_risk"]
    results["confidence"]     = (np.max(y_prob, axis=1) * 100).round(1)

    for i, cls in enumerate(classes):
        results[f"prob_{cls}"] = (y_prob[:, i] * 100).round(1)

    results["alert"] = results["predicted_risk"].map(ALERT_MESSAGES)

    print(f"\n  Total patients : {len(results)}")
    print(f"  Correct        : {results['correct'].sum()}")
    print(f"  Accuracy       : {results['correct'].mean()*100:.2f}%")
    print(f"\n  Risk Distribution (Predicted):")
    print(results["predicted_risk"].value_counts().to_string())

    display_cols = ["age", "gender", "smoking", "asthma_stage",
                    "FEV1", "PEFR", "PM2_5",
                    "actual_risk", "predicted_risk", "confidence", "correct"]
    print(f"\n  Sample (first 10 rows):")
    print(results[display_cols].head(10).to_string(index=False))

    output_path = "ft_transformer_all_predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\n  ✅ Full results saved to: {output_path}")
    return results

# ─── SECTION 13: LIVE PREDICTION + ALERT ─────────────────────
def predict_and_alert(model, processor, patient: dict, city: str) -> dict:
    print("\n" + "="*60)
    print("  STEP 7: Live Prediction & Alert")
    print("="*60)

    poll = fetch_pollution(city)

    patient_with_poll = {
        **patient,
        "PM2_5": poll["PM2_5"],
        "dust":  poll["dust"]
    }

    x_num, x_cat = processor.transform_single(patient_with_poll)

    model.eval()
    with torch.no_grad():
        x_num_t = torch.tensor(x_num, dtype=torch.float32).to(DEVICE)
        x_cat_t = torch.tensor(x_cat, dtype=torch.long).to(DEVICE)
        logits  = model(x_num_t, x_cat_t)
        proba   = F.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx   = np.argmax(proba)
    confidence = float(np.max(proba)) * 100
    classes    = processor.classes_
    risk       = classes[pred_idx]
    prob_map   = {c: f"{float(p)*100:.1f}%" for c, p in zip(classes, proba)}
    alert      = ALERT_MESSAGES.get(risk, "Unknown")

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

# ─── SECTION 14: SAVE / LOAD ─────────────────────────────────
def save_model(model, path: str):
    torch.save(model.state_dict(), path)
    print(f"\n  ✅ Model saved: {path}")

def load_model(path: str, processor):
    model = FTTransformer(
        n_num_features = len(processor.num_cols),
        cat_dims       = processor.cat_dims,
        n_classes      = len(processor.classes_),
        d_token        = 64,
        n_heads        = 4,
        n_layers       = 3,
        d_ffn          = 128,
        dropout        = 0.1,
    ).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    print(f"  ✅ Model loaded: {path}")
    return model

# ─── SECTION 15: VISUALIZATION ───────────────────────────────
def generate_visualizations(model, X_num_test, X_cat_test, y_test,
                            X_num_train, X_cat_train, y_train,
                            X_num, X_cat, y, processor):
    """Generate 5 matplotlib/seaborn visualization graphs."""
    print("\n" + "=" * 60)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    labels = ["High", "Medium", "Low"]

    model.eval()
    with torch.no_grad():
        x_num_t = torch.tensor(X_num_test, dtype=torch.float32).to(DEVICE)
        x_cat_t = torch.tensor(X_cat_test, dtype=torch.long).to(DEVICE)
        logits_test = model(x_num_t, x_cat_t)
        probs_test = F.softmax(logits_test, dim=1).cpu().numpy()
        preds_test = logits_test.argmax(1).cpu().numpy()

    # ── Graph 1: Confusion Matrix ────────────────────────────
    cm = confusion_matrix(y_test, preds_test)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlBu_r",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("FT-Transformer — Confusion Matrix")
    plt.tight_layout()
    path1 = os.path.join(base_dir, "ft_transformer_confusion_matrix.png")
    fig.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path1}")

    # ── Graph 2: Feature Importance (Permutation) ────────────
    baseline_acc = accuracy_score(y_test, preds_test)
    feature_names = processor.num_cols + processor.cat_cols
    importances = []

    for i, fname in enumerate(feature_names):
        if i < len(processor.num_cols):
            # Numerical feature
            X_num_perm = X_num_test.copy()
            np.random.shuffle(X_num_perm[:, i])
            x_num_p = torch.tensor(X_num_perm, dtype=torch.float32).to(DEVICE)
            x_cat_p = x_cat_t
        else:
            # Categorical feature
            cat_i = i - len(processor.num_cols)
            X_cat_perm = X_cat_test.copy()
            np.random.shuffle(X_cat_perm[:, cat_i])
            x_num_p = x_num_t
            x_cat_p = torch.tensor(X_cat_perm, dtype=torch.long).to(DEVICE)

        with torch.no_grad():
            preds_perm = model(x_num_p, x_cat_p).argmax(1).cpu().numpy()
        perm_acc = accuracy_score(y_test, preds_perm)
        importances.append(baseline_acc - perm_acc)

    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(np.array(feature_names)[sorted_idx],
            np.array(importances)[sorted_idx], color="steelblue")
    ax.set_xlabel("Drop in Accuracy")
    ax.set_title("FT-Transformer — Permutation Feature Importance")
    plt.tight_layout()
    path2 = os.path.join(base_dir, "ft_transformer_feature_importance.png")
    fig.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path2}")

    # ── Graph 3: ROC Curve (One-vs-Rest) ─────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for cls_idx, cls_name in enumerate(labels):
        y_bin = (y_test == cls_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs_test[:, cls_idx])
        roc_auc_val = sk_auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls_name} (AUC = {roc_auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("FT-Transformer — ROC Curve (One-vs-Rest)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path3 = os.path.join(base_dir, "ft_transformer_roc_curve.png")
    fig.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path3}")

    # ── Graph 4: Risk Distribution (Actual vs Predicted) ─────
    with torch.no_grad():
        x_num_all = torch.tensor(X_num, dtype=torch.float32).to(DEVICE)
        x_cat_all = torch.tensor(X_cat, dtype=torch.long).to(DEVICE)
        preds_all = model(x_num_all, x_cat_all).argmax(1).cpu().numpy()

    actual_counts = [np.sum(y == i) for i in range(len(labels))]
    pred_counts = [np.sum(preds_all == i) for i in range(len(labels))]

    x_pos = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x_pos - width / 2, actual_counts, width, label="Actual", color="steelblue")
    ax.bar(x_pos + width / 2, pred_counts, width, label="Predicted", color="coral")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count")
    ax.set_title("FT-Transformer — Risk Distribution (Actual vs Predicted)")
    ax.legend()
    plt.tight_layout()
    path4 = os.path.join(base_dir, "ft_transformer_risk_distribution.png")
    fig.savefig(path4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path4}")

    # ── Graph 5: 5-Fold Cross Validation Accuracy ────────────
    print("\n  Running 5-fold CV for visualization (smaller model, 100 epochs)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    for fold, (tr, val) in enumerate(skf.split(X_num, y), 1):
        cv_model = FTTransformer(
            n_num_features=len(processor.num_cols),
            cat_dims=processor.cat_dims,
            n_classes=len(processor.classes_),
            d_token=48, n_heads=4, n_layers=2, d_ffn=96, dropout=0.1,
        ).to(DEVICE)

        class_weights = compute_class_weight(
            class_weight="balanced", classes=np.unique(y[tr]), y=y[tr]
        )
        class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)
        optimizer = torch.optim.AdamW(cv_model.parameters(), lr=1e-3, weight_decay=1e-4)

        train_ds = TabularDataset(X_num[tr], X_cat[tr], y[tr])
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=128, shuffle=True
        )

        cv_model.train()
        for epoch in range(100):
            for x_num_b, x_cat_b, y_b in train_loader:
                x_num_b = x_num_b.to(DEVICE)
                x_cat_b = x_cat_b.to(DEVICE)
                y_b = y_b.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(cv_model(x_num_b, x_cat_b), y_b)
                loss.backward()
                optimizer.step()

        cv_model.eval()
        with torch.no_grad():
            x_num_v = torch.tensor(X_num[val], dtype=torch.float32).to(DEVICE)
            x_cat_v = torch.tensor(X_cat[val], dtype=torch.long).to(DEVICE)
            preds_v = cv_model(x_num_v, x_cat_v).argmax(1).cpu().numpy()

        acc = accuracy_score(y[val], preds_v)
        cv_scores.append(acc)
        print(f"    Fold {fold}: {acc * 100:.2f}%")

    fig, ax = plt.subplots(figsize=(8, 6))
    folds = np.arange(1, 6)
    ax.bar(folds, cv_scores, color="steelblue", edgecolor="black")
    ax.axhline(y=np.mean(cv_scores), color="red", linestyle="--",
               label=f"Mean = {np.mean(cv_scores) * 100:.2f}%")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_title("FT-Transformer — 5-Fold Cross Validation Accuracy")
    ax.set_ylim(0.9, 1.0)
    ax.set_xticks(folds)
    ax.legend()
    plt.tight_layout()
    path5 = os.path.join(base_dir, "ft_transformer_cv_scores.png")
    fig.savefig(path5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Saved: {path5}")

    print("\n  All 5 visualizations saved successfully.")


# ─── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "█"*60)
    print("   MODEL 7: FT-Transformer — Feature Tokenizer + Transformer")
    print("   Gorishniy et al., NeurIPS 2021 · Full Self-Attention")
    print("   Pollution + Patient Health → Risk Level Alert")
    print("█"*60)

    # 1. Load & prepare data
    X_num, X_cat, y, processor, df = load_data(DATA_PATH)

    # 2. Train FT-Transformer
    (model, X_num_train, X_cat_train,
    X_num_test, X_cat_test, y_train, y_test) = train_ft_transformer(
        X_num, X_cat, y, processor
    )

    # 3. Evaluate on test set
    evaluate(model, X_num_test, X_cat_test, y_test, processor.classes_)

    # 4. Feature importance (attention-based + permutation)
    feature_importance(model, processor, X_num_train, X_cat_train, y_train)

    # 5. Cross validation
    cross_validate(X_num, X_cat, y, processor)

    # 6. Uncertainty estimation
    uncertainty_estimation(model, X_num_test, X_cat_test, y_test, processor.classes_)

    # 7. Save model
    save_model(model, MODEL_SAVE)

    # 8. Batch predict ALL patients → saves ft_transformer_all_predictions.csv
    results = predict_all(model, df, processor)

    # 9. Generate visualizations
    generate_visualizations(model, X_num_test, X_cat_test, y_test,
                            X_num_train, X_cat_train, y_train,
                            X_num, X_cat, y, processor)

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
    print("   FT-Transformer pipeline complete.")
    print("█"*60)