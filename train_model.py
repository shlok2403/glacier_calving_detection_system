"""Train, benchmark, and persist the Glacier Calving Multi-Model AI Pipeline."""

import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from glacier_features import (
    ALL_FEATURE_COLS,
    BASE_FEATURE_COLS,
    CLASS_NAMES,
    add_engineered_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "glacier_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "glacier_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model_meta.json")
CM_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")
FI_PATH = os.path.join(BASE_DIR, "feature_importance.png")


def build_models():
    rf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=260,
                    max_depth=18,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    hgb = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=45,
        min_samples_leaf=15,
        random_state=42,
    )

    xgb = XGBClassifier(
        n_estimators=280,
        learning_rate=0.06,
        max_depth=5,
        subsample=0.88,
        colsample_bytree=0.88,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("hgb", hgb), ("xgb", xgb)],
        voting="soft",
        weights=[1.0, 1.3, 1.5],
        n_jobs=-1,
    )

    return {
        "Random Forest": rf,
        "HistGradientBoosting": hgb,
        "XGBoost": xgb,
        "Hybrid Ensemble (RF+HGB+XGB)": ensemble,
    }


def save_dark_confusion_matrix(cm: np.ndarray, model_name: str) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.2, 5.0), facecolor="#0b1117")
    ax.set_facecolor("#0b1117")
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar_kws={"shrink": 0.85},
        ax=ax,
    )
    ax.set_xlabel("Predicted Risk Class", color="#cbd5e1", fontsize=10)
    ax.set_ylabel("Actual Risk Class", color="#cbd5e1", fontsize=10)
    ax.set_title(f"Confusion Matrix — {model_name}", color="#f8fafc", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150, facecolor="#0b1117")
    plt.close(fig)


def save_dark_feature_importance(importances: dict) -> None:
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in sorted_items][::-1]
    vals = [v * 100 for _, v in sorted_items][::-1]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.2, 5.0), facecolor="#0b1117")
    ax.set_facecolor("#0b1117")
    colors = ["#22d3ee" if v < 6 else ("#f59e0b" if v < 12 else "#ff4d2e") for v in vals]
    ax.barh(labels, vals, color=colors, edgecolor="none", height=0.65)
    ax.set_xlabel("Relative Importance (%)", color="#cbd5e1", fontsize=10)
    ax.set_title("Global Cryospheric Feature Importance (XGBoost)", color="#f8fafc", fontsize=12, pad=12)
    ax.grid(axis="x", color="#1e293b", linestyle="--", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FI_PATH, dpi=150, facecolor="#0b1117")
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_PATH)
    X_raw = df[BASE_FEATURE_COLS]
    X = add_engineered_features(X_raw)
    y = df["risk_level"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    benchmarks = []
    fitted_models = {}
    best_name = None
    best_acc = -1.0

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr"))
        cv_mean = float(np.mean(cv_scores))

        benchmarks.append(
            {
                "model": name,
                "test_accuracy": round(acc, 4),
                "macro_f1": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "cv_5fold_accuracy": round(cv_mean, 4),
            }
        )
        fitted_models[name] = (model, y_pred, acc)
        print(
            f"[{name}] Acc={acc*100:.2f}% | MacroF1={f1*100:.2f}% | ROC-AUC={roc_auc:.4f} | CV={cv_mean*100:.2f}%"
        )

        if acc > best_acc or (abs(acc - best_acc) < 1e-4 and "Ensemble" in name):
            best_acc = acc
            best_name = name

    best_model, best_pred, _ = fitted_models[best_name]
    print(f"\nSelected Production Model: {best_name} ({best_acc*100:.2f}%)")
    print(classification_report(y_test, best_pred, target_names=CLASS_NAMES))

    joblib.dump(best_model, MODEL_PATH)

    # Extract feature importances from XGBoost component
    xgb_model = fitted_models["XGBoost"][0]
    raw_imp = xgb_model.feature_importances_
    raw_imp = raw_imp / np.sum(raw_imp)
    feature_importances = {
        col: round(float(val), 4) for col, val in zip(ALL_FEATURE_COLS, raw_imp)
    }

    cm = confusion_matrix(y_test, best_pred)
    save_dark_confusion_matrix(cm, best_name)
    save_dark_feature_importance(feature_importances)

    best_bench = next(b for b in benchmarks if b["model"] == best_name)
    meta = {
        "active_model": best_name,
        "base_feature_cols": BASE_FEATURE_COLS,
        "feature_cols": ALL_FEATURE_COLS,
        "class_names": CLASS_NAMES,
        "dataset_samples": int(len(df)),
        "test_accuracy": best_bench["test_accuracy"],
        "macro_f1": best_bench["macro_f1"],
        "roc_auc": best_bench["roc_auc"],
        "cv_5fold_accuracy": best_bench["cv_5fold_accuracy"],
        "benchmarks": benchmarks,
        "confusion_matrix": cm.tolist(),
        "feature_importances": feature_importances,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved model, metadata, confusion matrix, and feature importance charts!")


if __name__ == "__main__":
    main()
