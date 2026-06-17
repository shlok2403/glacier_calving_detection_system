import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_PATH  = "glacier_data.csv"
MODEL_PATH = "glacier_model.joblib"
CLASS_NAMES = ["LOW", "MEDIUM", "HIGH"]

FEATURE_COLS = [
    "temperature_c", "humidity_pct", "glacier_thickness_m",
    "ice_velocity_m_day", "snowfall_mm", "rainfall_mm",
    "wind_speed_kmh", "ocean_temp_c", "air_pressure_hpa",
    "days_since_last_event",
]

df = pd.read_csv(DATA_PATH)
X  = df[FEATURE_COLS]
y  = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {acc*100:.2f}%")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

joblib.dump(pipeline, MODEL_PATH)
print("Model saved!")

meta = {
    "feature_cols": FEATURE_COLS,
    "class_names":  CLASS_NAMES,
    "test_accuracy": round(acc, 4),
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Confusion matrix saved!")