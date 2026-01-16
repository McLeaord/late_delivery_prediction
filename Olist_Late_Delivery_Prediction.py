import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)

# -----------------------------
# Load datasets
# -----------------------------
orders = pd.read_csv(
    "data/olist_orders_dataset.csv",
    parse_dates=[
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]
)

order_items = pd.read_csv("data/olist_order_items_dataset.csv")
customers = pd.read_csv("data/olist_customers_dataset.csv")

# -----------------------------
# Feature engineering
# -----------------------------
# Target: late delivery
orders["is_late"] = (
    orders["order_delivered_customer_date"]
    > orders["order_estimated_delivery_date"]
).astype(int)

# Delivery duration
orders["delivery_days"] = (
    orders["order_delivered_customer_date"]
    - orders["order_purchase_timestamp"]
).dt.days

# Merge order items
items_agg = (
    order_items.groupby("order_id")
    .agg(
        items_count=("order_item_id", "count"),
        avg_freight=("freight_value", "mean"),
        total_price=("price", "sum")
    )
    .reset_index()
)

df = orders.merge(items_agg, on="order_id", how="left")

# Basic cleanup
df = df.dropna(subset=[
    "delivery_days",
    "items_count",
    "avg_freight",
    "total_price"
])

features = [
    "delivery_days",
    "items_count",
    "avg_freight",
    "total_price"
]

X = df[features]
y = df["is_late"]

# -----------------------------
# Train / Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
df["freight_ratio"] = df["avg_freight"] / (df["total_price"] + 1e-6)

features = [
    "delivery_days",
    "items_count",
    "avg_freight",
    "total_price",
    "purchase_hour",
    "purchase_dow",
    "freight_ratio"
]

# -----------------------------
# Model pipeline
# -----------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

pipe.fit(X_train, y_train)

# -----------------------------
# Evaluation
# -----------------------------
pred = pipe.predict(X_test)
proba = pipe.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, proba)

print("ROC-AUC:", round(roc_auc, 4))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))


from sklearn.metrics import f1_score

thresholds = np.arange(0.1, 0.91, 0.05)
best_t, best_f1 = 0.5, -1

for t in thresholds:
    p = (proba >= t).astype(int)
    f1 = f1_score(y_test, p)
    if f1 > best_f1:
        best_f1, best_t = f1, t

pred = (proba >= best_t).astype(int)
print(f"\nBest Threshold: {best_t:.2f} | Best F1: {best_f1:.4f}\n")
print(classification_report(y_test, pred))


# -----------------------------
# Save outputs
# -----------------------------
import os
os.makedirs("outputs", exist_ok=True)

# Confusion Matrix
cm = confusion_matrix(y_test, pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("Late Delivery Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, proba)
plt.title("ROC Curve — Late Delivery Prediction")
plt.tight_layout()
plt.savefig("outputs/roc_curve.png")
plt.close()

# Summary file
with open("outputs/summary.txt", "w") as f:
    f.write(f"ROC-AUC: {roc_auc:.4f}\n\n")
    f.write(classification_report(y_test, pred))

print("Saved outputs/summary.txt, confusion_matrix.png, roc_curve.png")
