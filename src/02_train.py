import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load preprocessed dataset
df = pd.read_csv("data/creditcard_preprocessed.csv")

# Features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train/test split (stratify preserves fraud ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Baseline model: Logistic Regression
baseline_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])
baseline_model.fit(X_train, y_train)
baseline_pred = baseline_model.predict(X_test)

# Main model: Gradient Boosting 
xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

def metrics_block(name, y_true, y_pred):
    block = []
    block.append(f"=== {name} Metrics ===")
    block.append(f"Accuracy : {accuracy_score(y_true, y_pred)}")
    block.append(f"Precision: {precision_score(y_true, y_pred, zero_division=0)}")
    block.append(f"Recall   : {recall_score(y_true, y_pred, zero_division=0)}")
    block.append(f"F1 Score : {f1_score(y_true, y_pred, zero_division=0)}")
    block.append("\nClassification Report:\n" + classification_report(y_true, y_pred, zero_division=0))
    return "\n".join(block)

baseline_text = metrics_block("Logistic Regression (Baseline)", y_test, baseline_pred)
xgb_text = metrics_block("XGBoost (Gradient Boosting)", y_test, xgb_pred)

# Print to terminal
print(baseline_text)
print(xgb_text)

# Save to file for submission evidence
output_path = "reports/metrics.txt"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(baseline_text + "\n\n" + xgb_text)

print(f"\nSaved evaluation metrics to: {output_path}")