import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import classification_report, recall_score, precision_score
from xgboost import XGBClassifier
import numpy as np

# Load dataset
df = pd.read_csv("data/creditcard_preprocessed.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Base model
model = XGBClassifier(
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)

# Hyperparameter grid
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0]
}

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Grid search using recall 
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="recall",
    cv=skf,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

recall = recall_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)

print("Best Parameters:", grid_search.best_params_)
print("Recall:", recall)
print("Precision:", precision)

# Save 
output_path = "reports/tuning_results.txt"
with open(output_path, "w", encoding="utf-8") as f:
    f.write("Best Parameters:\n")
    f.write(str(grid_search.best_params_) + "\n\n")
    f.write(f"Recall: {recall}\n")
    f.write(f"Precision: {precision}\n")

print(f"Saved tuning results to {output_path}")