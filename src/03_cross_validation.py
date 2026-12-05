import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, recall_score, precision_score
from xgboost import XGBClassifier
import numpy as np

# Load preprocessed dataset
df = pd.read_csv("data/creditcard_preprocessed.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Define model
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Stratified K-Fold cross-validation 
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Define scoring metrics
recall_scorer = make_scorer(recall_score)
precision_scorer = make_scorer(precision_score)

recall_scores = cross_val_score(model, X, y, cv=skf, scoring=recall_scorer)
precision_scores = cross_val_score(model, X, y, cv=skf, scoring=precision_scorer)

print("Cross-Validation Results (5-Fold):")
print("Recall Scores:", recall_scores)
print("Average Recall:", np.mean(recall_scores))
print("Precision Scores:", precision_scores)
print("Average Precision:", np.mean(precision_scores))

# results 
output_path = "reports/cross_validation_results.txt"
with open(output_path, "w", encoding="utf-8") as f:
    f.write("Cross-Validation Results (5-Fold)\n")
    f.write(f"Recall Scores: {recall_scores}\n")
    f.write(f"Average Recall: {np.mean(recall_scores)}\n")
    f.write(f"Precision Scores: {precision_scores}\n")
    f.write(f"Average Precision: {np.mean(precision_scores)}\n")

print(f"Saved cross-validation results to {output_path}")