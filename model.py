# ================================
# IN6227 Data Mining 
# Name: ff
# IN6227-2023-Assignment-1
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from tqdm import tqdm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay
)
from xgboost import XGBClassifier

# --- Step 1: Load dataset ---
url_train = "./Census_Income_Data_Set/adult.data"
url_test = "./Census_Income_Data_Set/adult.test"

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

train = pd.read_csv(url_train, names=columns, na_values=" ?", skipinitialspace=True)
test = pd.read_csv(url_test, names=columns, skiprows=1, na_values=" ?", skipinitialspace=True)

data = pd.concat([train, test], ignore_index=True)
print(" Dataset loaded successfully")
print("Shape:", data.shape)

# --- Step 2: Clean and preprocess ---
print("\n Cleaning missing values...")
data.dropna(inplace=True)
print("Shape after cleaning:", data.shape)

# Binary encode income
data["income"] = data["income"].apply(lambda x: 1 if ">50K" in x else 0)

# One-hot encode categorical features
data = pd.get_dummies(data, drop_first=True)

# Split features and target
X = data.drop("income", axis=1)
y = data["income"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)
print(" Data preprocessing complete!")

# --- Step 3: Logistic Regression (CPU) ---
print("\nTraining Logistic Regression with progress bar...")
param_grid_lr = {"C": [0.1, 1.0, 10.0], "solver": ["lbfgs"]}
lr = LogisticRegression(max_iter=1000)

for _ in tqdm(range(1), desc="LogReg Training Progress"):
    grid_lr = GridSearchCV(lr, param_grid_lr, cv=3, scoring="f1", n_jobs=-1)
    start_time = time.time()
    grid_lr.fit(X_train, y_train)
    lr_best = grid_lr.best_estimator_
    lr_time = time.time() - start_time

print(f"Best Logistic Regression Params: {grid_lr.best_params_}")
y_pred_lr = lr_best.predict(X_test)

# --- Step 4: XGBoost (GPU) ---
print("\n Training XGBoost (CUDA GPU)...")
xgb_params = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "gpu_hist",  
    "predictor": "gpu_predictor",
    "random_state": 42,
    "verbosity": 1
}

xgb = XGBClassifier(**xgb_params)
for _ in tqdm(range(1), desc="XGBoost Training Progress"):
    start_time = time.time()
    xgb.fit(X_train, y_train)
    xgb_time = time.time() - start_time

y_pred_xgb = xgb.predict(X_test)

# --- Step 5: Evaluation ---
def evaluate_model(y_true, y_pred, model_name, train_time):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    print(f"\n=== {model_name} ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"Training Time: {train_time:.2f} sec")
    return [acc, prec, rec, f1, auc, train_time]

results = pd.DataFrame(columns=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Train Time"],
                       index=["Logistic Regression", "XGBoost (GPU)"])

results.loc["Logistic Regression"] = evaluate_model(y_test, y_pred_lr, "Logistic Regression", lr_time)
results.loc["XGBoost (GPU)"] = evaluate_model(y_test, y_pred_xgb, "XGBoost (GPU)", xgb_time)

print("\n=== Model Comparison Summary ===")
print(results)

# --- Step 6: Visualization ---
plt.figure(figsize=(6,4))
sns.barplot(x=results.index, y=results["F1"])
plt.title("Model F1-score Comparison")
plt.ylabel("F1-score")
plt.show()

plt.figure(figsize=(6,5))
RocCurveDisplay.from_estimator(lr_best, X_test, y_test, name="Logistic Regression")
RocCurveDisplay.from_estimator(xgb, X_test, y_test, name="XGBoost (GPU)")
plt.title("ROC Curve Comparison")
plt.show()

# --- Step 7: Conclusion ---
best_model = results["F1"].astype(float).idxmax()
print(f"\n Best Model Based on F1-score: {best_model}")
