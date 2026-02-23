import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

######################
## Business assumptions
######################
call_cost = 5
profit_per_success = 300

############
## Load Data
############
df = pd.read_csv("bank-additional-full.csv", sep=";")

if "duration" in df.columns:
    df = df.drop("duration", axis=1)

df["y"] = df["y"].map({"yes": 1, "no": 0})

X = df.drop("y", axis=1)
y = df["y"]

###################
## Train/Test Split
###################
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

################
## Preprocessing
################
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

####################
## Metrics Functions
####################

def calculate_lift(y_true, y_prob, top_percent=0.2):
    df_temp = pd.DataFrame({"prob": y_prob, "actual": y_true})
    df_temp = df_temp.sort_values("prob", ascending=False)

    cutoff = int(len(df_temp) * top_percent)
    top_group = df_temp.iloc[:cutoff]

    return top_group["actual"].mean() / df_temp["actual"].mean()


def calculate_ks(y_true, y_prob):
    df_temp = pd.DataFrame({"prob": y_prob, "actual": y_true})
    df_temp = df_temp.sort_values("prob", ascending=False)

    df_temp["cum_pos"] = df_temp["actual"].cumsum() / df_temp["actual"].sum()
    df_temp["cum_neg"] = ((1 - df_temp["actual"]).cumsum()) / (1 - df_temp["actual"]).sum()

    return np.max(np.abs(df_temp["cum_pos"] - df_temp["cum_neg"]))


def find_best_profit(y_true, y_prob):
    thresholds = np.linspace(0.01, 0.99, 100)
    best_profit = -np.inf
    best_threshold = 0.5

    for t in thresholds:
        predicted_positive = y_prob >= t
        tp = np.sum((predicted_positive == 1) & (y_true == 1))
        fp = np.sum((predicted_positive == 1) & (y_true == 0))
        profit = tp * profit_per_success - (tp + fp) * call_cost

        if profit > best_profit:
            best_profit = profit
            best_threshold = t

    return best_profit, best_threshold


################ 
## Define Models
################
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced"),
    "SVM": SVC(probability=True, class_weight="balanced"),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(64,32),
                                          max_iter=500,
                                          random_state=42)
}

results = {}

##################################
## Train & Evaluate sklearn models
##################################
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    ks = calculate_ks(y_test.values, probs)
    lift = calculate_lift(y_test.values, probs)
    best_profit, best_threshold = find_best_profit(y_test.values, probs)

    results[name] = {
        "AUC": round(auc,4),
        "PR-AUC": round(pr_auc,4),
        "KS": round(ks,4),
        "Precision": round(precision,4),
        "Recall": round(recall,4),
        "F1": round(f1,4),
        "Lift@20%": round(lift,2),
        "Best Profit (€)": round(best_profit,2),
        "Best Threshold": round(best_threshold,2)
    }

###########
## LightGBM
###########
X_encoded = pd.get_dummies(X, drop_first=True)

X_train_lgb, X_test_lgb, y_train_lgb, y_test_lgb = train_test_split(
    X_encoded, y, test_size=0.3, stratify=y, random_state=42
)

lgb_model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.01,
    num_leaves=65,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    class_weight="balanced",
    random_state=42
)

lgb_model.fit(X_train_lgb, y_train_lgb)
probs = lgb_model.predict_proba(X_test_lgb)[:, 1]
preds = (probs >= 0.5).astype(int)

auc = roc_auc_score(y_test_lgb, probs)
pr_auc = average_precision_score(y_test_lgb, probs)
precision = precision_score(y_test_lgb, preds)
recall = recall_score(y_test_lgb, preds)
f1 = f1_score(y_test_lgb, preds)
ks = calculate_ks(y_test_lgb.values, probs)
lift = calculate_lift(y_test_lgb.values, probs)
best_profit, best_threshold = find_best_profit(y_test_lgb.values, probs)

results["LightGBM"] = {
    "AUC": round(auc,4),
    "PR-AUC": round(pr_auc,4),
    "KS": round(ks,4),
    "Precision": round(precision,4),
    "Recall": round(recall,4),
    "F1": round(f1,4),
    "Lift@20%": round(lift,2),
    "Best Profit (€)": round(best_profit,2),
    "Best Threshold": round(best_threshold,2)
}

###################
## Model Comparison
###################
comparison_df = pd.DataFrame(results).T
print("\n===== Model Comparison =====")
print(comparison_df.sort_values("AUC", ascending=False))

#################
## SHAP(LightGBM)
#################
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer.shap_values(X_test_lgb)

plt.figure()
shap.summary_plot(shap_values, X_test_lgb, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png")
print("SHAP summary plot saved.")



