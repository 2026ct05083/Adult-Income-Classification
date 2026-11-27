import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

os.makedirs("model", exist_ok=True)
os.makedirs("results", exist_ok=True)

seed = 42

dataset = fetch_ucirepo(id=2)

X = dataset.data.features.copy()
y = dataset.data.targets.iloc[:, 0].copy()

X.columns = X.columns.astype(str).str.strip()
X = X.replace(r"^\s*\?\s*$", np.nan, regex=True)

for col in X.select_dtypes(include="object").columns:
    X[col] = X[col].str.strip()

y = y.astype(str).str.strip()
y = y.str.replace(r"\.$", "", regex=True)
y = y.map({"<=50K": 0, ">50K": 1})

if y.isna().any():
    raise ValueError("Unexpected target values found.")

y = y.astype(int)

numeric_cols = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

numeric_cols = [c for c in numeric_cols if c in X.columns]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print("Dataset shape:", X.shape)
print("\nFeatures:", len(X.columns))
print("\nMissing values:\n", X.isnull().sum())
print("\nClass distribution:\n", y.value_counts())

df = X.copy()
df["target"] = y

duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

X = df.drop(columns="target")
y = df["target"].astype(int)

print("\nDuplicates removed:", duplicate_count)
print("Final dataset shape:", X.shape)

y.map({
    0: "Income <=50K",
    1: "Income >50K"
}).value_counts().plot(
    kind="bar",
    color=["steelblue", "orange"],
    figsize=(7, 5)
)

plt.title("Adult Income Class Distribution")
plt.xlabel("Income Class")
plt.ylabel("Number of Instances")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=300)
plt.close()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=seed,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

test_data = X_test.copy()
test_data["target"] = y_test
test_data.to_csv("test_data.csv", index=False)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=seed
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=seed
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=seed,
        n_jobs=-1
    )
}

results = []
matrices = {}

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    scores = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "AUC": roc_auc_score(y_test, probabilities),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "MCC": matthews_corrcoef(y_test, predictions)
    }

    results.append(scores)
    matrices[name] = confusion_matrix(y_test, predictions)

    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(model, "model/" + filename)

    print(pd.Series(scores).to_string())

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

metrics = [
    "Accuracy", "AUC", "Precision",
    "Recall", "F1", "MCC"
]

plot_data = results_df.set_index("Model")[metrics]

plot_data.plot(
    kind="bar",
    figsize=(13, 7),
    ylim=(-0.1, 1.05),
    colormap="viridis"
)

plt.title("Classification Model Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=300)
plt.close()

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()

for i, (name, matrix) in enumerate(matrices.items()):
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[i],
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"]
    )
    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

axes[-1].axis("off")

plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=300)
plt.close()

winner = results_df.loc[
    results_df["F1"].idxmax(), "Model"
]

summary = {
    "Dataset": "UCI Adult Census Income",
    "Original instances": len(dataset.data.features),
    "Duplicates removed": duplicate_count,
    "Final instances": len(X),
    "Features": len(X.columns),
    "Training instances": len(X_train),
    "Testing instances": len(X_test),
    "Random seed": seed,
    "Test size": "20%",
    "Overall winner by F1": winner
}

pd.Series(summary).to_csv("results/experiment_summary.csv")

print("\nBEST MODEL BY METRIC")

for metric in metrics:
    best = results_df.loc[results_df[metric].idxmax()]
    print(best["Model"], metric, round(best[metric], 4))

print("\nOVERALL WINNER:", winner)
print("\nExperiment completed successfully.")
