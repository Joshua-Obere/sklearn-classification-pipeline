import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report


def create_synthetic_tabular_data(n_samples=1500, random_state=42):
    """Creates a realistic tabular dataset with numeric features, categorical features,
    and injected missing values to demonstrate end-to-end preprocessing."""
    X_num, y = make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        weights=[0.7, 0.3],  # Imbalanced binary classes
        random_state=random_state,
    )

    num_cols = [f"num_feat_{i}" for i in range(12)]
    df = pd.DataFrame(X_num, columns=num_cols)

    # Add realistic categorical features
    rng = np.random.default_rng(random_state)
    df["region"] = rng.choice(["North", "South", "East", "West"], size=n_samples)
    df["account_tier"] = rng.choice(["Basic", "Pro", "Enterprise"], size=n_samples)

    # Inject ~8% missing values across numeric and categorical columns
    for col in ["num_feat_0", "num_feat_3", "num_feat_7"]:
        mask = rng.random(n_samples) < 0.08
        df.loc[mask, col] = np.nan

    cat_mask = rng.random(n_samples) < 0.08
    df.loc[cat_mask, "region"] = np.nan

    return df, y


def build_and_evaluate_pipeline():
    # 1. Load data & split BEFORE any preprocessing to prevent data leakage
    X, y = create_synthetic_tabular_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_features = [col for col in X.columns if col.startswith("num_feat_")]
    categorical_features = ["region", "account_tier"]

    # 2. Build preprocessing sub-pipelines (Imputation + Scaling / Encoding)
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # 3. Master Pipeline: Preprocessing -> Dimensionality Reduction -> Classifier
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("dim_reduction", PCA(n_components=0.90, random_state=42)),  # Retains >=90% variance
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    # 4. Define Hyperparameter Search Space across PCA/LDA & 3 Classifiers
    # Note: For binary classification, LDA can extract at most (n_classes - 1) = 1 component
    param_grid = [
        {
            "dim_reduction": [PCA(n_components=0.90, random_state=42), LDA(n_components=1)],
            "classifier": [LogisticRegression(max_iter=1000, random_state=42)],
            "classifier__C": [0.1, 1.0, 10.0],
        },
        {
            "dim_reduction": [PCA(n_components=0.90, random_state=42), LDA(n_components=1)],
            "classifier": [SVC(probability=True, random_state=42)],
            "classifier__C": [0.5, 1.0, 5.0],
            "classifier__kernel": ["rbf", "linear"],
        },
        {
            "dim_reduction": [PCA(n_components=0.90, random_state=42), "passthrough"],
            "classifier": [RandomForestClassifier(random_state=42)],
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [6, 12, None],
        },
    ]

    # 5. Stratified K-Fold Cross-Validation + GridSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )

    print("Running Stratified 5-Fold GridSearchCV...")
    grid_search.fit(X_train, y_train)

    # 6. Inspect Best Configuration & Variance Retained
    best_model = grid_search.best_estimator_
    print("\n--- Best Model Configuration ---")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    print(f"Best Params: {grid_search.best_params_}")

    dim_step = best_model.named_steps["dim_reduction"]
    if isinstance(dim_step, PCA):
        total_var = np.sum(dim_step.explained_variance_ratio_) * 100
        print(f"PCA Components Kept: {dim_step.n_components_} ({total_var:.2f}% variance retained)")

    # 7. Final Evaluation on Unseen Holdout Test Set
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    test_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Holdout Test Set Evaluation ---")
    print(f"Test ROC-AUC: {test_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    build_and_evaluate_pipeline()