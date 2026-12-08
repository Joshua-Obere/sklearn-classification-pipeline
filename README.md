# End-to-End Predictive Modeling & Classification Pipeline (Scikit-Learn)

A reproducible, leak-free machine learning classification pipeline built with Python and Scikit-Learn. Designed to simulate production tabular workflows—handling mixed numerical and categorical data, missing-value imputation, dimensionality reduction, hyperparameter tuning, and holdout evaluation.

## Key Features
* **Leak-Free Preprocessing (`ColumnTransformer` & `Pipeline`):** Performs median imputation and standard scaling on numerical features alongside mode imputation and one-hot encoding on categorical features strictly inside cross-validation folds.
* **Dimensionality Reduction (`PCA` & `LDA`):** Compresses high-dimensional feature spaces using Principal Component Analysis while retaining >90% of total variance, alongside Linear Discriminant Analysis for supervised class separation.
* **Model Benchmarking & Hyperparameter Tuning:** Evaluates **Logistic Regression**, **Support Vector Classifier (SVC)**, and **Random Forest** using Stratified 5-Fold Cross-Validation (`GridSearchCV`) optimizing for ROC-AUC.
* **Comprehensive Evaluation:** Validates holdout generalization using ROC-AUC scores, confusion matrices, and precision/recall/F1 classification reports.

## Project Structure
```text
sklearn-classification-pipeline/
├── classification_pipeline.py   # End-to-end preprocessing, dimensionality reduction, tuning & evaluation
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignored virtual environment & IDE artifacts
└── README.md                    # Project documentation