from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier

import joblib

from src.preprocess import preprocess_data


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

X, y = preprocess_data()

print("X:", type(X), X.shape)
print("y:", type(y), y.shape)


# --------------------------------------------------
# 2. Train / Test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 3. Identify columns
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns


# --------------------------------------------------
# 4. Numerical pipeline
# --------------------------------------------------

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="mean")
    )
])


# --------------------------------------------------
# 5. Categorical pipeline
# --------------------------------------------------

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])


# --------------------------------------------------
# 6. ColumnTransformer
# --------------------------------------------------

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])


# --------------------------------------------------
# 7. XGBoost
# --------------------------------------------------

model = XGBClassifier(
    random_state=42
)


# --------------------------------------------------
# 8. Main Pipeline
# --------------------------------------------------

pipeline = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "model",
        model
    )
])


# --------------------------------------------------
# 9. Hyperparameters
# --------------------------------------------------

params = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [3, 5],
    "model__learning_rate": [0.1, 0.05],
    "model__subsample": [0.8],
    "model__colsample_bytree": [0.8]
}


# --------------------------------------------------
# 10. Cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 11. GridSearchCV
# --------------------------------------------------

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=params,
    cv=cv,
    n_jobs=-1,
    scoring="f1",
    verbose=1
)


# --------------------------------------------------
# 12. Train
# --------------------------------------------------

grid.fit(X_train, y_train)


# --------------------------------------------------
# 13. Best pipeline
# --------------------------------------------------

best_pipeline = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest CV Score:")
print(grid.best_score_)


# --------------------------------------------------
# 14. Test prediction
# --------------------------------------------------

predictions = best_pipeline.predict(X_test)


# --------------------------------------------------
# 15. Evaluation
# --------------------------------------------------

print("\nTest Results:")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

print(
    "Precision:",
    precision_score(y_test, predictions)
)

print(
    "Recall:",
    recall_score(y_test, predictions)
)

print(
    "F1:",
    f1_score(y_test, predictions)
)


# --------------------------------------------------
# 16. Save complete pipeline
# --------------------------------------------------

joblib.dump(
    best_pipeline,
    "model/model_pipeline.joblib"
)

print("\nPipeline saved successfully.")