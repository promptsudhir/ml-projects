from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from src.preprocess import preprocess_data


X, y = preprocess_data()
print("X:", type(X), X.shape)
print("y:", type(y), y.shape)

# split the data into train and test 

X_train , X_test , y_train, y_test  = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y

)

# identify the numerical and categorical features

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns

# build the numeric and categorical pipelines

numeric_pipeline = Pipeline([
   ( 
       'imputer',
      SimpleImputer(strategy = "mean")
   )
])

categorical_pipeline = Pipeline([
    (
        'imputer',
        SimpleImputer(strategy = 'most_frequent')

    ), 
    (
        'encoder',
        OneHotEncoder(handle_unknown = 'ignore')
    )
])

# now we combine the numerical and categorical pipeline together using ColumnTransformer


preprocessor = ColumnTransformer([

    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        'categorical',
        categorical_pipeline,
        categorical_features

    )
])

# now we use this preprocessor pipeline on the training data

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)



# to check 


print("\nOriginal training shape:")
print(X_train.shape)

print("\nProcessed training shape:")
print(X_train_processed.shape)

print("\nProcessed testing shape:")
print(X_test_processed.shape)