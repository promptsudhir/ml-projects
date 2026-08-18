from src.preprocess import preprocess_data 

X, y = preprocess_data()

print(
    X.select_dtypes(include="object").columns
)
print(
    X.isnull().sum()
)