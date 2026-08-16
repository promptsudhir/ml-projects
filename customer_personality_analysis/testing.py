import joblib

model = joblib.load("model/model_joblib")

print(type(model))
print(model)

print(model.feature_names_in_)