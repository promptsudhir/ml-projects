import joblib
import pandas as pd


# Load trained pipeline
model = joblib.load("model/model_pipeline.joblib")

print("Model:", type(model))


# New customer
customer = {
    "Education": "Graduation",
    "Marital_Status": "Married",
    "Income": 50000,
    "Kidhome": 1,
    "Teenhome": 1,
    "Recency": 30,
    "MntWines": 300,
    "MntFruits": 50,
    "MntMeatProducts": 200,
    "MntFishProducts": 50,
    "MntSweetProducts": 40,
    "MntGoldProds": 60,
    "NumDealsPurchases": 3,
    "NumWebPurchases": 5,
    "NumCatalogPurchases": 3,
    "NumStorePurchases": 6,
    "NumWebVisitsMonth": 5,
    "AcceptedCmp3": 0,
    "AcceptedCmp4": 0,
    "AcceptedCmp5": 0,
    "AcceptedCmp1": 0,
    "AcceptedCmp2": 0,
    "Complain": 0,
    "Z_CostContact": 3,
    "Z_Revenue": 11,
    "Customer_Year": 2013,
    "Customer_Month": 6
}


# Convert to DataFrame
customer_df = pd.DataFrame([customer])


# Prediction
prediction = model.predict(customer_df)

print("Prediction:", prediction[0])


# Probability
probability = model.predict_proba(customer_df)

print("Probability:", probability[0])