from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import pandas as pd

app = FastAPI()

model = joblib.load("model/model_pipeline.joblib")

@app.get("/")
def home():
    return{
        'message' : 'cutomer personality analysis api running succesfully'
    }

class Customer(BaseModel):
    Education: str
    Marital_Status: str
    Income: float
    Kidhome: int
    Teenhome: int
    Recency: int
    MntWines: int
    MntFruits: int
    MntMeatProducts: int
    MntFishProducts: int
    MntSweetProducts: int
    MntGoldProds: int
    NumDealsPurchases: int
    NumWebPurchases: int
    NumCatalogPurchases: int
    NumStorePurchases: int
    NumWebVisitsMonth: int
    AcceptedCmp3: int
    AcceptedCmp4: int
    AcceptedCmp5: int
    AcceptedCmp1: int
    AcceptedCmp2: int
    Complain: int
    Z_CostContact: float
    Z_Revenue: float
    Customer_Year: int
    Customer_Month: int

@app.post("/predict")
def predict(customer : Customer):
    
    # convert the pydantic object to dictionary
    customer_data = customer.model_dump()

    # now the dictionary to dataframe 
    customer_df = pd.DataFrame([customer_data])

    prediction = model.predict(customer_df)[0]
    probability = model.predict_proba(customer_df)[0]

    return {
        "prediction": int(prediction),
        "probability": float(probability[1])
    }