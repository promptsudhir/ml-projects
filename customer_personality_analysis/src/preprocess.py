import pandas as pd


def preprocess_data():

    # Load data
    data = pd.read_csv(
        "data/marketing_campaign.csv",
        sep="\t"
    )

    # Remove unnecessary columns
    data = data.drop(
        columns=["ID", "Year_Birth"]
    )

    # Convert customer date
    data["Dt_Customer"] = pd.to_datetime(
        data["Dt_Customer"],
        dayfirst=True
    )

    # Extract useful date features
    data["Customer_Year"] = (
        data["Dt_Customer"].dt.year
    )

    data["Customer_Month"] = (
        data["Dt_Customer"].dt.month
    )

    # Remove original date column
    data = data.drop(
        columns=["Dt_Customer"]
    )

    # Separate features and target
    X = data.drop(
        columns=["Response"]
    )

    y = data["Response"]

    return X, y 