import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess(df):
    df = df.copy()

    # Convert dates into numeric (ordinal)
    df["order_date"] = pd.to_datetime(df["order_date"], dayfirst=True)
    df["order_ts"] = df["order_date"].astype(int) // 10**9  # unix timestamp

    # Categorical encoding
    categorical_cols = ["category_r", "product_name", "payment_r", "city", "gender"]
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le

    # Select only encoded and numeric columns
    clean_df = df[[
        "order_ts", "price", "quantity", "review_score", "age",
        "category_r_enc", "product_name_enc", "payment_r_enc",
        "city_enc", "gender_enc"
    ]]

    return clean_df, encoders