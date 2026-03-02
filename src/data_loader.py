import pandas as pd

def load_data(path="data/retail.csv"):
    df = pd.read_csv(path)
    return df