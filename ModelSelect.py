import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    with open("30-diamond_model_complete.pkl", "rb") as f:
        saved_data = pickle.load(f)


    model = saved_data["model"]
    X_test_scaled=pd.read_csv("30_testdatascaled.csv")
    print(model.predict(X_test_scaled) )
if __name__ == "__main__":
    main()

