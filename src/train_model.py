import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from src.preprocess import preprocess_data

df = pd.read_csv("data/diabetes.csv")
df = preprocess_data(df)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

with open("models/diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved successfully")
