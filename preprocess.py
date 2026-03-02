import pandas as pd
from sklearn.model_selection import train_test_split

# Load raw data
df = pd.read_csv("data/raw.csv")

# Drop unnecessary columns if exist (like id)
if "id" in df.columns:
    df = df.drop(columns=["id"])

# Convert diagnosis column if needed
if df["diagnosis"].dtype == "object":
    df["diagnosis"] = df["diagnosis"].map({"M": 0, "B": 1})

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train = pd.concat([X_train, y_train], axis=1)
test = pd.concat([X_test, y_test], axis=1)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)