import pandas as pd
from sklearn.model_selection import train_test_split

# Load raw data
df = pd.read_csv("data/raw.csv")

# Drop unnecessary column if exists
if "target_name" in df.columns:
    df = df.drop(columns=["target_name"])

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

train = pd.concat([X_train, y_train], axis=1)
test = pd.concat([X_test, y_test], axis=1)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)