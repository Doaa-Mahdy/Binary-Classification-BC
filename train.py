import pandas as pd
import yaml
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Load params
params = yaml.safe_load(open("params.yaml"))
model_type = params["model"]

# Load train data
df = pd.read_csv("data/train.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

if model_type == "logistic":
    model = LogisticRegression(max_iter=500)
elif model_type == "rf":
    model = RandomForestClassifier(n_estimators=100, random_state=42)
else:
    raise ValueError("Unsupported model")

model.fit(X, y)

joblib.dump(model, "models/model.pkl")