import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np
import os
os.makedirs("reports", exist_ok=True)

# Load
model = joblib.load("models/model.pkl")
df = pd.read_csv("data/test.csv")

X = df.drop(columns=["target"])
y = df["target"]

y_pred = model.predict(X)

# Metrics
metrics = {
    "accuracy": accuracy_score(y, y_pred),
    "f1_score": f1_score(y, y_pred)
}

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Confusion matrix
cm = confusion_matrix(y, y_pred)
pd.DataFrame(cm).to_csv("reports/confusion_matrix.csv", index=False)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.savefig("reports/confusion_matrix.png")