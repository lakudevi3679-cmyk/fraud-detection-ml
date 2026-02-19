import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("transactions.csv")

# Split features and target
X = data.drop("isFraud", axis=1)
y = data["isFraud"]

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save trained model
with open("fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully!")