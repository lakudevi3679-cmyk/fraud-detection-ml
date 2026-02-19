import pickle

# Load trained model
with open("fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

print("Enter transaction details:")

amount = float(input("Amount: "))
oldbalance = float(input("Old Balance: "))
newbalance = float(input("New Balance: "))

# Predict fraud
prediction = model.predict([[amount, oldbalance, newbalance]])

if prediction[0] == 1:
    print("Fraudulent Transaction Detected!")
else:
    print("Transaction is Safe.")