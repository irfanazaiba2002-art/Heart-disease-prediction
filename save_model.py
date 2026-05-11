import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 🔄 Load the dataset
heart_data = pd.read_csv('heart_disease_data.csv')

# 🧪 Split into features and target
X = heart_data.drop(columns='target', axis=1)
Y = heart_data['target']

# 📊 Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# 🧠 Train the model (Random Forest)
model = RandomForestClassifier()
model.fit(X_train, Y_train)

# ✅ Evaluate the model
train_acc = accuracy_score(Y_train, model.predict(X_train))
test_acc = accuracy_score(Y_test, model.predict(X_test))
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

# 💾 Save the model
pickle.dump(model, open('heart_disease_model.pkl', 'wb'))
print("✅ Model saved as 'heart_disease_model.pkl'")
