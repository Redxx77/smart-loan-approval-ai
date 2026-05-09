import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -------------------------------
# Load dataset
# -------------------------------

df = pd.read_csv("data/loan_data.csv")

print("Dataset Loaded!")
print(df.head())

# -------------------------------
# Encode categorical columns
# -------------------------------

encoders = {}

categorical_cols = ["employment"]

for col in categorical_cols:
    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    encoders[col] = le

# -------------------------------
# Features + Target
# -------------------------------

X = df.drop("approved", axis=1)

y = df["approved"]

# -------------------------------
# Train/Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------

model = LogisticRegression(max_iter=5000)

model.fit(X_train, y_train)

# -------------------------------
# Evaluate
# -------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# -------------------------------
# Save model + encoders
# -------------------------------

joblib.dump(model, "model/model.pkl")

joblib.dump(encoders, "model/encoders.pkl")

print("✅ Model + Encoders Saved!")