import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset

df = pd.read_csv("data/student_data.csv")

# Feature 

x = df[
    [
        "study_hours",
        "attendance",
        "previous_score"
    ]
]

# Target

y = df["result"]

# Split Data

x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42
)

# Create model

model = LogisticRegression()

# Train model

model.fit(x_train, y_train)


# Test model

y_pred = model.predict(x_test)

# Accuracy

accuracy = accuracy_score(
    y_test,
    y_pred
)
print("Model Accuracy: ",accuracy)
os.makedirs("model", exist_ok=True)
# Save the model
joblib.dump(
    model,
    "model/model.pkl"
)

print("Model saved successfully!")