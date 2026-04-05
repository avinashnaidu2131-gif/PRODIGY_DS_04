# PRODIGY_DS_03 - Task 3
# Decision Tree Classifier (Bank Marketing Dataset)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("bank-full.csv", sep=';')

# Show data
print(df.head())

# ---------------------------
# Data Preprocessing
# ---------------------------

# Convert categorical columns to numbers
le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# ---------------------------
# Split Data
# ---------------------------

X = df.drop('y', axis=1)  # features
y = df['y']               # target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Model Training
# ---------------------------

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# ---------------------------
# Prediction
# ---------------------------

y_pred = model.predict(X_test)

# ---------------------------
# Evaluation
# ---------------------------

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("✅ Task 3 completed successfully!")
# Save predictions
output = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
output.to_csv("predictions.csv", index=False)