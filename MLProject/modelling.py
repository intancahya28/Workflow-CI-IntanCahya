# modelling.py untuk MLProject - Wine Quality Classification
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import mlflow
import mlflow.sklearn

# Load Wine Quality preprocessed data
train_data = pd.read_csv("wine_train_preprocessed.csv")
test_data = pd.read_csv("wine_test_preprocessed.csv")

# Wine Quality features (11 features)
feature_columns = [col for col in train_data.columns if col != 'target']

X_train = train_data[feature_columns]
y_train = train_data['target']
X_test = test_data[feature_columns]
y_test = test_data['target']

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Features: {len(feature_columns)}")

# Enable autolog
mlflow.sklearn.autolog()

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Wine Quality Classification Accuracy: {accuracy:.4f}")
    print("Model trained successfully with Wine Quality dataset!")
