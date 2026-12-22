
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load training and testing data
X_train = pd.read_csv("data/processed/splits/X_train.csv")
X_test = pd.read_csv("data/processed/splits/X_test.csv")

y_train = pd.read_csv("data/processed/splits/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/splits/y_test.csv").squeeze()

# 2. Create Decision Tree model
model = DecisionTreeRegressor(random_state=42)

# 3. Train the model
model.fit(X_train, y_train)

print("Decision Tree Model trained successfully!")

# 4. Make predictions
y_pred = model.predict(X_test)

# 5. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 6. Display actual and predicted marks
results = pd.DataFrame({
    "Actual Marks": y_test.values,
    "Predicted Marks": y_pred.round(2)
})

print("\nActual vs Predicted Marks:")
print(results.head(10))

# 7. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/decision_tree.pkl")

print("\nDecision Tree model saved successfully!")
