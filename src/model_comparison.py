
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load testing data
X_test = pd.read_csv("data/processed/splits/X_test.csv")
y_test = pd.read_csv("data/processed/splits/y_test.csv").squeeze()

# 2. Load trained models
linear_model = joblib.load("models/linear_regression.pkl")
tree_model = joblib.load("models/decision_tree.pkl")

# 3. Generate predictions
linear_pred = linear_model.predict(X_test)
tree_pred = tree_model.predict(X_test)

# 4. Calculate evaluation metrics
def evaluate_model(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    }

# 5. Compare models
results = [
    evaluate_model("Linear Regression", y_test, linear_pred),
    evaluate_model("Decision Tree", y_test, tree_pred)
]

comparison = pd.DataFrame(results)

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison.to_string(index=False))

# 6. Identify best model based on R2 score
best_model = comparison.loc[comparison["R2 Score"].idxmax(), "Model"]

print("\nBest Model based on R2 Score:", best_model)

# 7. Save comparison results
comparison.to_csv("reports/model_comparison.csv", index=False)

print("\nComparison results saved successfully!")
