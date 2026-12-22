
import joblib
import pandas as pd

# Load trained Linear Regression model
model = joblib.load("models/linear_regression.pkl")

print("STUDENT EXAM SCORE PREDICTION")
print("--------------------------------")

# Get student details
hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous_scores = float(input("Enter previous scores: "))

# Prepare input data
student_data = pd.DataFrame([{
    "Hours_Studied": hours,
    "Attendance": attendance,
    "Previous_Scores": previous_scores
}])

# Predict exam score
prediction = model.predict(student_data)

print("\nPredicted Exam Score:", round(prediction[0], 2))
