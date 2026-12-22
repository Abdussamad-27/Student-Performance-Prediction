# from django.shortcuts import render

# Create your views here.


import os
import joblib
import pandas as pd

from django.conf import settings
from django.shortcuts import render

# Load trained machine learning models
MODEL_DIR = settings.BASE_DIR.parent / "models"

linear_model = joblib.load(MODEL_DIR / "linear_regression.pkl")
tree_model = joblib.load(MODEL_DIR / "decision_tree.pkl")


def home(request):
    result = None
    error = None

    if request.method == "POST":
        try:
            hours = float(request.POST.get("hours"))
            attendance = float(request.POST.get("attendance"))
            previous_scores = float(request.POST.get("previous_scores"))

            if not 0 <= hours <= 168:
                raise ValueError("Study hours must be between 0 and 168.")

            if not 0 <= attendance <= 100:
                raise ValueError("Attendance must be between 0 and 100.")

            if not 0 <= previous_scores <= 100:
                raise ValueError("Previous scores must be between 0 and 100.")

            student_data = pd.DataFrame([{
                "Hours_Studied": hours,
                "Attendance": attendance,
                "Previous_Scores": previous_scores
            }])

            linear_prediction = linear_model.predict(student_data)[0]
            tree_prediction = tree_model.predict(student_data)[0]

            result = {
                "linear": round(linear_prediction, 2),
                "tree": round(tree_prediction, 2),
                "recommended": round(linear_prediction, 2)
            }

        except (ValueError, TypeError) as e:
            error = str(e)

    return render(request, "prediction/home.html", {
        "result": result,
        "error": error
    })
