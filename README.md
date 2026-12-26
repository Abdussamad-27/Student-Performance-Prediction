# 🎓 Student Performance Prediction

A full-stack Machine Learning web application built with **Django** that predicts a student's exam score based on academic habits and prior performance. It compares predictions from both a **Linear Regression** model and a **Decision Tree Regressor** side-by-side through a clean, responsive web interface.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-5.x-092E20?style=flat-square&logo=django&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)

---

## ✨ Key Features

- **Dual-Model Prediction:** Generates exam score predictions using both **Linear Regression** and **Decision Tree** models so users can compare outputs.
- **Simple Input Parameters:**
  - Weekly Study Hours
  - Attendance Percentage
  - Previous Exam Scores
- **Interactive Web UI:** Styled HTML/CSS/JS frontend integrated seamlessly with Django templates for real-time form submission and instant result display.
- **Pre-trained Model Integration:** Loads serialized ML models directly inside the Django view layer for fast inference without retraining on each request.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python, Django |
| **Machine Learning** | scikit-learn (Linear Regression, Decision Tree), Pandas, NumPy |
| **Frontend** | HTML5, CSS3, JavaScript |
| **Version Control** | Git, GitHub |

---

## 🚀 How to Run Locally

1. **Clone the repository**
   ```Bash
   git clone [https://github.com/Abdussamad-27/Student-Performance-Prediction.git](https://github.com/Abdussamad-27/Student-Performance-Prediction.git)
   cd Student-Performance-Prediction

2. Create and activate a virtual environment
  ```Bash
  python -m venv venv
  # On Windows
  venv\Scripts\activate
  # On macOS/Linux
  source venv/bin/activate 

  ```

3. Install dependencies

```Bash
pip install -r requirements.txt
```

4. Apply migrations (if applicable) and start the server

```Bash
python manage.py runserver
```

5.Open in browser

Navigate to http://127.0.0.1:8000/ to test the prediction app.


📸 Screenshots
![App Screenshot](Screenshot%202026-12-26%20150631.png)
![App Screenshot](Screenshot%202026-12-26%20150642.png)

📂 Project Overview

Student-Performance-Prediction/
├── manage.py
├── requirements.txt
├── prediction/          # Django app (views, urls, templates)
├── models/              # Trained Linear Regression & Decision Tree model files
└── static/              # CSS & JavaScript styling

👤 Author
Abdussamad Soudagar

GitHub: @Abdussamad-27

LinkedIn: [Abdussamad Soudagar](https://www.linkedin.com/in/abdussamad-soudagar-4b7588363/)



