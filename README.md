# Heart Disease Prediction

## Project Overview
Heart Disease Prediction is a Machine Learning based web application developed using Python and Flask. The project predicts whether a person may have heart disease based on medical input values.

The system uses a trained machine learning model and displays the prediction result through a simple web interface.

---

# Problem Statement

Heart disease is one of the leading causes of death worldwide. Early prediction can help patients and doctors take preventive measures at the right time.

This project helps in predicting heart disease using patient medical information such as:

- Age
- Blood Pressure
- Cholesterol
- Heart Rate
- Chest Pain Type
- Other medical parameters

---

# Objectives

- Develop a machine learning model for heart disease prediction
- Analyse patient health data
- Predict heart disease risk
- Create a web application using Flask
- Provide fast and simple prediction results

---

# Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- Jupyter Notebook

---

# Project Structure

```text
Heart-disease-prediction/
│
├── app.py
├── heart_disease_data.csv
├── heart_disease_model.pkl
├── save_model.py
├── heart_disease.ipynb
├── heart.ipynb
├── templates/
├── static/
├── README.md
└── .gitignore
# Steps to Run the Project
Step 1: Clone the Repository
git clone https://github.com/irfanazaiba2002-art/Heart-disease-prediction.git
Step 2: Open Project Folder
cd Heart-disease-prediction
Step 3: Create Virtual Environment
python -m venv myenv
Step 4: Activate Virtual Environment
myenv\Scripts\activate
Step 5: Install Required Libraries
pip install flask pandas numpy scikit-learn
Step 6: Run the Application
python app.py
