from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('heart_disease_model.pkl', 'rb'))

# Home route shows the welcome/homepage
@app.route('/')
def home():
    return render_template('homepage.html')  # homepage.html is in the templates folder

# Route for the form page
@app.route('/index')
def form():
    return render_template('index.html')  # index.html contains the form

# Handle the form submission
@app.route('/predict', methods=['POST'])
def predict():
    input_data = [float(x) for x in request.form.values()]
    input_np = np.asarray(input_data).reshape(1, -1)
    prediction = model.predict(input_np)
    result = 'The Person has Heart Disease' if prediction[0] == 1 else 'The Person does NOT have Heart Disease'
    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True)
