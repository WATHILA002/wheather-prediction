from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("weather_model_pkl")

@app.route('/')
def home():
    return "Weather AI API Running"

@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()

    temperature = float(data['temperature'])
    humidity = float(data['humidity'])
    wind_speed = float(data['wind_speed'])
    pressure = float(data['pressure'])

    features = np.array([[temperature,
                          humidity,
                          wind_speed,
                          pressure]])

    prediction = model.predict(features)[0]

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features)[0][1])
    else:
        probability = 0.0

    return jsonify({
        "prediction": int(prediction),
        "probability": probability,
        "result": "Rain" if prediction == 1 else "No Rain"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)