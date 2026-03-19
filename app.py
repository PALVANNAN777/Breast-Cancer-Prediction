from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("breast_cancer_knn_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Collect inputs IN THE SAME ORDER AS TRAINING
    features = [
        float(request.form["concave_points_worst"]),
        float(request.form["perimeter_worst"]),
        float(request.form["concave_points_mean"]),
        float(request.form["radius_worst"]),
        float(request.form["perimeter_mean"]),
    ]

    # Feature names MUST match training
    columns = [
        "concave points_worst",
        "perimeter_worst",
        "concave points_mean",
        "radius_worst",
        "perimeter_mean",
    ]

    # Convert to DataFrame (fixes scaler warning)
    features_df = pd.DataFrame([features], columns=columns)

    # Scale and predict
    features_scaled = scaler.transform(features_df)
    prediction = model.predict(features_scaled)[0]

    # CORRECT LABEL MAPPING
    # 0 → Benign, 1 → Malignant
    if prediction == 1:
        result = "Malignant (Cancerous)"
    else:
        result = "Benign (Non-Cancerous)"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)



