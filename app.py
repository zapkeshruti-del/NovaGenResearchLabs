
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
saved_data = joblib.load("health_model.pkl")

model = saved_data["model"]
scaler = saved_data["scaler"]
features = saved_data["features"]


@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health-form")
def health_form():
    return render_template("health_form.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get input values
        input_data = {}

        for feature in features:
            input_data[feature] = float(request.form[feature])

        # Convert input into DataFrame
        input_df = pd.DataFrame([input_data], columns=features)

        # Apply scaling
        scaled_data = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_data)[0]

        return render_template(
            "result.html",
            prediction=int(prediction)
        )

    except (ValueError, KeyError) as error:
        return f"Invalid input: {error}", 400


if __name__ == "__main__":
    app.run(debug=True)
