from flask import Flask, render_template, request
import joblib
import numpy as np

# Create Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load("admission_model.pkl")


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get values from form
        gre = float(request.form["gre"])
        toefl = float(request.form["toefl"])
        university_rating = float(
            request.form["university_rating"]
        )
        sop = float(request.form["sop"])
        lor = float(request.form["lor"])
        cgpa = float(request.form["cgpa"])
        research = float(request.form["research"])

        # Backend validation
        if not (260 <= gre <= 340):
            return render_template(
                "index.html",
                prediction_text="GRE score must be between 260 and 340"
            )

        if not (0 <= toefl <= 120):
            return render_template(
                "index.html",
                prediction_text="TOEFL score must be between 0 and 120"
            )

        if not (1 <= university_rating <= 5):
            return render_template(
                "index.html",
                prediction_text="University Rating must be between 1 and 5"
            )

        if not (1 <= sop <= 5):
            return render_template(
                "index.html",
                prediction_text="SOP must be between 1 and 5"
            )

        if not (1 <= lor <= 5):
            return render_template(
                "index.html",
                prediction_text="LOR must be between 1 and 5"
            )

        if not (0 <= cgpa <= 10):
            return render_template(
                "index.html",
                prediction_text="CGPA must be between 0 and 10"
            )

        if research not in [0, 1]:
            return render_template(
                "index.html",
                prediction_text="Research must be 0 or 1"
            )

        # Convert into array
        features = np.array([[
            gre,
            toefl,
            university_rating,
            sop,
            lor,
            cgpa,
            research
        ]])

        # Prediction
        prediction = model.predict(features)

        result = round(prediction[0]*100, 2)

        return render_template(
            "index.html",
            prediction_text=f"Chance of Admit: {result}"
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


# Run app
if __name__ == "__main__":
    app.run(debug=True)