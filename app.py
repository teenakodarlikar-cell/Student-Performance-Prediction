from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Model load
with open("student_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        reading = float(request.form["reading"])
        writing = float(request.form["writing"])

        # Fixed values for remaining encoded features
        input_data = [[
            0,  # gender (female)
            2,  # race/ethnicity
            3,  # parental education
            1,  # lunch
            0,  # test preparation
            reading,
            writing
        ]]

        prediction = round(model.predict(input_data)[0], 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)