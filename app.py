from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(
    open("model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""

    if request.method == "POST":

        text = request.form["text"]

        transformed = vectorizer.transform([text])

        prediction = model.predict(
            transformed
        )[0]

        result = prediction

    return render_template(
        "index.html",
        result=result
    )

if __name__ == "__main__":
    app.run(debug=True)