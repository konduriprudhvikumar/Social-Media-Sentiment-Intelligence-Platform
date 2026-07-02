import csv
from io import TextIOWrapper

from flask import Flask, render_template, request
import pickle

app = Flask(__name__, template_folder=".")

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

@app.route("/batch", methods=["POST"])
def batch():
    uploaded_file = request.files.get("csv_file")
    if not uploaded_file:
        return render_template("index.html", error="Please upload a CSV file.")

    stream = TextIOWrapper(uploaded_file.stream, encoding="utf-8-sig")
    reader = csv.DictReader(stream)
    fieldnames = {
        field.strip().lower(): field
        for field in (reader.fieldnames or [])
    }
    text_column = next(
        (
            fieldnames[name]
            for name in ("text", "tweet", "content", "message")
            if name in fieldnames
        ),
        None
    )

    if text_column is None:
        return render_template(
            "index.html",
            error="CSV must include a text, tweet, content, or message column."
        )

    rows = []
    counts = {}
    for row in reader:
        text = (row.get(text_column) or "").strip()
        if not text:
            continue
        transformed = vectorizer.transform([text])
        prediction = model.predict(transformed)[0]
        counts[prediction] = counts.get(prediction, 0) + 1
        rows.append({"text": text, "prediction": prediction})

    if not rows:
        return render_template(
            "index.html",
            error="CSV did not include any non-empty text rows."
        )

    return render_template(
        "index.html",
        batch_rows=rows[:10],
        batch_total=len(rows),
        batch_counts=counts,
        text_column=text_column
    )

if __name__ == "__main__":
    app.run(debug=True)
