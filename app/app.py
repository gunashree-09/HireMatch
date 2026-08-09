from flask import Flask, render_template, request
import os

from predictor import rank_candidates

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/screen", methods=["POST"])
def screen():

    jd_text = request.form["job_description"]

    top_k = int(request.form["top_k"])

    files = request.files.getlist("resumes")

    paths = []

    for file in files:

        if file.filename == "":
            continue

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(save_path)

        paths.append(save_path)

    results = rank_candidates(
        jd_text,
        paths,
        top_k
    )

    return render_template(
        "results.html",
        results=results
    )


if __name__ == "__main__":

    app.run(
        debug=True
    )