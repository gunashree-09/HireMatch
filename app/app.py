from flask import Flask, render_template, request
import os

from app.predictor import rank_candidates


app = Flask(__name__)


# ============================================================
# Upload Configuration
# ============================================================

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# Home Page
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# Screen Candidates
# ============================================================

@app.route(
    "/screen",
    methods=["POST"]
)
def screen():

    # --------------------------------------------------------
    # Get Job Description
    # --------------------------------------------------------

    jd_text = request.form.get(
        "job_description",
        ""
    ).strip()

    if not jd_text:

        return "Job description is required.", 400


    # --------------------------------------------------------
    # Get Top K
    # --------------------------------------------------------

    top_k = int(
        request.form.get(
            "top_k",
            10
        )
    )


    # --------------------------------------------------------
    # Get Uploaded Resumes
    # --------------------------------------------------------

    files = request.files.getlist(
        "resumes"
    )

    paths = []


    # --------------------------------------------------------
    # Save Resumes
    # --------------------------------------------------------

    for file in files:

        if file.filename == "":
            continue

        save_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(
            save_path
        )

        paths.append(
            save_path
        )


    # --------------------------------------------------------
    # Validate Upload
    # --------------------------------------------------------

    if not paths:

        return "Please upload at least one resume.", 400


    # --------------------------------------------------------
    # Rank Candidates
    # --------------------------------------------------------

    results = rank_candidates(
        jd_text,
        paths,
        top_k
    )


    # --------------------------------------------------------
    # Display Results
    # --------------------------------------------------------

    return render_template(
        "results.html",
        results=results
    )


# ============================================================
# Run Flask
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )