from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from flask import Flask, render_template, request

from app.matcher import MatchRequest, match_resume_to_jd

BASE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/match")
    def match():
        resume_file = request.files.get("resume")
        jd_file = request.files.get("job_description")
        mode = request.form.get("mode", "tfidf")

        if not resume_file or not jd_file:
            return render_template(
                "index.html",
                error="Please upload both a resume and a job description.",
            )

        # Read into memory; we avoid saving uploads to disk.
        resume_bytes = resume_file.read()
        jd_bytes = jd_file.read()

        req = MatchRequest(
            resume_filename=resume_file.filename or "resume",
            resume_content=resume_bytes,
            jd_filename=jd_file.filename or "job_description",
            jd_content=jd_bytes,
            mode=mode,
        )

        result = match_resume_to_jd(req)

        if result.error:
            return render_template("index.html", error=result.error)

        return render_template("result.html", result=asdict(result))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
