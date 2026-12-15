"""Resume matching routes — / and /matcher (tenant-scoped)."""
from __future__ import annotations

import json
import os
import numpy as np
from flask import Blueprint, render_template, request
from werkzeug.utils import secure_filename

from app.config import settings
from app.repository import add_candidate, get_all_candidates
from app.routes.auth import get_current_recruiter_id
from app.services.document_parser import extract_text
from app.services.embedding_service import get_similarity_scores
from app.services.llm_service import generate_resume_insights
from app.services.retrieval_service import add_candidate_to_index
from app.services.skills_service import extract_skills_from_text

matcher_bp = Blueprint("matcher", __name__)

_ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")


@matcher_bp.route("/")
def index():
    return render_template("index.html")


@matcher_bp.route("/matcher", methods=["POST"])
def matcher():
    recruiter_id = get_current_recruiter_id()
    if recruiter_id is None:
        return (
            render_template(
                "index.html",
                auth_error="Please sign in or register first to upload and match candidates.",
            ),
            401,
        )

    job_description = request.form.get("job_description", "")
    resume_files = request.files.getlist("resumes")
    recruiter_upload_dir = os.path.join(settings.upload_folder, f"recruiter_{recruiter_id}")

    for file in resume_files:
        if file and file.filename:
            filename = secure_filename(file.filename)
            if not filename.lower().endswith(_ALLOWED_EXTENSIONS):
                continue

            os.makedirs(recruiter_upload_dir, exist_ok=True)
            filepath = os.path.join(recruiter_upload_dir, filename)
            file.save(filepath)
            try:
                text = extract_text(filepath)
                skills = extract_skills_from_text(text)
                inserted_id = add_candidate(recruiter_id, filename, text, skills)
                if inserted_id is not None:
                    add_candidate_to_index(
                        {
                            "id": inserted_id,
                            "recruiter_id": recruiter_id,
                            "filename": filename,
                            "content": text,
                            "extracted_skills": json.dumps(list(skills)),
                        },
                        recruiter_id=recruiter_id,
                    )
            finally:
                try:
                    os.remove(filepath)
                except OSError:
                    pass

    all_candidates = get_all_candidates(recruiter_id)
    if not all_candidates:
        return render_template("index.html", message="No candidates in your workspace and no new files uploaded.")

    resumes_text = [c["content"] for c in all_candidates]
    filenames = [c["filename"] for c in all_candidates]

    similarity_scores = get_similarity_scores(job_description, resumes_text)
    similarities = np.array(similarity_scores)
    top_indices = similarities.argsort()[-settings.top_candidates :][::-1]

    top_resumes = [filenames[i] for i in top_indices]
    top_resumes_text = [resumes_text[i] for i in top_indices]
    similarity_percentages = [
        round(min(100.0, max(0.0, float(similarities[i]) * 100)), 1) for i in top_indices
    ]

    ai_insights = []
    for i, resume_text in enumerate(top_resumes_text):
        if i < settings.llm_analyze_top_n:
            insight = generate_resume_insights(job_description, resume_text)
        else:
            insight = {"error": f"Skipped LLM analysis (only top {settings.llm_analyze_top_n} analysed)"}
        ai_insights.append(insight)

    return render_template(
        "index.html",
        message="Top Matching Candidates",
        top_resumes=top_resumes,
        similarity_scores=similarity_percentages,
        ai_insights=ai_insights,
    )
