"""Recruiter authentication routes and multi-tenant session helpers."""
from __future__ import annotations

from typing import Optional
from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for

from app.repository import authenticate_recruiter, create_recruiter, get_recruiter_by_id

auth_bp = Blueprint("auth", __name__)


def get_current_recruiter_id() -> Optional[int]:
    """Return the authenticated recruiter_id from the Flask session, if any."""
    rid = session.get("recruiter_id")
    if rid is None:
        return None
    recruiter = get_recruiter_by_id(int(rid))
    return recruiter["id"] if recruiter else None


def get_current_recruiter() -> Optional[dict]:
    """Return the signed-in recruiter {id, username} or None."""
    rid = session.get("recruiter_id")
    if rid is None:
        return None
    return get_recruiter_by_id(int(rid))


@auth_bp.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) if request.is_json else request.form
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if len(username) < 3 or len(password) < 6:
        msg = "Username must be >= 3 characters and password >= 6 characters."
        if request.is_json:
            return jsonify({"error": msg}), 400
        return render_template("index.html", auth_error=msg), 400

    recruiter = create_recruiter(username, password)
    if not recruiter:
        msg = "Username already exists."
        if request.is_json:
            return jsonify({"error": msg}), 409
        return render_template("index.html", auth_error=msg), 409

    session["recruiter_id"] = recruiter["id"]
    session["recruiter_username"] = recruiter["username"]

    if request.is_json:
        return jsonify({"recruiter": recruiter}), 201
    return redirect(url_for("matcher.index"))


@auth_bp.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) if request.is_json else request.form
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    recruiter = authenticate_recruiter(username, password)
    if not recruiter:
        msg = "Invalid username or password."
        if request.is_json:
            return jsonify({"error": msg}), 401
        return render_template("index.html", auth_error=msg), 401

    session["recruiter_id"] = recruiter["id"]
    session["recruiter_username"] = recruiter["username"]

    if request.is_json:
        return jsonify({"recruiter": recruiter}), 200
    return redirect(url_for("matcher.index"))


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    if request.is_json:
        return jsonify({"status": "logged_out"}), 200
    return redirect(url_for("matcher.index"))


@auth_bp.route("/me", methods=["GET"])
def me():
    recruiter = get_current_recruiter()
    if not recruiter:
        return jsonify({"error": "Not authenticated"}), 401
    return jsonify({"recruiter": recruiter}), 200
