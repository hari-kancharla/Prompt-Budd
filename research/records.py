"""Persistent research records.

Append-only, human- and machine-readable record of the research program:
hypotheses, literature findings, mathematical formulations, experimental
protocols, raw results, failed experiments, reviewer objections, and open
scientific questions. Stored as JSONL under research_records/ so nothing is
ever overwritten — including unfavorable and failed results.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import RECORDS_ROOT


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append(kind: str, entry: dict[str, Any], subdir: str) -> Path:
    dirpath = RECORDS_ROOT / subdir
    dirpath.mkdir(parents=True, exist_ok=True)
    fname = f"{kind}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
    path = dirpath / fname
    record = {"timestamp": _now(), "kind": kind, **entry}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


# ---------------------------------------------------------------------- #
# Hypotheses
# ---------------------------------------------------------------------- #
def record_hypothesis(title: str, statement: str, rationale: str,
                      prediction: str, test: str, status: str = "open") -> Path:
    return _append("hypothesis", {
        "title": title, "statement": statement, "rationale": rationale,
        "prediction": prediction, "test": test, "status": status,
    }, "hypotheses")


def update_hypothesis_status(title: str, status: str, finding: str = "") -> Path:
    return _append("hypothesis_update", {
        "title": title, "status": status, "finding": finding,
    }, "hypotheses")


# ---------------------------------------------------------------------- #
# Literature
# ---------------------------------------------------------------------- #
def record_literature(topic: str, citation: str, core_idea: str,
                      limitation: str, relevance: str,
                      cpu_feasible: bool = False) -> Path:
    return _append("literature", {
        "topic": topic, "citation": citation, "core_idea": core_idea,
        "limitation": limitation, "relevance": relevance,
        "cpu_feasible": cpu_feasible,
    }, "literature")


# ---------------------------------------------------------------------- #
# Math / formulations
# ---------------------------------------------------------------------- #
def record_formulation(name: str, formulation: str, notes: str = "") -> Path:
    return _append("formulation", {
        "name": name, "formulation": formulation, "notes": notes,
    }, "formulations")


# ---------------------------------------------------------------------- #
# Experiments / results
# ---------------------------------------------------------------------- #
def record_experiment(config: dict, result: dict, status: str = "completed") -> Path:
    return _append("experiment", {
        "status": status, "config": config, "result": result,
    }, "experiments")


def record_failed_experiment(config: dict, error: str, traceback: str = "",
                             lesson: str = "") -> Path:
    return _append("failed_experiment", {
        "status": "failed", "config": config, "error": error,
        "traceback": traceback, "lesson": lesson,
    }, "failed")


# ---------------------------------------------------------------------- #
# Reviewer objections
# ---------------------------------------------------------------------- #
def record_reviewer_objection(objection: str, raised_by: str = "independent_reviewer",
                              severity: str = "substantive",
                              resolution: str = "", resolved: bool = False,
                              response: str = "") -> Path:
    return _append("reviewer_objection", {
        "objection": objection, "raised_by": raised_by, "severity": severity,
        "resolution": resolution, "resolved": resolved, "response": response,
    }, "reviewer_objections")


# ---------------------------------------------------------------------- #
# Open questions
# ---------------------------------------------------------------------- #
def record_open_question(question: str, context: str = "",
                         importance: str = "medium") -> Path:
    return _append("open_question", {
        "question": question, "context": context, "importance": importance,
    }, "open_questions")


__all__ = [
    "record_hypothesis", "update_hypothesis_status", "record_literature",
    "record_formulation", "record_experiment", "record_failed_experiment",
    "record_reviewer_objection", "record_open_question",
]
