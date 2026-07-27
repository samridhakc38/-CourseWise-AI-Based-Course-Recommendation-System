"""
recommendation_engine.py
-------------------------
Implements REASONING UNDER UNCERTAINTY on top of the knowledge base.

Two independent recommenders are provided so the coursework can compare
approaches empirically (see evaluation.py):

1. BaselineRecommender
   A simple, deterministic keyword/tag-overlap ranker with no uncertainty
   handling. Used as the control condition.

2. FuzzyRuleRecommender
   A lightweight, self-contained fuzzy-logic engine (triangular membership
   functions + an IF-THEN rule base + weighted centroid defuzzification).
   No external fuzzy library is required, which keeps the system
   transparent and easy to explain in a report/demo.

Fuzzy variables used
---------------------
Inputs (each computed as a crisp value in [0,1] then fuzzified):
    interest_match   - how well the course matches stated interests
    skill_match       - how well the student's current skill level fits
    career_alignment  - how well the course supports the stated career goal
    difficulty_fit    - how well course difficulty matches student's GPA/level
    workload_fit      - how well the workload fits available hours

Output:
    suitability - LOW / MEDIUM / HIGH, defuzzified to a 0-100 score.

The rule base encodes expert-style advising heuristics, e.g.:
    IF interest_match is HIGH AND career_alignment is HIGH
        THEN suitability is HIGH
    IF skill_match is LOW AND difficulty_fit is LOW
        THEN suitability is LOW
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple

from knowledge_base import Course, StudentProfile, KnowledgeBase


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------

@dataclass
class Recommendation:
    course: Course
    score: float                 # 0-100 suitability / ranking score
    reasons: List[str]
    method: str                  # which recommender produced this


# --------------------------------------------------------------------------
# Shared crisp feature extraction (used by both recommenders)
# --------------------------------------------------------------------------

def _interest_match(course: Course, student: StudentProfile) -> float:
    if not course.interest_tags:
        return 0.0
    scores = [student.interests.get(tag, 0.0) for tag in course.interest_tags]
    return max(scores) if scores else 0.0


def _skill_match(course: Course, student: StudentProfile) -> float:
    if not course.skills_developed:
        return 0.5
    levels = [student.skills.get(s, 1) for s in course.skills_developed]
    avg_level = sum(levels) / len(levels)          # 1-5 scale
    # Students with *some* existing footing (not zero, not maxed) benefit most;
    # normalize to 0-1 with a mild preference for readiness.
    return min(1.0, avg_level / 5.0 + 0.15)


def _career_alignment(course: Course, student: StudentProfile) -> float:
    if not student.career_goal:
        return 0.3
    return 1.0 if student.career_goal in course.career_paths else 0.15


def _difficulty_fit(course: Course, student: StudentProfile) -> float:
    # Map GPA (0-4) to an expected comfortable difficulty band (1-5)
    expected = 1 + (student.gpa / 4.0) * 4
    distance = abs(course.difficulty - expected)
    return max(0.0, 1.0 - distance / 4.0)


def _workload_fit(course: Course, student: StudentProfile) -> float:
    if student.available_hours_per_week <= 0:
        return 0.5
    ratio = course.workload_hours_per_week / student.available_hours_per_week
    if ratio <= 1.0:
        return 1.0 - (0.3 * ratio)      # comfortably fits
    return max(0.0, 1.0 - (ratio - 1.0))  # penalize overload


def extract_features(course: Course, student: StudentProfile) -> Dict[str, float]:
    return {
        "interest_match": _interest_match(course, student),
        "skill_match": _skill_match(course, student),
        "career_alignment": _career_alignment(course, student),
        "difficulty_fit": _difficulty_fit(course, student),
        "workload_fit": _workload_fit(course, student),
    }


# --------------------------------------------------------------------------
# Minimal fuzzy-logic toolkit (triangular membership functions)
# --------------------------------------------------------------------------

def _tri(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function with vertices (a, b, c)."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzify(x: float) -> Dict[str, float]:
    """Fuzzify a crisp value in [0,1] into LOW / MEDIUM / HIGH membership."""
    return {
        "low": _tri(x, -0.01, 0.0, 0.5),
        "medium": _tri(x, 0.15, 0.5, 0.85),
        "high": _tri(x, 0.5, 1.0, 1.01),
    }


# Output singleton values used for weighted-average (Sugeno-style) defuzzification
OUTPUT_LEVELS = {"low": 20.0, "medium": 55.0, "high": 90.0}


# Rule base: each rule is (antecedent conditions, consequent level, weight)
# Antecedent conditions are (variable, fuzzy_set) pairs combined with AND
# (implemented as the MIN t-norm).
RULES: List[Tuple[List[Tuple[str, str]], str, float]] = [
    ([("interest_match", "high"), ("career_alignment", "high")], "high", 1.2),
    ([("interest_match", "high"), ("skill_match", "high")], "high", 1.0),
    ([("career_alignment", "high"), ("difficulty_fit", "high")], "high", 1.0),
    ([("interest_match", "medium"), ("career_alignment", "medium")], "medium", 0.9),
    ([("skill_match", "medium"), ("difficulty_fit", "medium")], "medium", 0.8),
    ([("workload_fit", "high"), ("interest_match", "medium")], "medium", 0.6),
    ([("interest_match", "low"), ("career_alignment", "low")], "low", 1.1),
    ([("skill_match", "low"), ("difficulty_fit", "low")], "low", 1.0),
    ([("workload_fit", "low")], "low", 0.7),
    ([("difficulty_fit", "low"), ("career_alignment", "medium")], "low", 0.5),
]


def fuzzy_infer(features: Dict[str, float]) -> float:
    """Run the Mamdani-style rule base and return a defuzzified 0-100 score
    using weighted-average defuzzification."""
    memberships = {var: fuzzify(val) for var, val in features.items()}

    numerator = 0.0
    denominator = 0.0
    for conditions, consequent, weight in RULES:
        firing_strength = min(memberships[var][fuzzy_set] for var, fuzzy_set in conditions)
        firing_strength *= weight
        if firing_strength <= 0:
            continue
        numerator += firing_strength * OUTPUT_LEVELS[consequent]
        denominator += firing_strength

    if denominator == 0:
        # No rule fired strongly; fall back to a plain weighted average
        return round(100 * sum(features.values()) / len(features), 2)

    return round(numerator / denominator, 2)


def build_reasons(features: Dict[str, float], student: StudentProfile, course: Course) -> List[str]:
    reasons = []
    if features["interest_match"] >= 0.6:
        reasons.append("Matches your stated interests strongly.")
    elif features["interest_match"] <= 0.2:
        reasons.append("Limited overlap with your stated interests.")

    if features["career_alignment"] >= 0.8:
        reasons.append(f"Directly supports your career goal ({student.career_goal.replace('_', ' ')}).")

    if features["skill_match"] >= 0.7:
        reasons.append("Builds on skills you already have.")
    elif features["skill_match"] <= 0.3:
        reasons.append("May require skills you have not yet developed.")

    if features["difficulty_fit"] <= 0.3:
        reasons.append("Difficulty level may be a stretch given your academic record.")
    elif features["difficulty_fit"] >= 0.7:
        reasons.append("Difficulty level is well matched to your academic record.")

    if features["workload_fit"] <= 0.4:
        reasons.append("Workload may exceed your available study time.")

    if not reasons:
        reasons.append("Moderate overall fit across interests, skills, and workload.")
    return reasons


# --------------------------------------------------------------------------
# Recommenders
# --------------------------------------------------------------------------

class BaselineRecommender:
    """Deterministic ranking baseline: simple weighted sum of raw features,
    with NO fuzzy/uncertainty reasoning. Used as the control method."""

    method_name = "baseline_weighted_sum"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def recommend(self, student: StudentProfile, top_n: int = 5) -> List[Recommendation]:
        candidates = self.kb.eligible_courses(student)
        scored = []
        for course in candidates:
            f = extract_features(course, student)
            # Fixed linear weights, no uncertainty handling
            score = (
                0.4 * f["interest_match"]
                + 0.3 * f["career_alignment"]
                + 0.2 * f["skill_match"]
                + 0.1 * f["difficulty_fit"]
            ) * 100
            reasons = [
                "Ranked using a fixed weighted-sum baseline "
                "(interest 40%, career 30%, skill 20%, difficulty 10%)."
            ]
            scored.append(Recommendation(course, round(score, 2), reasons, self.method_name))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n]


class FuzzyRuleRecommender:
    """Knowledge-base filtering + fuzzy rule-based scoring (handles
    uncertainty/vagueness in how well a course 'fits' a student)."""

    method_name = "fuzzy_rule_based"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def recommend(self, student: StudentProfile, top_n: int = 5) -> List[Recommendation]:
        candidates = self.kb.eligible_courses(student)
        scored = []
        for course in candidates:
            features = extract_features(course, student)
            score = fuzzy_infer(features)
            reasons = build_reasons(features, student, course)
            scored.append(Recommendation(course, score, reasons, self.method_name))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n]


class HybridRecommender:
    """Optional hybrid: averages the fuzzy score and baseline score to
    demonstrate an ensemble approach, as permitted by the brief."""

    method_name = "hybrid"

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb
        self.fuzzy = FuzzyRuleRecommender(kb)
        self.baseline = BaselineRecommender(kb)

    def recommend(self, student: StudentProfile, top_n: int = 5) -> List[Recommendation]:
        fuzzy_scores = {r.course.id: r for r in self.fuzzy.recommend(student, top_n=1000)}
        baseline_scores = {r.course.id: r for r in self.baseline.recommend(student, top_n=1000)}
        merged = []
        for cid, frec in fuzzy_scores.items():
            brec = baseline_scores.get(cid)
            combined = round(0.65 * frec.score + 0.35 * brec.score, 2) if brec else frec.score
            merged.append(Recommendation(frec.course, combined, frec.reasons, self.method_name))
        merged.sort(key=lambda r: r.score, reverse=True)
        return merged[:top_n]
