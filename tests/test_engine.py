"""
Basic unit tests for the knowledge base and recommendation engine.
Run with: python -m pytest tests/ -v   (from the project root)
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from knowledge_base import load_default_knowledge_base, StudentProfile
from recommendation_engine import BaselineRecommender, FuzzyRuleRecommender


def make_student(**overrides):
    defaults = dict(
        student_id="X1", name="Test", gpa=3.5,
        completed_courses=["CS101", "MA210"],
        interests={"artificial_intelligence": 0.9},
        skills={"programming": 4},
        career_goal="machine_learning_engineer",
        available_hours_per_week=8,
    )
    defaults.update(overrides)
    return StudentProfile(**defaults)


def test_prerequisite_filtering_excludes_locked_courses():
    kb = load_default_knowledge_base()
    student = make_student(completed_courses=[])
    eligible_ids = {c.id for c in kb.eligible_courses(student)}
    assert "CS201" not in eligible_ids  # requires CS101
    assert "CS101" in eligible_ids


def test_completed_courses_are_excluded():
    kb = load_default_knowledge_base()
    student = make_student(completed_courses=["CS101"])
    eligible_ids = {c.id for c in kb.eligible_courses(student)}
    assert "CS101" not in eligible_ids


def test_fuzzy_recommender_returns_scores_in_range():
    kb = load_default_knowledge_base()
    student = make_student()
    recs = FuzzyRuleRecommender(kb).recommend(student, top_n=5)
    assert len(recs) > 0
    for r in recs:
        assert 0 <= r.score <= 100


def test_baseline_and_fuzzy_agree_on_top_pick_for_strong_signal():
    """For a student whose interests/career strongly align with one course,
    both methods should rank it highly (sanity check, not strict equality)."""
    kb = load_default_knowledge_base()
    student = make_student(
        interests={"artificial_intelligence": 1.0},
        career_goal="machine_learning_engineer",
        completed_courses=["CS101", "CS201", "MA210"],
    )
    fuzzy_top = FuzzyRuleRecommender(kb).recommend(student, top_n=1)[0]
    baseline_top = BaselineRecommender(kb).recommend(student, top_n=1)[0]
    assert fuzzy_top.course.domain == "Artificial Intelligence"
    assert baseline_top.course.domain == "Artificial Intelligence"


def test_recommendations_are_sorted_descending():
    kb = load_default_knowledge_base()
    student = make_student()
    recs = FuzzyRuleRecommender(kb).recommend(student, top_n=8)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
