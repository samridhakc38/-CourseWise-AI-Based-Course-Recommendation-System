"""
evaluation.py
--------------
Experimentation and evaluation harness comparing the FuzzyRuleRecommender
against the BaselineRecommender (and optionally the Hybrid recommender).

Because there is no public labelled dataset of "correct" student->course
recommendations, this coursework uses an EXPERT-DEFINED GROUND TRUTH: for
each test student profile, a small set of courses is manually identified
(in this file, transparently, as `RELEVANT_COURSES`) as genuinely suitable,
based on the same criteria a human academic advisor would use (career
alignment + interest overlap + eligibility). This is a standard technique
for evaluating recommender systems when real usage logs are unavailable,
and should be reported as a LIMITATION in the report (see README).

Metrics implemented:
    - Precision@k
    - Recall@k
    - Top-k Hit Rate (whether at least one relevant course appears in top-k)
    - Average suitability score of top-k (custom, engine-native metric)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

from knowledge_base import KnowledgeBase, StudentProfile, load_default_knowledge_base
from recommendation_engine import (
    BaselineRecommender,
    FuzzyRuleRecommender,
    HybridRecommender,
    Recommendation,
)


# --------------------------------------------------------------------------
# Test scenarios: student profile + expert-defined relevant course IDs
# --------------------------------------------------------------------------

@dataclass
class TestScenario:
    name: str
    student: StudentProfile
    relevant_course_ids: List[str]


def build_test_scenarios() -> List[TestScenario]:
    scenarios = [
        TestScenario(
            name="AI/ML-focused student with strong programming background",
            student=StudentProfile(
                student_id="T1", name="Test Student 1", gpa=3.6,
                completed_courses=["CS101", "CS201", "MA210"],
                interests={"artificial_intelligence": 0.95, "data_science": 0.6},
                skills={"programming": 4, "statistics": 3, "problem_solving": 4},
                career_goal="machine_learning_engineer",
                available_hours_per_week=9,
            ),
            relevant_course_ids=["CS305", "CS310", "CS410"],
        ),
        TestScenario(
            name="Beginner interested in web development, limited time",
            student=StudentProfile(
                student_id="T2", name="Test Student 2", gpa=2.7,
                completed_courses=["CS101"],
                interests={"web_development": 0.9, "software_development": 0.7},
                skills={"programming": 2, "javascript": 1},
                career_goal="web_developer",
                available_hours_per_week=5,
            ),
            relevant_course_ids=["WD215", "HCI280"],
        ),
        TestScenario(
            name="Data-oriented student aiming for data science career",
            student=StudentProfile(
                student_id="T3", name="Test Student 3", gpa=3.8,
                completed_courses=["CS101", "CS201", "MA210", "DS220"],
                interests={"data_science": 0.9, "business_analytics": 0.4},
                skills={"statistics": 5, "data_analysis": 4, "programming": 4},
                career_goal="data_scientist",
                available_hours_per_week=8,
            ),
            relevant_course_ids=["DS330", "CS305"],
        ),
    ]
    return scenarios


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def precision_at_k(recommended_ids: List[str], relevant_ids: List[str], k: int) -> float:
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(recommended_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = recommended_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def hit_rate_at_k(recommended_ids: List[str], relevant_ids: List[str], k: int) -> int:
    top_k = recommended_ids[:k]
    return 1 if any(cid in relevant_ids for cid in top_k) else 0


def average_score(recs: List[Recommendation]) -> float:
    if not recs:
        return 0.0
    return round(sum(r.score for r in recs) / len(recs), 2)


# --------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------

def run_evaluation(k: int = 5) -> Dict[str, Dict[str, float]]:
    kb = load_default_knowledge_base()
    recommenders = {
        "baseline": BaselineRecommender(kb),
        "fuzzy": FuzzyRuleRecommender(kb),
        "hybrid": HybridRecommender(kb),
    }

    scenarios = build_test_scenarios()
    aggregate = {name: {"precision": [], "recall": [], "hit_rate": [], "avg_score": []}
                 for name in recommenders}

    detailed_log = []

    for scenario in scenarios:
        for name, engine in recommenders.items():
            recs = engine.recommend(scenario.student, top_n=k)
            rec_ids = [r.course.id for r in recs]

            p = precision_at_k(rec_ids, scenario.relevant_course_ids, k)
            r = recall_at_k(rec_ids, scenario.relevant_course_ids, k)
            h = hit_rate_at_k(rec_ids, scenario.relevant_course_ids, k)
            avg_s = average_score(recs)

            aggregate[name]["precision"].append(p)
            aggregate[name]["recall"].append(r)
            aggregate[name]["hit_rate"].append(h)
            aggregate[name]["avg_score"].append(avg_s)

            detailed_log.append({
                "scenario": scenario.name,
                "method": name,
                "recommended": rec_ids,
                "relevant": scenario.relevant_course_ids,
                "precision@k": p,
                "recall@k": r,
                "hit@k": h,
                "avg_score": avg_s,
            })

    summary = {}
    for name, metrics in aggregate.items():
        summary[name] = {
            f"precision@{k}": round(sum(metrics["precision"]) / len(metrics["precision"]), 3),
            f"recall@{k}": round(sum(metrics["recall"]) / len(metrics["recall"]), 3),
            f"hit_rate@{k}": round(sum(metrics["hit_rate"]) / len(metrics["hit_rate"]), 3),
            "avg_suitability_score": round(sum(metrics["avg_score"]) / len(metrics["avg_score"]), 2),
        }

    return {"summary": summary, "detailed_log": detailed_log}


def print_report(k: int = 5) -> None:
    results = run_evaluation(k=k)
    print("=" * 70)
    print(f"EVALUATION REPORT (k={k})")
    print("=" * 70)

    print("\n--- Summary (averaged across test scenarios) ---")
    header = f"{'Method':<12} {'Precision':<11} {'Recall':<9} {'HitRate':<9} {'AvgScore':<9}"
    print(header)
    print("-" * len(header))
    for method, m in results["summary"].items():
        print(f"{method:<12} {m[f'precision@{k}']:<11} {m[f'recall@{k}']:<9} "
              f"{m[f'hit_rate@{k}']:<9} {m['avg_suitability_score']:<9}")

    print("\n--- Per-scenario detail ---")
    for entry in results["detailed_log"]:
        print(f"\nScenario: {entry['scenario']}")
        print(f"  Method: {entry['method']}")
        print(f"  Recommended: {entry['recommended']}")
        print(f"  Relevant (ground truth): {entry['relevant']}")
        print(f"  Precision@k={entry['precision@k']}  Recall@k={entry['recall@k']}  "
              f"Hit@k={entry['hit@k']}  AvgScore={entry['avg_score']}")

    print("\n" + "=" * 70)
    print("LIMITATIONS")
    print("=" * 70)
    print("""
- Ground-truth relevance labels are expert-defined heuristically rather
  than sourced from real student outcomes, so metrics indicate relative
  behaviour of the methods rather than absolute correctness.
- The knowledge base (15 courses) is a representative sample for academic
  demonstration purposes, not a full institutional catalogue.
- Fuzzy rule weights were tuned manually by inspection; a production
  system would calibrate them against historical enrolment/outcome data.
- Feature extraction (e.g. interest_match, skill_match) uses simple
  heuristics; richer NLP-based interest matching could improve accuracy.
""")


if __name__ == "__main__":
    print_report(k=5)
