"""
knowledge_base.py
------------------
Implements the KNOWLEDGE REPRESENTATION layer of the system.

Courses and their attributes/relationships (prerequisites, skills, career
paths) form a symbolic knowledge base. Student profiles are represented as
structured facts. A small set of hard constraint RULES (e.g. prerequisite
satisfaction) is applied here as classical logical/knowledge-based
reasoning, before the uncertainty-handling layer (recommendation_engine.py)
takes over for soft/fuzzy reasoning.

This separation (hard KB rules vs. soft fuzzy scoring) is a deliberate
architectural choice required by the coursework brief: it demonstrates both
"knowledge representation" and "reasoning under uncertainty" as distinct,
inspectable stages.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# --------------------------------------------------------------------------
# Data classes (structured knowledge representation)
# --------------------------------------------------------------------------

@dataclass
class Course:
    id: str
    name: str
    domain: str
    difficulty: int                      # 1 (easy) - 5 (hard)
    credit_hours: int
    prerequisites: List[str]
    skills_developed: List[str]
    interest_tags: List[str]
    career_paths: List[str]
    delivery_mode: str
    workload_hours_per_week: int

    @staticmethod
    def from_dict(d: dict) -> "Course":
        return Course(
            id=d["id"],
            name=d["name"],
            domain=d["domain"],
            difficulty=int(d["difficulty"]),
            credit_hours=int(d["credit_hours"]),
            prerequisites=list(d.get("prerequisites", [])),
            skills_developed=list(d.get("skills_developed", [])),
            interest_tags=list(d.get("interest_tags", [])),
            career_paths=list(d.get("career_paths", [])),
            delivery_mode=d.get("delivery_mode", "in_person"),
            workload_hours_per_week=int(d.get("workload_hours_per_week", 5)),
        )


@dataclass
class StudentProfile:
    student_id: str
    name: str
    gpa: float
    completed_courses: List[str]
    interests: Dict[str, float]          # tag -> strength in [0, 1]
    skills: Dict[str, int]               # skill -> self-rated level 1-5
    career_goal: str
    available_hours_per_week: int
    preferred_delivery_mode: Optional[str] = None

    @staticmethod
    def from_dict(d: dict) -> "StudentProfile":
        return StudentProfile(
            student_id=d.get("student_id", "S000"),
            name=d.get("name", "Student"),
            gpa=float(d.get("gpa", 3.0)),
            completed_courses=list(d.get("completed_courses", [])),
            interests=dict(d.get("interests", {})),
            skills=dict(d.get("skills", {})),
            career_goal=d.get("career_goal", ""),
            available_hours_per_week=int(d.get("available_hours_per_week", 6)),
            preferred_delivery_mode=d.get("preferred_delivery_mode"),
        )


# --------------------------------------------------------------------------
# Knowledge base container + hard-constraint reasoning
# --------------------------------------------------------------------------

class KnowledgeBase:
    """
    Loads the course knowledge base and exposes classical (crisp) reasoning
    over it: prerequisite-chain satisfaction, "already completed" exclusion,
    and simple relational lookups (skills -> courses, career -> courses).
    """

    def __init__(self, courses: List[Course]):
        self._courses: Dict[str, Course] = {c.id: c for c in courses}

    # ---- loading -----------------------------------------------------
    @classmethod
    def from_json(cls, path: str) -> "KnowledgeBase":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls([Course.from_dict(c) for c in raw])

    # ---- accessors -----------------------------------------------------
    def all_courses(self) -> List[Course]:
        return list(self._courses.values())

    def get(self, course_id: str) -> Optional[Course]:
        return self._courses.get(course_id)

    # ---- hard-constraint (symbolic) reasoning --------------------------
    def prerequisites_satisfied(self, course: Course, student: StudentProfile) -> bool:
        """A course is eligible only if every prerequisite has been completed.
        This is a classical (non-fuzzy) logical AND over completed-course facts.
        """
        completed = set(student.completed_courses)
        return all(p in completed for p in course.prerequisites)

    def is_already_completed(self, course: Course, student: StudentProfile) -> bool:
        return course.id in set(student.completed_courses)

    def eligible_courses(self, student: StudentProfile) -> List[Course]:
        """Apply the hard knowledge-base rules to shrink the search space
        before soft/fuzzy scoring is applied. This mirrors how real advising
        systems filter first with rules, then rank with judgement."""
        result = []
        for course in self._courses.values():
            if self.is_already_completed(course, student):
                continue
            if not self.prerequisites_satisfied(course, student):
                continue
            result.append(course)
        return result


def load_default_knowledge_base() -> KnowledgeBase:
    here = os.path.dirname(os.path.abspath(__file__))
    return KnowledgeBase.from_json(os.path.join(here, "data", "courses.json"))


def load_sample_students() -> List[StudentProfile]:
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "data", "student_profiles.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [StudentProfile.from_dict(s) for s in raw]
