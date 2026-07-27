"""
app.py
------
Streamlit interface for CourseWise: an AI-based student course
recommendation system. Lets a user build a student profile interactively,
generates recommendations using the fuzzy rule-based engine (and, for
comparison, the baseline engine), and displays explanations + suitability
scores for each recommended course.

Run with:
    streamlit run app.py
"""

import streamlit as st

from knowledge_base import (
    KnowledgeBase,
    StudentProfile,
    load_default_knowledge_base,
    load_sample_students,
)
from recommendation_engine import (
    BaselineRecommender,
    FuzzyRuleRecommender,
    HybridRecommender,
)
from utils import prettify, score_band

st.set_page_config(page_title="CourseWise - AI Course Recommender", page_icon="🎓", layout="wide")

# --------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------

@st.cache_resource
def get_kb() -> KnowledgeBase:
    return load_default_knowledge_base()


kb = get_kb()
all_interest_tags = sorted({tag for c in kb.all_courses() for tag in c.interest_tags})
all_skills = sorted({s for c in kb.all_courses() for s in c.skills_developed})
all_careers = sorted({cp for c in kb.all_courses() for cp in c.career_paths})
all_course_ids = sorted(c.id for c in kb.all_courses())

# --------------------------------------------------------------------
# Sidebar: build a student profile
# --------------------------------------------------------------------

st.sidebar.title("🎓 CourseWise")
st.sidebar.caption("AI-Based Student Course Recommendation System")

st.sidebar.header("Student Profile")

sample_students = {s.name: s for s in load_sample_students()}
sample_choice = st.sidebar.selectbox(
    "Load a sample profile (optional)", ["-- Build my own --"] + list(sample_students.keys())
)

if sample_choice != "-- Build my own --":
    preset: StudentProfile = sample_students[sample_choice]
else:
    preset = None

name = st.sidebar.text_input("Name", value=preset.name if preset else "")
gpa = st.sidebar.slider("GPA (0.0 - 4.0)", 0.0, 4.0, preset.gpa if preset else 3.0, 0.1)

completed = st.sidebar.multiselect(
    "Completed courses", all_course_ids, default=preset.completed_courses if preset else []
)

career_goal = st.sidebar.selectbox(
    "Career goal", all_careers,
    index=all_careers.index(preset.career_goal) if preset and preset.career_goal in all_careers else 0,
)

hours = st.sidebar.slider(
    "Hours/week available for study", 1, 15, preset.available_hours_per_week if preset else 6
)

st.sidebar.subheader("Interests (0 = none, 1 = very strong)")
interests = {}
default_interests = preset.interests if preset else {}
for tag in all_interest_tags:
    interests[tag] = st.sidebar.slider(
        prettify(tag), 0.0, 1.0, float(default_interests.get(tag, 0.0)), 0.05, key=f"int_{tag}"
    )

st.sidebar.subheader("Self-rated skills (1-5)")
skills = {}
default_skills = preset.skills if preset else {}
for skill in all_skills:
    skills[skill] = st.sidebar.slider(
        prettify(skill), 1, 5, int(default_skills.get(skill, 1)), 1, key=f"skl_{skill}"
    )

top_n = st.sidebar.slider("Number of recommendations", 3, 10, 5)

method = st.sidebar.radio(
    "Recommendation method",
    ["Fuzzy Rule-Based (recommended)", "Baseline (weighted sum)", "Hybrid", "Compare all"],
)

generate = st.sidebar.button("Generate Recommendations", type="primary")

# --------------------------------------------------------------------
# Main panel
# --------------------------------------------------------------------

st.title("🎓 CourseWise: AI-Based Course Recommendation System")
st.write(
    "This tool combines a **course knowledge base**, **hard prerequisite "
    "reasoning**, and a **fuzzy rule-based inference engine** to recommend "
    "courses suited to your interests, skills, and career goals — with "
    "transparent explanations for every suggestion."
)

if not name:
    st.info("Enter a name and set your profile in the sidebar, then click **Generate Recommendations**.")

if generate:
    student = StudentProfile(
        student_id="INTERACTIVE",
        name=name or "Student",
        gpa=gpa,
        completed_courses=completed,
        interests=interests,
        skills=skills,
        career_goal=career_goal,
        available_hours_per_week=hours,
    )

    eligible = kb.eligible_courses(student)
    st.caption(
        f"{len(eligible)} of {len(kb.all_courses())} courses are eligible "
        f"after applying prerequisite and completion rules from the knowledge base."
    )

    def render_recs(recs, engine_label):
        for rank, rec in enumerate(recs, start=1):
            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.subheader(f"{rank}. {rec.course.name}  ({rec.course.id})")
                    st.write(
                        f"**Domain:** {rec.course.domain}  |  "
                        f"**Difficulty:** {rec.course.difficulty}/5  |  "
                        f"**Credits:** {rec.course.credit_hours}  |  "
                        f"**Mode:** {prettify(rec.course.delivery_mode)}"
                    )
                    st.write("**Why this course:**")
                    for reason in rec.reasons:
                        st.write(f"- {reason}")
                with col2:
                    st.metric("Suitability", f"{rec.score:.0f}/100")
                    st.write(f"**{score_band(rec.score)}**")

    if method == "Compare all":
        tabs = st.tabs(["Fuzzy Rule-Based", "Baseline", "Hybrid"])
        with tabs[0]:
            render_recs(FuzzyRuleRecommender(kb).recommend(student, top_n), "fuzzy")
        with tabs[1]:
            render_recs(BaselineRecommender(kb).recommend(student, top_n), "baseline")
        with tabs[2]:
            render_recs(HybridRecommender(kb).recommend(student, top_n), "hybrid")
    else:
        engine = {
            "Fuzzy Rule-Based (recommended)": FuzzyRuleRecommender(kb),
            "Baseline (weighted sum)": BaselineRecommender(kb),
            "Hybrid": HybridRecommender(kb),
        }[method]
        recs = engine.recommend(student, top_n)
        if not recs:
            st.warning("No eligible courses found. Try completing prerequisite courses first.")
        else:
            render_recs(recs, method)

st.divider()
with st.expander("ℹ️ About the AI methods used in this system"):
    st.markdown(
        """
**Knowledge representation:** Courses, prerequisites, skills, and career
paths are stored as structured facts (`knowledge_base.py`) and reasoned
over with classical logic (prerequisite-chain satisfaction).

**Reasoning under uncertainty:** The `FuzzyRuleRecommender` fuzzifies
continuous features (interest match, skill match, career alignment,
difficulty fit, workload fit) into LOW / MEDIUM / HIGH membership degrees,
applies an IF-THEN rule base, and defuzzifies the result into a 0-100
suitability score using weighted-average defuzzification.

**Baseline:** A fixed-weight linear scoring function with no uncertainty
handling, used as a comparison point in `evaluation.py`.
        """
    )
