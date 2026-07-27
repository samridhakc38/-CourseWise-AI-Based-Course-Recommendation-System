# CourseWise — AI-Based Student Course Recommendation System

An undergraduate AI coursework project demonstrating **knowledge
representation**, **reasoning under uncertainty (fuzzy logic)**, a
**working interface**, and **empirical evaluation against a baseline**.

## 1. Problem

Students often struggle to choose courses that match their interests,
existing skills, and career goals, especially when prerequisite chains and
workload constraints make some options infeasible. CourseWise models this
as an AI advising problem rather than a plain classification task: it
combines a symbolic knowledge base (courses, prerequisites, skills, career
paths) with a fuzzy rule-based reasoning layer that scores course fit under
uncertainty, and explains *why* each course was recommended.

## 2. Why AI (not just a lookup table or plain ML classifier)

- Course "fit" is inherently vague — "strong interest," "good skill
  match," and "manageable workload" are matters of degree, not binary
  facts. Fuzzy logic is designed exactly for this kind of graded
  reasoning.
- Prerequisite eligibility is a genuine logical/knowledge-representation
  problem (a course is only reachable via satisfied prerequisite chains).
- A plain supervised classifier would need large labelled historical data
  we don't have, and would produce a single score with no explanation.
  The rule-based fuzzy approach is interpretable and explainable by
  design, which is essential for an advising context.

## 3. AI domains used

- Knowledge representation & symbolic reasoning (rule-based prerequisite
  checking)
- Fuzzy logic / approximate reasoning under uncertainty
- Recommender systems / ranking
- Basic evaluation methodology from information retrieval
  (precision@k, recall@k, hit rate)

## 4. System architecture

```
Student input (Streamlit UI)
        │
        ▼
StudentProfile (structured fact)
        │
        ▼
KnowledgeBase.eligible_courses()   <- hard rules: prerequisites, completion
        │
        ▼
Feature extraction (interest_match, skill_match, career_alignment,
                     difficulty_fit, workload_fit)   [0-1 crisp values]
        │
        ├──► BaselineRecommender  (fixed weighted sum)      \
        │                                                    } compared
        └──► FuzzyRuleRecommender (fuzzify → rules → defuzzify) /
        │
        ▼
Ranked Recommendation list (score + natural-language reasons)
        │
        ▼
Streamlit interface (app.py)
```

## 5. Knowledge representation

`knowledge_base.py` defines `Course` and `StudentProfile` as structured
records. Prerequisite relationships form a directed dependency graph;
`KnowledgeBase.eligible_courses()` performs classical logical filtering
(AND over "prerequisite completed" facts) before any scoring happens.

## 6. Uncertainty handling — fuzzy inference

`recommendation_engine.py` implements a compact, dependency-free fuzzy
engine:

1. **Fuzzification** — each 0-1 feature is mapped to LOW / MEDIUM / HIGH
   membership degrees via triangular membership functions.
2. **Rule base** — ~10 IF-THEN rules (e.g. *IF interest_match is HIGH AND
   career_alignment is HIGH THEN suitability is HIGH*) combined with the
   MIN t-norm for AND, each with a hand-tuned rule weight.
3. **Defuzzification** — weighted-average (Sugeno-style) defuzzification
   over singleton output levels (LOW=20, MEDIUM=55, HIGH=90) produces a
   final 0-100 suitability score.

## 7. Interface

`app.py` is a Streamlit app: users build a profile (GPA, completed
courses, interests, skills, career goal, available hours) in the sidebar,
choose a recommender method (fuzzy / baseline / hybrid / compare all), and
view ranked, explained recommendations with suitability scores.

## 8. Evaluation & baseline comparison

`evaluation.py` defines three test-scenario student profiles with
expert-defined "relevant" course sets, and computes **precision@k**,
**recall@k**, **hit-rate@k**, and average suitability score for the
baseline, fuzzy, and hybrid methods. Run:

```bash
python evaluation.py
```

## Folder structure

```
coursewise/
├── app.py                    # Streamlit interface
├── knowledge_base.py         # Course/StudentProfile classes + KB reasoning
├── recommendation_engine.py  # Fuzzy engine, baseline, hybrid recommenders
├── evaluation.py             # Metrics + test scenarios + baseline comparison
├── utils.py                  # Formatting helpers
├── requirements.txt
├── README.md
├── data/
│   ├── courses.json          # Course knowledge base (15 sample courses)
│   └── student_profiles.json # Sample student profiles for the demo
└── tests/
    └── test_engine.py        # Unit tests (pytest)
```

## Setup & run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run the evaluation report:
```bash
python evaluation.py
```

Run unit tests:
```bash
python -m pytest tests/ -v
```

## Limitations

- Ground-truth relevance labels for evaluation are expert-defined
  heuristically, not derived from real student outcomes.
- The course catalogue (15 courses) is a representative sample, not a full
  institutional dataset.
- Fuzzy rule weights were hand-tuned by inspection rather than learned
  from data; a production system would calibrate them against historical
  enrolment and outcome data.
- Feature extraction uses simple tag-overlap heuristics rather than NLP-
  based semantic matching, so free-text interests are not currently
  supported.

## Usability reflection

The rule-based, explainable design was chosen deliberately over a black-box
ML model: every recommendation ships with plain-language reasons, which
matters for user trust in an academic advising context. During informal
testing, users found the sidebar profile-building process slightly long
for a first-time user — a future iteration could support importing a
transcript or a shorter guided onboarding flow. The "Compare all" method
view is useful for the coursework's evaluation narrative but would likely
be hidden from end users in a production deployment.
"# -CourseWise-AI-Based-Course-Recommendation-System" 
