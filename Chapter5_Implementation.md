# Chapter 5: Implementation

## 5.1 Introduction

This chapter documents how the architectural design described in Chapter 4 was transformed into a fully working system. It explains, service by service, how each component of **SJAIMAA** (the AI-powered Applicant Tracking System) was built, presents the most important code excerpts (the matching algorithm, the debiasing engine, the quality scorer, and the recommender), describes the implementation challenges encountered together with the solutions applied, and concludes with screenshots of the final running system.

SJAIMAA is composed of four independent services that communicate over REST APIs:

| Service | Technology | Responsibility |
|---------|-----------|----------------|
| **Frontend** | Next.js 14 (App Router) + React 18 + TypeScript + Tailwind CSS | User interface for applicants and employers |
| **Backend** | Spring Boot (Java) | Business logic, JWT authentication, data access and persistence |
| **ML Service** | FastAPI (Python) | Semantic matching, CV quality scoring, job recommendations, debiasing |
| **Database** | MySQL | Durable storage |

The guiding design philosophy is **separation of concerns**. The Spring Boot service owns business logic, security, and database access; *all* intelligent operations (NLP, semantic embeddings, scoring algorithms) are isolated inside a dedicated Python service. This separation allows each service to be developed, tested, deployed, and scaled independently, and means the Java codebase contains **no AI logic at all** — it merely orchestrates calls to the ML service.

### 5.1.1 Request flow at a glance

A typical "match my CV to this job" request flows through the system as follows:

```
Browser (Next.js)
   │  HTTPS + JWT
   ▼
Spring Boot Controller ──► CvJobMatchingService
   │                            │  fetch CV + JobPost from MySQL (JPA)
   │                            ▼
   │                       MlServiceClient ──HTTP──► FastAPI /score/cv-job-match
   │                            ▲                          │
   │                            │  MatchResponse (JSON)    ▼
   │                            └──────────────────  match_cv_to_job()
   ▼                                                  (debias → skills →
Persist CvJobMatchResult to MySQL                      experience → education
   │                                                   → dynamic weights → blend)
   ▼
JSON response rendered in the UI
```

This single flow already touches every layer of the system, and it is the flow that the bulk of this chapter — and the testing in Chapter 6 — concentrates on.

---

## 5.2 Building the ML Service (FastAPI / Python)

The ML service is the intelligent core of the system. It was built with **FastAPI** for its low overhead, high performance, automatic request validation (via Pydantic), and built-in OpenAPI/Swagger documentation. The service is organized into two clear layers:

- **Routers layer** — thin HTTP endpoints that receive requests, validate their bodies, and delegate to the service layer: `matching.py`, `scoring.py`, `recommendations.py`, `refinement.py`, `builder.py`, `render.py`.
- **Services layer** — the actual algorithmic logic, completely decoupled from HTTP, which makes every function independently unit-testable without spinning up a web server.

Behaviour is controlled through environment variables centralized in [config.py](../ml-service/app/config.py), the most important of which are:

| Variable | Default | Purpose |
|----------|---------|---------|
| `SEMANTIC_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-embedding model used for semantic similarity |
| `SEMANTIC_ALPHA` | `0.6` | Blend weight between semantic similarity and lexical overlap |
| `LLM_SKILL_EXTRACTION` | `true` | Enables LLM-assisted skill extraction (needs `GEMINI_API_KEY`) |
| `USE_DEBIASING` | `true` | Enables demographic-signal removal before embedding |

This configuration-driven approach means the system can be tuned, or features can be disabled (for example, turning off the LLM when no API key is available), **without touching code** — a property that proved essential for testing and for graceful degradation.

### 5.2.1 The CV–Job Matching Engine

The CV-to-job matching algorithm is the most significant technical contribution of the project. It lives in [cv_job_matcher.py](../ml-service/app/services/cv_job_matcher.py) and is, at version 3.0, a **multi-signal scoring engine** rather than a naïve keyword matcher. Instead of asking "how many words overlap?", it asks four independent questions and combines their answers with weights that adapt to the job description itself.

#### Pipeline overview

For every (CV, job description) pair the engine runs the following pipeline:

1. **Debias** — strip names, pronouns, and contact details from both texts before any semantic processing (Section 5.2.2).
2. **Skills sub-score** — a hybrid of the ESCO skill taxonomy, LLM-based extraction, and semantic similarity.
3. **Experience sub-score** — semantic similarity over experience sections + seniority-tier detection + years-of-experience extraction (Section 5.2.3).
4. **Education sub-score** — degree-tier comparison + field-of-study semantic relevance.
5. **Location sub-score** — work-type and city compatibility.
6. **Dynamic weighting** — the relative weights of skills/experience/education are inferred from the *language* of the job description.
7. **Final blend** — the weighted text score (90%) is blended with the location score (10%) to produce the overall match.

#### The public entry point

The orchestration is intentionally readable: each stage is a named helper, and the main function reads like the pipeline above.

**Code Excerpt 5-1: The main matching function**

```python
def match_cv_to_job(
    cv_text: str,
    job_description: str,
    applicant_location: str = "",
    job_location: str = "",
) -> CVJobMatchResult:
    """Match a CV against a job description and return a scored breakdown."""

    # Guard clause: refuse to score on insufficient data rather than
    # returning a misleading zero-confidence result.
    if not cv_text.strip() or not job_description.strip():
        return CVJobMatchResult(
            overall_match_score=0.0, ...,
            feedback_text="Insufficient data to compute a match score.",
        )

    # Step 1 — Debias before any semantic processing
    if USE_DEBIASING:
        cv_clean = debias_text(cv_text)
        jd_clean = debias_text(job_description)
    else:
        cv_clean, jd_clean = cv_text, job_description

    # Step 2 — Compute the four sub-scores
    skills_score, matched_skills, missing_skills = _skills_match(cv_clean, jd_clean)
    exp_score,  exp_details = _experience_relevance(cv_clean, jd_clean)
    edu_score,  edu_details = _education_match(cv_clean, jd_clean)
    loc_score,  loc_details = _location_match(applicant_location, job_location)

    # Step 3 — Infer dynamic weights and blend
    w_s, w_e, w_d = _dynamic_weights(jd_clean)
    text_score = w_s * skills_score + w_e * exp_score + w_d * edu_score
    overall = round(0.90 * text_score + 0.10 * loc_score, 4)

    return CVJobMatchResult(overall_match_score=overall, ...)
```

#### Dynamic weight allocation

A static weighting scheme treats every job identically, which is wrong: a job that says *"PhD required"* should weight education more heavily than a job that says *"bootcamp graduates welcome, no degree required."* The engine therefore reads the job description and selects one of three weight profiles:

| JD profile | Skills | Experience | Education |
|------------|:------:|:----------:|:---------:|
| Default | 0.40 | 0.40 | 0.20 |
| Degree-required | 0.40 | 0.35 | 0.25 |
| Skills-focused | 0.45 | 0.40 | 0.15 |

**Code Excerpt 5-2: Inferring weights from JD language**

```python
def _dynamic_weights(jd_text: str) -> Tuple[float, float, float]:
    """Infer (w_skills, w_experience, w_education) from JD language."""
    jd_lower = jd_text.lower()

    degree_required = any(p in jd_lower for p in [
        "degree required", "bachelor's required", "master's required",
        "phd required", "minimum bachelor", "minimum master", ...
    ])
    skills_focused = any(p in jd_lower for p in [
        "bootcamp", "self-taught", "equivalent experience",
        "no degree required", "certifications accepted", "portfolio required",
    ])

    if degree_required:  return 0.40, 0.35, 0.25   # education matters more
    if skills_focused:   return 0.45, 0.40, 0.15   # skills/experience dominate
    return 0.40, 0.40, 0.20                          # v3 default
```

#### Hybrid skill matching

The skills sub-score is itself a small ensemble. Three independent signals are computed and fused:

1. **ESCO taxonomy overlap** — skills from the multi-industry ESCO vocabulary found in both texts.
2. **LLM extraction overlap** — skills extracted by a large language model (Gemini), which catches novel tools and domain terms the static vocabulary misses (e.g. *LangChain*, *dbt*).
3. **Semantic similarity** — cosine similarity of sentence embeddings, which captures conceptual overlap even when the exact term is absent.

The taxonomy and LLM skill sets are *unioned* (the LLM fills gaps left by the static vocabulary), and the overlap is measured with both the **Jaccard index** and **JD-coverage** (what fraction of the job's required skills the candidate actually has). JD-coverage is weighted more heavily (0.6 vs 0.4) because, for hiring, *covering the employer's requirements* matters more than the raw size of the intersection.

**Code Excerpt 5-3: Fusing lexical and semantic skill signals**

```python
# Merge static taxonomy with LLM extraction — LLM fills vocabulary gaps
cv_skills = cv_esco | cv_llm
jd_skills = jd_esco | jd_llm

matched = _deduplicate_skills(cv_skills & jd_skills)
missing = _filter_covered_missing(jd_skills - cv_skills, cv_skills)

union       = cv_skills | jd_skills
jaccard     = len(matched) / max(len(union), 1)
jd_coverage = len(matched) / max(len(jd_skills), 1)
esco_score  = min(1.0, jaccard * 0.4 + jd_coverage * 0.6)

sem_score = get_semantic_similarity(cv_text[:1500], jd_text[:1500])

# SEMANTIC_ALPHA (0.6) controls the semantic-vs-lexical blend
score = min(1.0, SEMANTIC_ALPHA * sem_score + (1.0 - SEMANTIC_ALPHA) * esco_score)
```

#### LLM-assisted skill extraction

The LLM extractor in [skill_extractor.py](../ml-service/app/services/skill_extractor.py) sends the CV/JD text to Gemini with a carefully constrained prompt that asks for **only** a JSON array of concise, lowercased skill strings, explicitly forbidding generic filler like *"strong communication."* Two engineering details make this production-safe:

- **Caching** — results are cached by the SHA-256 hash of the input text, so the same CV or JD is never sent to the API twice within a session (zero extra cost, lower latency). The cache is a bounded LRU (512 entries).
- **Graceful degradation** — if `GEMINI_API_KEY` is unset, the feature flag is off, or the API call fails for any reason, the extractor returns `[]` and the engine silently continues with ESCO-only matching. The system never breaks because the LLM is unavailable.

### 5.2.2 The Debiasing Engine

A core objective of SJAIMAA is **fair hiring**. Sentence-embedding models can encode demographic signals (a name, a pronoun, a nationality) that have nothing to do with competence, and those signals can leak into the match score. To prevent this, every text is cleaned *before* it ever reaches the embedding model, following the approach of AIES 2024 (arXiv 2407.20371). The cleaning is implemented in four passes in [debiaser.py](../ml-service/app/services/debiaser.py):

**Code Excerpt 5-4: Removing demographic signals**

```python
def debias_text(text: str) -> str:
    """
    Apply four passes:
      1. Contact information (email, phone, LinkedIn/GitHub URLs)
      2. Apparent name lines ("First Last" at the start of a line)
      3. Gender pronouns and honorifics (he/she/Mr/Mrs/Miss...)
      4. Explicit demographic disclosures (nationality, DOB, religion...)
    """
    text = _CONTACT_RE.sub(" ", text)        # email / phone / URLs
    text = _NAME_LINE_RE.sub(" ", text)      # name-like lines
    text = _GENDER_RE.sub(" ", text)         # gendered pronouns/honorifics
    text = _DEMOGRAPHIC_RE.sub(" ", text)    # explicit disclosures
    text = re.sub(r"[ \t]{2,}", " ", text)   # collapse whitespace, keep newlines
    return text.strip()
```

A key design decision is that **only personal identifiers are removed** — skills, job titles, and professional content are fully preserved. Newlines are deliberately *not* collapsed, because the downstream section parser relies on line structure to detect headers such as `WORK EXPERIENCE` and `EDUCATION`. Debiasing therefore improves fairness *without* degrading matching accuracy.

### 5.2.3 The Structured Experience Analyzer

Unlike a naïve approach that would compare experience sections with TF-IDF alone, the experience sub-score (in [experience_analyzer.py](../ml-service/app/services/experience_analyzer.py)) blends **three structured signals**, motivated by a 500K-resume study (arXiv 2106.11846) showing that prior experience is the strongest predictor of seniority transitions:

```
exp_score = 0.40 × semantic + 0.35 × seniority_match + 0.25 × years_match
```

- **Semantic (40%)** — cosine similarity between the CV's experience/projects/summary sections and the JD.
- **Seniority match (35%)** — the CV's seniority tier (Entry → Junior → Mid → Senior → Leadership) is detected from job-title keywords *and* from total years, taking the higher of the two estimates, then compared against the tier the JD asks for.
- **Years match (25%)** — date ranges (e.g. `2020–2024`, `Jan 2019 – present`) are extracted with regex, **merged to avoid double-counting overlapping employment**, summed, and compared as a ratio against the JD's stated minimum (e.g. *"3+ years"*).

**Code Excerpt 5-5: Years extraction, overlap merging, and ratio scoring**

```python
# Extract and merge overlapping employment ranges to get true total years
cv_ranges = _extract_year_ranges(cv_text)      # [(2020, 2024), (2018, 2021), ...]
cv_years  = _merge_and_sum(cv_ranges)          # merges overlaps, then sums

# Score the candidate's years against the JD requirement as a ratio
if jd_years_req > 0 and cv_years > 0:
    ratio = cv_years / jd_years_req
    if   ratio >= 1.00: years_score = 1.00
    elif ratio >= 0.70: years_score = 0.75
    elif ratio >= 0.50: years_score = 0.55
    else:               years_score = 0.35
```

The analyzer also returns a rich debug dictionary (detected tiers, sub-scores) which the UI surfaces to the applicant so the score is **explainable**, not a black box.

### 5.2.4 The Education Matcher

Education is scored in `_education_match` as **70% degree-tier comparison + 30% field-of-study relevance**. Degrees are mapped to an ordered tier system (High School = 1 … PhD = 6). The candidate scores `1.0` when their degree tier meets or exceeds the requirement, `0.70` when they are exactly one tier below, and `0.40` when further below. When extractable, the field of study (e.g. "Computer Science") is also semantically compared against the JD's stated requirement, so a Biology degree and a Computer Science degree are not treated as equivalent for a software role.

A subtle but important detail is the **word-boundary-aware degree check**, which prevents false matches such as the substring `ms` inside `algorithms`:

```python
def _degree_in(phrase: str, text: str) -> bool:
    """Word-boundary-aware check — prevents 'ms' matching 'algorithms'."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text))
```

### 5.2.5 The CV Quality Scorer

In contrast to the matching engine (which is job-specific), the CV quality scorer in [cv_quality_scorer.py](../ml-service/app/services/cv_quality_scorer.py) evaluates a CV **independently of any job**, across four dimensions:

| Dimension | Weight | What it measures |
|-----------|:------:|------------------|
| Structure | 30% | Presence of standard sections (education, experience, skills, …) |
| Completeness | 25% | Content depth (word count, bullet points, date ranges, metrics) |
| Keyword Quality | 25% | Action verbs, ESCO skill density, absence of weak phrases |
| Impact | 20% | Achievement orientation (quantification, outcome verbs, specificity) |

```python
overall = round(
    s_score * 0.30 + c_score * 0.25 + k_score * 0.25 + i_score * 0.20, 4
)
```

Two research-backed behaviours stand out. First, **weak phrases** such as *"responsible for"* or *"helped with"* incur a penalty, while strong **action verbs** (*developed, implemented, optimized*) and **outcome verbs** (*reduced, increased, achieved*) are rewarded. Second, the **impact** dimension specifically rewards *quantified* bullet points — the ratio of bullets containing a number — because industry research (LinkedIn, Jobscan) shows quantified achievements are the strongest signal of a top-ranked CV. The scorer returns up to five concrete, actionable improvement suggestions rather than just a number.

### 5.2.6 The Job Recommender

The recommender in [recommender.py](../ml-service/app/services/recommender.py) deliberately *reuses* the matching engine: it scores the applicant's active CV against every open job, filters by a minimum threshold, sorts descending, and returns the top *N* with a human-readable reason.

**Code Excerpt 5-6: Reusing the matcher to rank jobs**

```python
def recommend_jobs(cv_text, jobs, top_n=10, threshold=0.25):
    results = []
    for job in jobs:
        jd_text = "\n".join(filter(None, [title, domain, skills, description]))
        if not jd_text:
            continue
        try:
            result = match_cv_to_job(cv_text, jd_text)
        except Exception:
            continue   # never let one bad job abort the whole ranking
        if result.overall_match_score >= threshold:
            results.append(RecommendationItem(
                job_post_id=job.get("job_post_id", 0),
                match_score=result.overall_match_score,
                reason=_build_reason(result, job),   # "85% match — strong skills alignment..."
            ))
    results.sort(key=lambda r: r.match_score, reverse=True)
    return results[:top_n]
```

Reusing the matcher guarantees that recommendations are **consistent** with a direct match request, and the per-job `try/except` ensures that a single malformed job posting can never abort the entire recommendation run.

---

## 5.3 Building the Backend (Spring Boot / Java)

The Spring Boot service orchestrates the frontend, the ML service, and the database. It follows a conventional layered architecture: `Controller → Service → Repository → Entity`.

The single most important architectural property is that **the Java service contains no AI logic whatsoever.** All scoring is delegated to the Python service through a dedicated `MlServiceClient`. For example, `CvJobMatchingService` retrieves the `Cv` and `JobPost` entities via JPA repositories, calls the ML service, and persists the returned `CvJobMatchResult` — but the *intelligence* lives entirely in Python.

This boundary also defines the system's **failure behaviour**, which is a form of graceful degradation:

- For a **direct match**, if the ML service is unavailable the service throws a clear `MlServiceUnavailableException` rather than fabricating a result. The user receives an honest error instead of a wrong score.
- For **recommendations**, if the ML service is unavailable the service returns an **empty list**, so the rest of the page still renders.

This deliberate, explicit handling of the ML dependency is one of the most heavily tested behaviours in Chapter 6.

---

## 5.4 Building the Frontend (Next.js)

The user interface is built with **Next.js 14** (App Router), **React 18**, and **TypeScript**, styled with **Tailwind CSS**, and communicates with the backend via **axios**. The key screens include the job board, the CV-to-job matching page with its score breakdown, the job-recommendations page, the CV quality report, and a CV builder that exports to PDF (using `jspdf` and `html2canvas`). TypeScript provides end-to-end type safety from the API response shape down to the rendered components, reducing an entire class of runtime errors.

---

## 5.5 Implementation Challenges and Solutions

Building a multi-signal, fair, and resilient matching system surfaced a number of concrete problems. The table below summarizes the most significant challenges and the engineering solution applied to each — every solution corresponds to real code in the repository.

| Challenge | Solution applied |
|-----------|------------------|
| **Naïve keyword matching** fails to understand synonyms (e.g. "ML" vs "Machine Learning"). | Adopted semantic embeddings (`BAAI/bge-small-en-v1.5`) so similarity is measured by *meaning*, not exact strings. |
| **The static skill vocabulary misses novel tools** (e.g. LangChain, dbt). | Blended ESCO taxonomy with **LLM-based extraction** (Gemini), unioning both skill sets. |
| **Calling the LLM on every request is slow and costly.** | SHA-256–keyed cache: the same text is never sent twice per session; bounded LRU eviction. |
| **Demographic bias** can leak through names and pronouns into embeddings. | A four-pass `debias_text` runs *before* every embedding call, removing only personal identifiers. |
| **Falsely "missing" compound skills** (CV has "api" and "development" separately, JD asks for "api development"). | `_filter_covered_missing` drops a compound skill from the missing list when all its component words are already covered. |
| **Plural duplicate skills** ("api" and "apis") inflate the skill set. | `_deduplicate_skills` keeps the shorter form and discards trivial plurals. |
| **False degree matches** (substring "ms" inside "algorithms"). | Word-boundary–aware `_degree_in` regex with lookbehind/lookahead. |
| **Double-counting overlapping employment** when summing years of experience. | `_merge_and_sum` merges overlapping date ranges before summing total years. |
| **A static weighting scheme treats every job identically.** | `_dynamic_weights` adapts the skills/experience/education weights to the JD's own language. |
| **An ML-service outage could crash the whole system.** | Graceful degradation: explicit exception for matches, empty list for recommendations, and a neutral 0.5 fallback if the embedding model fails to load. |
| **Tight coupling between business logic and AI would hurt maintainability.** | Complete separation: Java (business/auth/data) and Python (AI) communicate only over REST. |

---

## 5.6 Screenshots of the Final System

> **Note:** Insert the actual system screenshots here. A suggested ordering, each with a brief caption, is:
>
> - **Figure 5-1:** Login / sign-up screen.
> - **Figure 5-2:** Applicant dashboard.
> - **Figure 5-3:** CV-to-job matching tool showing the overall score and the skills/experience/education breakdown.
> - **Figure 5-4:** Matched skills, missing skills, and the generated feedback text.
> - **Figure 5-5:** Job recommendations page with match percentage and reason per job.
> - **Figure 5-6:** CV quality report (the four dimensions and the list of improvement suggestions).
> - **Figure 5-7:** CV builder and PDF export.
> - **Figure 5-8:** Employer view for posting a job and managing applicants.
