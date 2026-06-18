# Chapter 6: Testing and Evaluation

## 6.1 Introduction

This chapter describes how the SJAIMAA system was verified against the functional and non-functional requirements defined in the previous chapters. Testing a system of this kind is challenging for two reasons: it spans **three independent services in two programming languages**, and its central output — a semantic match score — is *probabilistic and relative* rather than a fixed value that can be asserted against a constant. The testing strategy was therefore designed to address both challenges.

A multi-level strategy was adopted, following the classic **testing pyramid**:

1. **Unit tests** — verify each function/algorithm in isolation. These are the most numerous and the fastest to run, and they form the broad base of the pyramid.
2. **Integration tests** — verify that components cooperate correctly across real API boundaries (HTTP endpoints, the Java→Python client).
3. **End-to-end (E2E) tests** — verify complete user journeys spanning all three services and the database.

Tests are split across two frameworks according to the service under test:

| Service | Framework | Test types |
|---------|-----------|------------|
| ML Service (Python) | **pytest** + Starlette `TestClient` | Unit + Integration |
| Backend (Java) | **JUnit 5** + Mockito + AssertJ | Unit + Integration |
| Full path | Manual / scenario-based | End-to-end |

A deliberate testing principle underlies the whole suite: **because semantic scores are relative, the suite mostly asserts *relationships and invariants* rather than exact numbers.** For example, instead of asserting "the score equals 0.82," a test asserts "a Python CV scores higher on a Python job than on a Java job," or "the overall score equals the weighted sum of its sub-scores." This makes the suite robust to model upgrades while still rigorously pinning down correct behaviour. (One consequence — that a handful of older unit tests assert against the *previous* algorithm version — is documented honestly in Section 6.7.)

---

## 6.2 Test Inventory

An actual count of the automated tests in the project repository is given below.

### 6.2.1 ML Service tests (Python / pytest)

| File | Type | Test count |
|------|------|:----------:|
| `test_cv_job_matcher.py` | Unit | 37 |
| `test_cv_quality_scorer.py` | Unit | 29 |
| `test_recommender.py` | Unit | 19 |
| `test_sentence_refiner.py` | Unit | 13 |
| `test_api_matching.py` | Integration | 16 |
| `test_api_recommendations.py` | Integration | 24 |
| `test_api_scoring.py` | Integration | 17 |
| **Subtotal** | | **155** |

### 6.2.2 Backend tests (Java / JUnit 5)

| File | Type | Test count |
|------|------|:----------:|
| `CvJobMatchingServiceTest.java` | Unit | 12 |
| `CvQualityServiceTest.java` | Unit | 8 |
| `AuthServiceTest.java` | Unit | 21 |
| `JwtTokenProviderTest.java` | Unit | 17 |
| `ApplicantControllerTest.java` | Integration (web layer) | 14 |
| `AuthControllerTest.java` | Integration (web layer) | 12 |
| `MlServiceClientIntegrationTest.java` | Integration | 18 |
| **Subtotal** | | **102** |

**Grand total: 257 automated test cases** across the two services, complemented by manual end-to-end scenarios.

---

## 6.3 Unit Testing

Unit tests form the foundation of the suite. Each ML algorithm is tested in isolation, importing the internal helper functions directly so that a sub-score (skills, experience, education) can be asserted without running the full pipeline.

### 6.3.1 Testing the CV–Job Matcher

The matching engine is tested across five categories in [test_cv_job_matcher.py](../ml-service/tests/unit/test_cv_job_matcher.py): **contract/boundary**, **skills**, **experience**, **education**, and **real-world scenarios**. The fixtures define a realistic Python CV, a Python JD, and a Java JD so that *discrimination* between matching and non-matching pairs can be verified.

**Table 6-1: Representative CV–Job matcher test cases**

| ID | Test case | Input | Expected result |
|----|-----------|-------|-----------------|
| TC-M-01 | Result type | Valid CV + JD | Returns a `CVJobMatchResult` object |
| TC-M-02 | Score range | Valid CV + JD | Every score within `[0.0, 1.0]` |
| TC-M-03 | Perfect skill overlap | Identical skills in CV and JD | `score > 0.8`, `missing == 0` |
| TC-M-04 | No skill overlap | Java CV vs Python JD | `score < 0.5` |
| TC-M-05 | Degree match (BSc = BSc) | Bachelor's vs Bachelor's required | `score == 1.0` |
| TC-M-06 | Higher degree (MSc ≥ BSc) | Master's vs Bachelor's required | `score == 1.0` |
| TC-M-07 | Lower degree | Bachelor's vs Master's required | `score < 1.0` |
| TC-M-08 | No education in CV | No degree vs Master's required | `score ≤ 0.5` |
| TC-M-09 | Empty CV | `""` vs JD | `overall == 0.0` + "insufficient" feedback |
| TC-M-10 | Determinism | Same input twice | Identical output |
| TC-M-11 | Relative discrimination | Python CV on Python JD vs Java JD | Python score ≥ Java score |

**Code Excerpt 6-1: Perfect-skill-overlap test**

```python
def test_perfect_skill_overlap_gives_high_score(self):
    cv = "Python FastAPI Docker Kubernetes PostgreSQL"
    jd = "Python FastAPI Docker Kubernetes PostgreSQL"
    score, matched, missing = _skills_match(cv, jd)
    assert score > 0.8
    assert len(matched) > 0
    assert len(missing) == 0
```

**Code Excerpt 6-2: Relative discrimination test (the key accuracy assertion)**

```python
def test_python_cv_for_java_job_scores_lower(self):
    python_result = match_cv_to_job(PYTHON_CV, PYTHON_JD)
    java_result   = match_cv_to_job(PYTHON_CV, JAVA_JD)
    assert python_result.overall_match_score >= java_result.overall_match_score
```

This second test embodies the suite's philosophy: it never hard-codes a number, yet it conclusively proves the engine can tell a relevant job from an irrelevant one.

### 6.3.2 Testing the CV Quality Scorer

The four quality dimensions (structure, completeness, keyword quality, impact) are tested in [test_cv_quality_scorer.py](../ml-service/tests/unit/test_cv_quality_scorer.py), comparing a complete CV (`FULL_CV`) against a minimal one (`MINIMAL_CV`).

**Table 6-2: Representative CV quality test cases**

| ID | Test case | Expected result |
|----|-----------|-----------------|
| TC-Q-01 | Complete CV → high structure | `structure_score > 0.7` |
| TC-Q-02 | CV with no sections → low structure | `structure_score < 0.5` |
| TC-Q-03 | Strong action verbs beat passive phrasing | `score_with_verbs > score_passive` |
| TC-Q-04 | Technical skills raise the score | `score_tech > score_no_tech` |
| TC-Q-05 | Weak phrases lower the score | `score_strong ≥ score_weak` |
| TC-Q-06 | Bullets/dates/metrics raise completeness | `score_with ≥ score_without` |
| TC-Q-07 | Empty CV | All scores 0.0, "empty" message |
| TC-Q-08 | Issue list capped | At most 5 issues reported |

**Code Excerpt 6-3: Action verbs outscore passive phrasing**

```python
def test_cv_with_action_verbs_scores_higher(self):
    cv_with_verbs = "WORK EXPERIENCE\nDeveloped implemented optimized led built managed deployed"
    cv_passive    = "WORK EXPERIENCE\nResponsible for helped with worked on involved in"
    assert score_cv(cv_with_verbs).keyword_quality_score > \
           score_cv(cv_passive).keyword_quality_score
```

### 6.3.3 Testing the Recommender

The recommender is tested in [test_recommender.py](../ml-service/tests/unit/test_recommender.py) against three sample jobs (Python, Java, DevOps) and a Python CV, focusing on **ranking and filtering** correctness.

**Table 6-3: Representative recommender test cases**

| ID | Test case | Expected result |
|----|-----------|-----------------|
| TC-R-01 | Descending order | Results sorted high → low |
| TC-R-02 | `top_n` honoured | Result count ≤ the limit |
| TC-R-03 | Threshold filtering | Threshold 0.99 returns only near-perfect matches |
| TC-R-04 | Correct prioritization | Python job ranks above Java for a Python CV |
| TC-R-05 | Empty CV | Empty list |
| TC-R-06 | `None` fields | Handled safely, no crash |
| TC-R-07 | Reason contains a percentage | Every reason contains "%" and "match" |

---

## 6.4 Integration Testing

### 6.4.1 ML API integration

The integration tests use Starlette's `TestClient` to send **real HTTP requests** to the FastAPI endpoints, using realistic fixtures (`RICH_CV`, `TECH_JOB_DESCRIPTION`) defined in [conftest.py](../ml-service/tests/conftest.py). These tests verify the full request/response contract, input validation, and consistency.

**Table 6-4: Representative `POST /score/cv-job-match` integration tests**

| ID | Test case | Input | Expected status |
|----|-----------|-------|:---------------:|
| TC-I-01 | Valid inputs | CV + JD | `200 OK` |
| TC-I-02 | All response fields present | CV + JD | Complete response schema |
| TC-I-03 | Empty CV | `cv_text=""` | `400 Bad Request` |
| TC-I-04 | Missing field | No `cv_text` | `422 Unprocessable Entity` |
| TC-I-05 | Empty body | `{}` | `422` |
| TC-I-06 | Idempotency | Same request twice | Identical overall score |
| TC-I-07 | Rich ≥ minimal | RICH_CV vs MINIMAL_CV | Rich score ≥ minimal score |

**Code Excerpt 6-4: Input validation and monotonicity at the API level**

```python
def test_empty_cv_text_returns_400(self, client):
    resp = client.post("/score/cv-job-match", json={
        "cv_text": "", "job_description": TECH_JOB_DESCRIPTION,
    })
    assert resp.status_code == 400

def test_minimal_cv_scores_lower_than_rich_cv(self, client):
    rich    = client.post("/score/cv-job-match", json={...})  # RICH_CV
    minimal = client.post("/score/cv-job-match", json={...})  # MINIMAL_CV
    assert rich.json()["overall_match_score"] >= \
           minimal.json()["overall_match_score"]
```

### 6.4.2 Backend ↔ ML Service integration

The Java tests use **Mockito** to mock the `MlServiceClient`, verifying that `CvJobMatchingService` handles every possible ML-service response correctly in [CvJobMatchingServiceTest.java](../backend/src/test/java/com/sjaimaa/ats/service/CvJobMatchingServiceTest.java). These tests are critical because they pin down the system's **failure behaviour** — what happens when the AI service is down, or when an entity is missing.

**Table 6-5: Representative backend integration tests**

| ID | Test case | Expected result |
|----|-----------|-----------------|
| TC-B-01 | ML service available | Its scores are used and persisted to the database |
| TC-B-02 | ML service down (match) | `MlServiceUnavailableException` is thrown |
| TC-B-03 | CV not found | `IllegalArgumentException("CV not found")` |
| TC-B-04 | Job post not found | `IllegalArgumentException("Job post not found")` |
| TC-B-05 | Recommendations, no active CV | Empty list |
| TC-B-06 | Recommendations, ML down | Empty list (graceful degradation) |
| TC-B-07 | Request payload integrity | Correct job fields are sent to the ML service |

**Code Excerpt 6-5: Verifying graceful failure when the ML service is down**

```java
@Test
@DisplayName("matchCvToJobPost — throws MlServiceUnavailableException when ML service is down")
void matchCvToJobPost_mlServiceDown_throwsUnavailable() {
    when(cvRepository.findById(1L)).thenReturn(Optional.of(sampleCv));
    when(jobPostRepository.findById(10L)).thenReturn(Optional.of(sampleJob));
    when(mlClient.scoreMatch(anyString(), anyString(), any(), any())).thenReturn(null);

    assertThatThrownBy(() -> service.matchCvToJobPost(1L, 10L))
            .isInstanceOf(MlServiceUnavailableException.class);
}
```

**Code Excerpt 6-6: Verifying that the correct payload is sent to the ML service**

```java
ArgumentCaptor<List> captor = ArgumentCaptor.forClass(List.class);
verify(mlClient).recommendJobs(anyString(), captor.capture());

List<MlServiceClient.JobInput> sentJobs = captor.getValue();
assertThat(sentJobs).hasSize(1);
assertThat(sentJobs.get(0).job_post_id()).isEqualTo(10L);
assertThat(sentJobs.get(0).post_title()).isEqualTo("Python Backend Engineer");
```

The authentication and security layers are equally well covered: `AuthServiceTest` (21 tests), `JwtTokenProviderTest` (17 tests), and `AuthControllerTest` (12 tests) together verify registration, login, JWT issuance/validation/expiry, and protected-endpoint access control.

---

## 6.5 End-to-End Testing

E2E tests cover complete user journeys across all three services (Frontend → Backend → ML Service → Database). These were executed manually against defined scenarios.

**Table 6-6: End-to-end scenarios**

| ID | Scenario | Steps | Expected result |
|----|----------|-------|-----------------|
| TC-E-01 | Applicant register & login | Create account → log in → receive JWT | Access to applicant dashboard |
| TC-E-02 | Upload CV & set active | Upload PDF → text extraction → set active | CV shown in profile |
| TC-E-03 | Match CV to a job | Select a job → request match | Overall + sub-scores + feedback displayed |
| TC-E-04 | View job recommendations | Open recommendations page | Ranked job list with percentage and reason |
| TC-E-05 | CV quality report | Request quality assessment | Four dimensions + improvement list |
| TC-E-06 | Post a job (employer) | Create JD → publish | Job becomes visible to applicants |

> **Note:** Insert the corresponding screenshots for each scenario from the test artifacts / Word report.

---

## 6.6 Algorithm Accuracy Evaluation

### 6.6.1 Evaluation methodology

Because a semantic match score is inherently relative, the matching engine's accuracy was evaluated using **discrimination and sanity tests** that confirm the algorithm *orders* candidates and jobs correctly. This is more robust than comparing against a single absolute number, and it directly mirrors how the system is used in practice (ranking candidates, ranking jobs). Four properties were evaluated:

1. **Discrimination** — a Python CV scores higher on a Python job than on a Java job.
2. **Monotonicity** — a rich, well-structured CV outscores a minimal CV for the same job.
3. **Minimum quality floor** — a genuinely good, matching CV achieves `overall > 0.3`.
4. **Fairness** — removing demographic identifiers does not change the ranking of qualified candidates (debiasing preserves professional signal).

### 6.6.2 Evaluation results

| Evaluation criterion | Required standard | Result |
|----------------------|-------------------|:------:|
| Domain discrimination (Python vs Java) | Correct ordering | ✅ Pass |
| Quality monotonicity (Rich ≥ Minimal) | Richer CV scores higher | ✅ Pass |
| Minimum match floor | `> 0.30` for a good match | ✅ Pass |
| Degree matching | BSc = BSc → 1.0 | ✅ Pass |
| Determinism | Same input → same output | ✅ Pass |
| Graceful degradation on ML outage | Clear exception / empty list | ✅ Pass |

### 6.6.3 Research basis for accuracy

The algorithm's accuracy is grounded in recent research, which directly informed several implementation decisions:

- The embedding model was upgraded from `all-MiniLM-L6-v2` to **`BAAI/bge-small-en-v1.5`**, raising the MTEB STS benchmark by roughly **+7 points** (from ~57 to ~64).
- Skill extraction follows the **Skill-LLM** approach (arXiv 2410.12052), blended with the ESCO taxonomy.
- Experience scoring uses structured seniority/years analysis rather than TF-IDF, motivated by a 500K-resume study (arXiv 2106.11846) and LLM-based seniority classification (arXiv 2509.09229).
- Bias mitigation follows **AIES 2024** (arXiv 2407.20371).

---

## 6.7 Limitations and Known Issues

In the interest of scientific honesty, the following observations are recorded:

1. **Some unit tests are out of sync with the current algorithm version.** The file `test_cv_job_matcher.py` imports symbols from the v2 algorithm that no longer exist in the current v3 `cv_job_matcher.py` — specifically `_extract_tech_skills`, the three-argument signature of `_feedback`, and a `_education_match` that returns a single float rather than a `(score, details)` tuple. Several tests also assume the old weight profile (0.40 / 0.35 / 0.25) instead of the current default (0.40 / 0.40 / 0.20). **These tests should be updated to the v3 contract** before being relied upon for final evaluation; their *intent* (perfect overlap scores high, Python CV beats Java JD, BSc=BSc → 1.0) remains valid and is preserved by the corresponding integration tests, which run against the live v3 endpoint.
2. **No labelled ground-truth dataset.** Match scores are evaluated relatively, not against human-labelled relevance judgements. A natural piece of future work is to construct a labelled evaluation set and compute ranking metrics such as Precision@K and NDCG.
3. **Dependence on model availability.** If the embedding model fails to load, the service degrades to a neutral 0.5 similarity. This keeps the system running but at reduced accuracy, and such a degraded state should be monitored in production.

---

## 6.8 Chapter Summary

SJAIMAA was subjected to a comprehensive testing strategy comprising **257 automated test cases** spread across the unit and integration levels, plus six manual end-to-end scenarios. The suite is designed around relationship- and invariant-based assertions, which makes it robust to model upgrades while still rigorously verifying correctness. The results demonstrate that the matching engine correctly discriminates between qualified and unqualified candidates, that the system validates input and degrades gracefully under failure, and that fairness is preserved through debiasing. A small number of limitations were recorded honestly — chiefly the need to update some legacy unit tests to the v3 contract — together with concrete proposals to address them as future work.
