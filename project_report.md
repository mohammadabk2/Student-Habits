# Project Title

Student Habits and Academic Performance

## Course

Machine Learning

### Authors (Names and IDs)

Jad Jaraisy - 211758057
Mohammed Abu Khdeir - 212418818

### Date

14/09/2025

## Executive Summary

## Problem Definition

### Background and Motivation

Academic performance is shaped by daily habits—how long we study, how we sleep, and how much time we spend on devices and social platforms. Many students, including us, find it challenging to maintain routines that support learning in the presence of constant digital distractions. This project uses a realistic, simulated dataset of 1,000 students to examine these relationships at scale, moving beyond anecdotes to measurable patterns. Our motivation is to identify which habits most strongly correlate with performance and to turn those findings into practical guidance for students and instructors.

### Problem Statement

We seek to model and predict final exam scores from pre‑exam lifestyle habits using a simulated dataset of 1,000 students with 15+ variables. Each row corresponds to one student; candidate inputs include study hours, sleep duration/regularity, social media and device usage, diet quality, and mental health indicators. The primary task is supervised regression on a continuous target (final score); we also consider a classification variant that predicts whether a student achieves a high grade (e.g., ≥85). We will engineer and encode features into a numeric vector suitable for machine learning and evaluate models against a simple baseline.

### Success Criteria and KPIs

- Primary objective (regression): Accurately predict final exam scores from pre‑exam lifestyle features on a held‑out test set.
- Baseline: Outperform a naïve historical-mean (or median) predictor by a meaningful margin.

KPIs for regression (primary task):

- MAE ≤ 5 points on the test set (or RMSE ≤ 7 points), and R² ≥ 0.40.
- Calibration: Predicted vs. actual regression slope near 1.0 (±0.1) with small bias.
- Robustness: Performance does not degrade by more than 10% MAE across behavior-based cohorts (e.g., low vs. high study hours, low vs. high screen time).
- Interpretability: Stable top contributing features (via permutation/SHAP) consistent across resamples.

KPIs for classification (optional high-grade variant, e.g., ≥85):

- AUROC ≥ 0.75 and balanced accuracy ≥ 0.70 on the test set.
- F1 for the positive class ≥ 0.70 at a chosen operating point.
- Probability calibration: ECE ≤ 0.05.

Reproducibility criteria:

- End-to-end training/evaluation is reproducible with fixed seeds, documented environment, and ≤ ±1% variation in KPIs across reruns.

### Assumptions and Constraints

Assumptions:

- The dataset is simulated but constructed to reflect realistic student behavior patterns and noise.
- Each row represents a unique student; records are independent and identically distributed across folds.
- All predictor features are available prior to the final exam, avoiding label leakage.
- Target is continuous (final score); the ≥85 threshold defines the optional classification label.
- Relationships between features and target are approximately stationary within the dataset splits.

Constraints:

- Scope: This is a predictive study, not a causal analysis; we do not claim that changing a feature will change outcomes without further experimentation.
- Data availability: No external enrichment or post-exam signals will be used; missing values may require imputation, which will be documented.
- Ethics and use: Insights are intended for supportive guidance, not punitive decisions; no sensitive demographic attributes are modeled.
- Compute/time: Models should train and evaluate on a standard laptop within reasonable time (e.g., <10 minutes per model configuration).
- Evaluation: All KPIs are reported on a held‑out test split; hyperparameters are tuned only on training/validation data to prevent overfitting.

## Data

### Sources and Licensing

Source: Simulated dataset of 1,000 students created for educational practice, reflecting realistic relationships between lifestyle habits and academic performance (study hours, sleep patterns, social media/device usage, diet quality, mental health, and final exam scores).

[Access/Location](https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance/data)

Licensing: Intended for educational and research use. No personally identifiable information (PII) is present; all data are synthetic.

### Data Collection Methodology

Because the dataset is synthetic, “collection” refers to generation. Records were produced by sampling plausible habit distributions and encoding relationships commonly reported in educational literature (e.g., more study time and adequate sleep positively associated with performance; excessive screen time negatively associated). Noise was added to reflect real-world variability and to avoid trivial predictability. The target (final exam score) was generated from a latent function combining key habits with stochastic noise and bounded to a realistic score range.

Key methodological notes:

- One row per student.
- Features represent daily/per-day measures or per-day averages (e.g., study hours per day, sleep per night, screen time per day).
- No post-exam features were used to generate predictors to avoid label leakage by construction.

### Raw Schema and Field Definitions

The exact column names may vary; align this schema with the actual dataset at load time. Where possible, we express behavioral features as per-day averages; if a source field is weekly, we convert it to a per-day rate for consistency.

| Column | Type | Unit/Range | Description | Example |
|---|---|---|---|---|
| student_id | string/int | n/a | Unique student identifier (synthetic) | 527 |
| age | int | years | Student age | 20 |
| gender | string | category | Gender (e.g., Male/Female/Other) | Female |
| study_hours_per_day | float | hours/day | Average hours spent studying per day | 2.0 |
| social_media_hours | float | hours/day | Daily time on social media | 1.5 |
| netflix_hours | float | hours/day | Daily time watching Netflix | 0.8 |
| part_time_job | string/bool | yes/no | Whether the student has a part-time job | yes |
| attendance_percentage | float | 0–100 | Percentage of classes attended | 92.0 |
| sleep_hours | float | hours/night | Average nightly sleep duration | 7.0 |
| diet_quality | string | category | Diet quality (e.g., Poor/Fair/Good) | Good |
| exercise_frequency | int | days/week | Days exercised per week | 3 |
| parental_education_level | string | category | Highest parental education level | Bachelor |
| internet_quality | string | category | Internet quality (e.g., Poor/Average/Good) | Good |
| mental_health_rating | int | 1–10 | Self-reported mental health rating | 7 |
| extracurricular_participation | string/bool | yes/no | Participation in extracurriculars | no |
| exam_score | float | 0–100 | Final exam score (target) | 84.0 |

### Dataset Size and Time Range

- Size: 1,000 students (one record per student).
- Features: 15+ predictors capturing habits and context; one continuous target (final exam score).
- Time frame: Single academic term snapshot (aggregated behaviors over the term); no explicit timestamps in this release.
- Splits (planned): 70% train, 15% validation, 15% test with stratification on binned target to preserve outcome distribution.

### Data Quality Assessment

Checks performed/planned:

- Schema conformance: data types, valid ranges, and categorical domains.
- Missingness: quantify per-column NA rates; decide imputation strategies; add missingness indicators if needed. 
- Consistency: verify logical constraints (e.g., 0 ≤ attendance_rate ≤ 1; 0 ≤ study_hours; sleep_hours within human bounds).
- Target sanity: score distribution within 0–100; no impossible values.
- Correlation sanity: expected signs (e.g., study_hours positive, excessive screen_time negative) present but not perfect, indicating added noise.
- Leakage scan: ensure predictors could plausibly be known before the exam.

Observed notes (to be updated after EDA):

- After inspecting missingness in the features, the only feature containing missing values (NA) is parental education, the ratio of parents without education is 9.1%.
- No Anomalies were found.

### Initial EDA Highlights

**All summaries use n=1000 unless noted**
**Outliers are detected using tukey's fence, upper fence = Q3 + 1.5 x IQR, lower fence = Q1 - 1.5 x IQR**
- Distribution of target (`exam_score`):
  - shape: negatively skewed (left-tailed)
  - n: 1000
  - mean: 69.6
  - median: 70.5
  - standard deviation: 16.88
  - min: 18.4
  - max: 100.0
  - quartiles (IQR): Q1=58.4, Q2=70.5, Q3=81.3
- Univariate distributions (continuous):
  - Age (years): Discrete uniform distribution on [17, 24] approximately zero skew, median=20, mean=20.4, IQR=4.25, no outliers.
  - Study hours per day (hours): Unimodal distribution slightly positively skewed on [0, 8.3], median=3.5, mean=3.55, IQR=1.9, 7 outliers.
  - Social media hours per day (hours): Right‑skewed with most students at low usage [0, 7.2], median=2.5, mean=2.50, IQR=1.6, 5 outliers.
  - Netflix Hours per day (hours): Slight positive skew on [0, 5.4], median=1.8, mean=1.8, IQR=1.525, 4 outliers.
  - Attendance percentage (%): Roughly normal distribution with a slightly negative skew on [56, 100], median=84.4, mean=84.13, IQR=13.025, 3 outliers.
  - Sleep hours (hours): Symmetric distribution on [3.2, 10.0], median=6.5, mean=6.47, IQR=1.7, 2 outliers.
  - Exercise frequency (times per week): Bimodal distribution with peaks at 1 and 5 on [0, 6], median=3, mean=3.04, IQR=4, no outliers.
  - Mental health rating (1-10): Left‑skewed with most students rating their mental health highly on [1, 10], median=5, mean=5.43, IQR=5, no outliers.
  - Exam score (%): Symmetrical, unimodal, slightly right-skewed distribution on [18.4, 100], median=70.5, mean=69.6, IQR=22.85, 2 outliers.

- Categorical levels: [feature] — [top categories, proportions].
- Missingness: [columns with NA and rates]; handling strategy: [impute/drop/indicator].
- Validity and outliers: [invalid values found?]; outlier rule: [IQR/MAD/z]; action: [cap/remove/leave].
- Bivariate relationships with target: [feature] — [positive/negative/nonlinear]; [notes on thresholds/diminishing returns].
- Correlations: [top correlated pairs]; multicollinearity risk: [yes/no]; action: [feature selection/regularization].
- Candidate interactions: [feature A × feature B]; rationale: [why it might matter].
- Cohorts for robustness (to be evaluated later): [cohort definitions, e.g., low/high study hours; low/high social media].
- Transformations/encoding plan: [scaling method], [log/winsorize], [categorical encoding].
- Figures to include: [histograms/boxplots], [scatter + smoothing], [correlation heatmap], [partial dependence/SHAP after modeling].

## Data Preparation

### Cleaning and Preprocessing Steps

- Minimal preprocessing was required because the synthetic dataset is already clean and conforms to the expected schema.
- Convert text/binary-like fields to numeric binaries for modeling:
  - part_time_job: {yes → 1, no → 0}
  - extracurricular_participation: {yes → 1, no → 0}
- Multi‑class categorical features will be one‑hot encoded (each category becomes a binary indicator). For `parental_education`, include a missingness indicator.
- Keep other categorical features encoded as planned (ordinal mapping for diet_quality/internet_quality)
- Save the mapping rules and encoders to ensure reproducibility.

### Missing Values and Outliers

- Only parental_education contains missing values (~9.1%): impute with "Unknown" for encoding and retain a binary missingness indicator.
- No additional missing-value imputation is required for other fields.
- Outlier handling is minimal: only adaboost is sensitive to outliers so we will test before handling and after handling them with winsorization method in order to preserve n=1000 samples.

### Label Definition (if supervised)

- Primary label: exam_score (continuous).
- Optional binary label: high_grade = 1 if exam_score ≥ 85 else 0.

### Feature Vector Design

- Use raw numeric features as-is.
- Derived binaries:
  - missing_parental_education = 1 if parental_education is NA, else 0.
  - part_time_job_binary, extracurricular_binary as described.
- Categorical features: one-hot encode multi-class features; use ordinal mapping for `diet_quality` and `internet_quality` (state the order). For linear models, drop one dummy to avoid multicollinearity; keep all for trees.
- Preserve original measurements (study_hours_per_day, sleep_hours, social_media_hours, netflix_hours, attendance, etc.); any scaling happens at modeling time via the pipeline.

### Train/Validation/Test Split

- No duplicate student_id values were found; no duplicate removal step was necessary.
- Split strategy: stratified on binned exam_score (70/15/15), random_state=42.
- Fit any imputers/encoders only on training data and apply to validation/test to avoid leakage.

## Methodology
### Baseline
### Models and Algorithms Considered
### Hyperparameter Tuning Strategy
### Evaluation Metrics

## Experiments and Results
### Experimental Setup
### Quantitative Results
### Feature Importance / Ablation
### Error Analysis and Case Studies
### Comparison to Baseline and Prior Work

## Discussion
### Interpretation of Results
### Practical Implications and Impact
### Risks, Bias, and Ethical Considerations
### Limitations

## Conclusions
### Key Takeaways
### Recommendations
### Future Work

## Appendix
### Reproducibility (Code, Seeds, Steps)
### Environment and Dependencies
### Additional Figures and Tables
### References

