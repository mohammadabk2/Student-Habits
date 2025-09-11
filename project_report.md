# Project Title

Student Habits and Academic Performance

## Course

Machine Learning

### Authors (Names and IDs)

Jad Jaraisy - 211758057
Mohammed Abu Khdeir - 212418818

### Date

14/09/2025

## Problem Definition

### Background and Motivation

Academic performance relates to daily habits (study, sleep, screen time, etc.). Using a synthetic but realistic dataset (n=1000), we analyze these relationships and build a reproducible predictor of exam score to inform practical guidance for students and instructors.

### Problem Statement

Predict final exam score from pre‑exam habits using a supervised regression pipeline. Inputs include study hours, sleep, screen time, attendance, diet quality, mental health, and related behaviors. We compare simple baselines and standard ML models and report performance on a held‑out test set.

### Assumptions and Constraints

- Synthetic but realistic; one row per student; features known pre‑exam.
- Predictive (not causal); results reflect dataset stationarity.
- Educational use; no sensitive PII modeled.
- Tuning only on train/CV; test used once for final report.

## Data

### Sources and Licensing

Simulated dataset of 1,000 students for educational use (no PII). Link: [Kaggle dataset](https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance/data)

### Data Collection Methodology

- Generated to reflect common educational findings (study/sleep help; excessive screen time hurts) with noise for realism.
- Target is a noisy function of habits, bounded to [0,100]; predictors are pre‑exam only (no leakage by construction).

### Dataset Size and Time Range

- Size: 1,000 students (one record per student).
- Features: 15+ predictors capturing habits and context; one continuous target (final exam score).
- Time frame: Single academic term snapshot (aggregated behaviors over the term); no explicit timestamps in this release.

### Data Quality Assessment

- Types/ranges valid; target in [0,100]; no impossible values.
- Only parental_education has NA (~9.1%).
- Predictors are pre‑exam; no leakage by construction.

### Initial EDA Highlights

**All summaries use n=1000 unless noted. Outliers via Tukey’s 1.5×IQR.**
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

- Categorical levels: 
  - gender: Female 48.1% (481), Male 47.7% (477), Other 4.2% (42).
  - part-time job: Yes 21.5% (215), No 78.5% (785).
  - diet quality: Poor 18.5% (185), Fair 43.7% (437), Good 37.8% (378)
  - parental education level: Missing 9.1% (91), High School 39.2% (392), Bachelor 35.0% (350), Master 16.7% (167).
  - internet quality: Poor 16.2% (162), Average 39.1% (391), Good 44.7% (447).
  - extracurricular participation: Yes 31.8% (318), No 68.2% (682).

- Validity and outliers: No invalid values found; outlier rule: IQR Tukey's fence; action: fitting caps on training folds only (pipeline/CV); test untouched.
- Associations and correlations (evaluation on training set):

  **Using Pearson method for numeric vs numeric correlation matrix on 3rd round we get:**
  - Study hours per day very positively correlated with exam score with a correlation of 0.827.
  - Mental health rating also positively correlated with exam score with a correlation of 0.329.
  - Attendance percentage, sleep hours and exercise frequency all positively correlated with exam score with a correlation of 0.102, 0.125 and 0.147 respectively.
  - Social media hours and netflix hours negatively correlated with exam score with a correlation of -0.193 and -0.167 respectively.
  
  Spearman correlations on the training set were nearly identical to Pearson, indicating relationships are largely monotonic.
  Low pairwise correlations (|r| < 0.1) among features; however, this does not rule out nonlinear or interaction effects.

  **Using Chi-square, Cramér's V and p-value to evaluate relationships of categorical vs categorical features:**
  All p-values > 0.05, and all Cramér's V ≤ 0.08, no observed evidence of association and any relationship is negligible in strength.

  **Using point-biserial for numeric vs binary-categorical:**
  On the training set, numeric–binary associations were negligible (|r| ≤ 0.053) and not significant (all p > 0.1).

  **Using one-way ANOVA for multi-level categorical vs continuous numerical target:**
  On the training set, one-way ANOVA found no significant mean differences in exam_score across levels of any multi-level categorical feature (all p > 0.2), and effect sizes were negligible (eta² ≤ 0.004).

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
- Outliers: evaluate AdaBoost with and without winsorization inside the pipeline; preserve n=1000.

### Label Definition

- Primary label: exam_score (continuous).
- Optional binary label: high_grade = 1 if exam_score ≥ 85 else 0.

### Feature Vector Design

- Use raw numeric features as-is.
- Derived binaries:
  - missing_parental_education = 1 if parental_education is NA, else 0.
  - part_time_job_binary, extracurricular_binary as described.
- Categorical features: one-hot encode multi-class features; use ordinal mapping for `diet_quality` and `internet_quality` (state the order). For linear models, drop one dummy to avoid multicollinearity; keep all for trees.
- Preserve original measurements (study_hours_per_day, sleep_hours, social_media_hours, netflix_hours, attendance, etc.); any scaling happens at modeling time via the pipeline.

## Experiments and Results
**First experiment** with a simple one-hot encoding pipeline and turning missing values into their own missingness features on training dataset shows:
1) Random forests performed best with an MSE of 44.3125 and an R2 of 0.8459
2) AdaBoost came in second with an MSE of 58.4928 and an R2 of 0.7962
3) Decision Tree in third with an MSE of 102.2975 and an R2 of 0.6441

**Second experiment** with more feature engineering shows that all the models improved in the cross-validation stage but only Adaboost improved during the testing stage, this means that with our new features the models are memorizing the training data (overfitting) and are not generalizing well to unseen data when testing comes.
Since we have a clear sign that Adaboost improved during testing and the others didnt this proves that our feature engineering did infact capture and explain the relationships of data well and all we need is to prevent overfitting on RandomForests and DecisionTree in order for them to generalize better.

**Solution to overfitting**:
We can now try parameter hyper-tuning in order to prevent overfitting and improve generalization in RandomForsets, DecisionTree and AdaBoost.

**Third experiment** with parameter hyper-tuning and feature engineering the results we got are:
<br><br><br><br><br><br><br>

## RandomForests

| Experiment   | MSE       | R2     |
|--------------|-----------|--------|
| Experiment 3 | 38.4157   | 0.8501 |
| Experiment 2 | 39.1560   | 0.8473 |
| Experiment 1 | 39.0568   | 0.8476 |

| Parameter             | Default Value | Best Value |
|-----------------------|---------------|------------|
| `n_estimators`        | 100           | 300        |
| `max_depth`           | None          | 10         |
| `min_samples_leaf`    | 1             | 2          |
| `min_samples_split`   | 2             | 2          |

## AdaBoost

| Experiment   | MSE       | R2     |
|--------------|-----------|--------|
| Experiment 3 | 45.1208   | 0.8240 |
| Experiment 2 | 46.1397   | 0.8200 |
| Experiment 1 | 52.5298   | 0.7951 |

| Parameter             | Default Value | Best Value |
|-----------------------|---------------|------------|
| `n_estimators`        | 50            | 100        |
| `learning_rate`       | 1.0           | 1          |

## DecisionTree

| Experiment   | MSE       | R2     |
|--------------|-----------|--------|
| Experiment 3 | 80.1196   | 0.6875 |
| Experiment 2 | 97.3846   | 0.6202 |
| Experiment 1 | 88.1860   | 0.6561 |

| Parameter             | Default Value | Best Value |
|-----------------------|---------------|------------|
| `max_depth`           | None          | None       |
| `min_samples_leaf`    | 1             | 4          |
| `min_samples_split`   | 2             | 10         |

<br><br><br>

## Conclusions
In Conclusion to our final model evaluations we can see that on the second test's results after feature engineering compared to the first raw test the models performed better in cross-validation stage due to overfitting and memorizing the training data but did not end up generalizing well in the testing stage, this does not apply to Adaboost since its a more stable and robust model that learns from past trees by fixing their mistakes therefor it was not affected by overfitting like the other ones.

And in our third stage we can see the overfitting problems totally solved after parameter hyper-tuning especially the max_depth parameter which made the trees simpler and made RandomForests less prone to overfitting which is validated by our test results that show a clear improvement accross all models.