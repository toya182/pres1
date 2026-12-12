# Hypertension Risk Analytics and Decision-Support Application

CMP7005 Programming for Data Analysis (Cardiff Metropolitan University, 2026–27).

This project explores which demographic, lifestyle and clinical factors are linked to hypertension in a dataset of 5,000 adults, tests whether hypertension can be predicted **without** using blood-pressure readings, and presents the findings in an interactive Streamlit dashboard.

## Research questions

1. Which modifiable lifestyle factors (salt, physical activity, alcohol, BMI) are linked to higher hypertension rates?
2. How do hypertension and its blood-pressure components change with age?
3. Do risk factors combine, so that people with several of them are at much higher risk?
4. Can hypertension be predicted from risk factors alone, without the blood-pressure readings, and how accurately?

## Repository contents

| File | What it is |
|---|---|
| `Studio_EDA_Hypertension_updated.ipynb` | Colab notebook: data quality checks, imputation, EDA, leakage check, classification and regression models |
| `hypertension_dashboard_cleaned.py` | Streamlit dashboard with preprocessing options, filters and six analysis tabs |
| `hypertension_dataset_5000 (1).csv` | Raw dataset (5,000 rows, 18 columns) |
| `requirements.txt` | Python packages needed to run the notebook and the app |

## Key decisions

- **Missing alcohol answers (27%) kept as "Not Reported"**: this group had a lower hypertension rate than people who answered, so the gaps were not random.
- **Other gaps (1–4%) filled with group medians** (same gender and age group; waist by gender and BMI category), checked before and after.
- **Outliers kept**: under 2% per column and medically plausible.
- **Data leakage found**: `Hypertension` is calculated directly from the two BP readings (100% match), so all BP columns were excluded from the models.

## Main results

- Hypertension rises from 13% (age 18–29) to 67% (75+).
- Very High salt 54% vs Low 18%; Sedentary 49% vs Active 19%; Obese 48% vs Normal weight 21%.
- Risk flags add up: 8% with none, 81% with five.
- Logistic Regression: 78.9% accuracy, ROC AUC 0.845, without any BP reading.

## How to run the dashboard

```bash
pip install -r requirements.txt
streamlit run hypertension_dashboard_cleaned.py
```

Keep the CSV file in the same folder as the app. In the sidebar, set **Categorical missing values** to **"Label as missing"** to match the notebook's treatment of missing alcohol answers.

## Limitations

Cross-sectional data (associations, not causes), self-reported lifestyle columns, and a very clean dataset that may be synthetic. The dashboard is an educational tool, not a medical diagnostic system.
