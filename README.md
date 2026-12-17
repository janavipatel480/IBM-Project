# Student Performance Prediction System Using Machine Learning

A complete end-to-end Python & Machine Learning web application built with **Scikit-learn** and **Streamlit** to predict a student's final exam score out of 100 from academic and lifestyle factors, classify their performance category, and provide actionable improvement suggestions.

---

## Dataset Notice

This project uses the provided `student_performance_sample_dataset.csv` (located in `data/student_performance_sample_dataset.csv`), containing **500 sample student records** across 10 columns. It is a sample dataset for academic demonstration—not real-world institutional student records.

### Columns
- **Predictor Features (7):**
  - `study_hours_per_day`
  - `attendance_percentage`
  - `previous_exam_marks`
  - `assignment_completion_percentage`
  - `sleep_hours_per_day`
  - `class_participation_level` (1–5 scale)
  - `extracurricular_hours_per_week`
- **Target Variable:**
  - `final_exam_score`
- **Excluded Columns (Data Leakage Prevention):**
  - `student_id` (unique identifier)
  - `performance_category` (derived directly from `final_exam_score`)

---

## Project Structure

```text
Student_Performance_Prediction/
├── app.py                     # Streamlit interactive web dashboard
├── train_model.py             # Preprocessing, model training, evaluation & selection
├── requirements.txt           # Python package dependencies
├── README.md                  # Documentation and Windows setup guide
├── data/
│   └── student_performance_sample_dataset.csv
├── models/
│   ├── best_student_performance_model.joblib
│   └── model_comparison_metrics.json
└── utils/
    ├── __init__.py
    ├── preprocessing.py       # Data loading, cleaning, leakage checks, category mapping
    ├── recommendations.py     # Personalized improvement advice generator
    └── visualizations.py      # Matplotlib & Seaborn charts
```

---

## Machine Learning Pipeline

1. **Data Cleaning:** Removes duplicate records, coerces numeric types, checks valid bounds, and applies median imputation inside Scikit-learn `Pipeline` objects.
2. **Leakage Prevention:** Strictly excludes `student_id` and `performance_category` before splitting into 80% training and 20% testing sets (`random_state=42`).
3. **Models Compared:**
   - **Linear Regression** (with `StandardScaler`)
   - **Random Forest Regressor** (`n_estimators=200`, `min_samples_leaf=2`)
4. **Evaluation & Selection:** Compares models on the held-out 20% test set using **MAE, MSE, RMSE, and R²**, selects the model with the lowest test RMSE, and saves it via **Joblib** (`models/best_student_performance_model.joblib`).

---

## How to Run on Windows (PowerShell)

1. Open PowerShell in the project folder:
   ```powershell
   cd "c:\Users\VISHV PATEL\Downloads\Student_Performance_Prediction"
   ```

2. Create and activate a virtual environment (if not already created):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `.\.venv\Scripts\python.exe` directly instead of `Activate.ps1`.)*

3. Install dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Train, evaluate, and save the best ML model:
   ```powershell
   .\.venv\Scripts\python.exe train_model.py
   ```

5. Launch the Streamlit dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

6. Open the local URL printed in the terminal (usually `http://localhost:8501`) in your browser.
