# 🧑‍💼 Employee Attrition Prediction

An AI-powered HR analytics app that predicts whether an employee is **likely to leave the company**, based on demographic, job, and satisfaction data — built with **Scikit-learn / SVM** and an interactive **Streamlit** interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Model-SVM-informational)

🔗 **Live App:** [Live App](https://employee-attrition-prediction-177.streamlit.app/)

---

## 📌 Overview

This project walks through a complete machine learning workflow — data cleaning, exploratory data analysis, handling class imbalance, model comparison, and hyperparameter tuning — to predict employee attrition using the **IBM HR Analytics Employee Attrition** dataset. The final tuned model is served through a Streamlit app for real-time, interactive predictions with actionable HR recommendations.

---

## ✨ Features

- Interactive multi-section form to enter an employee's full profile (personal, job, education, compensation, tenure, satisfaction)
- Real-time attrition risk prediction with probability gauge
- Department-wise attrition rate visualization
- Auto-generated retention suggestions based on risk factors (overtime, satisfaction, promotion gap, salary)
- Clean, dark-themed, responsive UI built entirely in Streamlit
- Dedicated **Home**, **About**, and **Predict Attrition** tabs

---

## 🗂️ Dataset

The model is trained on `HR-Employee-Attrition.csv` (IBM HR Analytics dataset), containing **1,470 employee records** across **35 columns**, including:

| Category     | Example Columns                                                                                               |
| ------------ | ------------------------------------------------------------------------------------------------------------- |
| Personal     | `Age`, `Gender`, `MaritalStatus`, `DistanceFromHome`                                                          |
| Job          | `Department`, `JobRole`, `JobLevel`, `BusinessTravel`, `OverTime`                                             |
| Education    | `Education`, `EducationField`                                                                                 |
| Compensation | `MonthlyIncome`, `DailyRate`, `HourlyRate`, `MonthlyRate`, `PercentSalaryHike`, `StockOptionLevel`            |
| Tenure       | `TotalWorkingYears`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`                        |
| Satisfaction | `JobSatisfaction`, `EnvironmentSatisfaction`, `WorkLifeBalance`, `JobInvolvement`, `RelationshipSatisfaction` |
| **Target**   | `Attrition` (Yes / No)                                                                                        |

The dataset is imbalanced — only **237 out of 1,470** employees (~16%) left the company — which directly shaped the modeling approach below.

---

## 🧠 Model Development

Full experimentation is documented in [`Employee-Attrition-Prediction.ipynb`](Employee-Attrition-Prediction.ipynb), covering:

1. Data cleaning & exploratory data analysis
2. Preprocessing — `StandardScaler` for numeric features, `OneHotEncoder` for categorical features (via `ColumnTransformer`)
3. Baseline comparison across 6 algorithms (Logistic Regression, Decision Tree, Random Forest, XGBoost, Gradient Boosting, SVM)
4. Testing **three imbalance-handling strategies**: no handling, SMOTE oversampling, and class-weight balancing
5. Hyperparameter tuning of the best model with `GridSearchCV` (5-fold, scoring = F1)
6. Exporting the final tuned pipeline with `joblib`

### Imbalance-Handling Strategy Comparison

| Method                     | Best Model          | Accuracy  | Precision | Recall    | F1 Score  | ROC-AUC   |
| -------------------------- | ------------------- | --------- | --------- | --------- | --------- | --------- |
| Without Imbalance Handling | Logistic Regression | 0.864     | 0.643     | 0.340     | 0.444     | 0.809     |
| SMOTE                      | Logistic Regression | 0.782     | 0.394     | 0.660     | 0.492     | 0.786     |
| **Class Weight (final)**   | **SVM**             | **0.820** | **0.452** | **0.596** | **0.514** | **0.789** |

Class-weight balancing gave the best trade-off between Recall and Precision, so **SVM with `class_weight="balanced"`** was carried forward for tuning.

### Final Model (after GridSearchCV tuning)

```python
SVC(C=1, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=42)
```

| Metric                      | Score |
| --------------------------- | ----- |
| Accuracy                    | 0.820 |
| Precision                   | 0.452 |
| Recall                      | 0.596 |
| F1 Score                    | 0.514 |
| ROC-AUC                     | 0.794 |
| Cross-Val ROC-AUC (10-fold) | 0.812 |

> Since the dataset is imbalanced, **Recall and F1-score were prioritized over raw Accuracy** when selecting the final model — catching at-risk employees matters more than overall accuracy in this use case.

The full preprocessing + model pipeline (`ColumnTransformer` → `SVC`) is bundled into a single `imbalanced-learn` `Pipeline` object and saved as `employee_attrition_model.pkl`.

---

## 🖥️ App Preview

The app takes a full employee profile — personal details, job info, education, compensation, tenure, and satisfaction scores — across an organized multi-section form, and returns:

- Attrition risk verdict (**High Risk** / **Low Risk**) with probability
- A visual probability gauge
- Personalized retention recommendations

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas / NumPy** — data handling
- **Scikit-learn** — preprocessing, SVM model, GridSearchCV
- **Imbalanced-learn** — SMOTE & pipeline construction
- **XGBoost** — evaluated during model comparison
- **Matplotlib / Seaborn** — exploratory analysis (notebook)
- **Plotly** — interactive charts in the app
- **Streamlit** — web app framework

---

## 📁 Project Structure

```
Employee-Attrition-Prediction/
│
├── frontend.py                            # Streamlit web app
├── employee_attrition_model.pkl           # Trained & tuned SVM pipeline
├── HR-Employee-Attrition.csv              # Dataset
├── Employee-Attrition-Prediction.ipynb    # Full ML notebook (EDA + training)
├── requirements.txt                       # Project dependencies
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/usamazaheer166/Employee-Attrition-Prediction.git
cd Employee-Attrition-Prediction
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run frontend.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo (with `frontend.py`, `employee_attrition_model.pkl`, `HR-Employee-Attrition.csv`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → select this repository and branch.
4. Set **Main file path** to `frontend.py`.
5. Click **Deploy** — Streamlit Cloud will install everything from `requirements.txt` automatically.
6. Once live, copy your app's URL and paste it into the **Live App** link at the top of this README.

---

## 📊 Retraining the Model

To retrain the model on new or updated data, open and run [`Employee-Attrition-Prediction.ipynb`](Employee-Attrition-Prediction.ipynb) end to end. It will regenerate `employee_attrition_model.pkl`, which `frontend.py` loads automatically.

---

## 🔮 Future Improvements

- Add SHAP-based feature importance explanations in the app
- Batch prediction support via CSV upload
- Threshold tuning control for Precision/Recall trade-off in the UI
- Model monitoring / drift tracking for production use

---

## 🙋 Author

**Zaheer Ul Islam Usama**

- GitHub: [@usamazaheer166](https://github.com/usamazaheer166)
- LinkedIn: [@usamazaheer166](https://www.linkedin.com/in/usamazaheer166/)

If you found this project useful, consider giving it a ⭐ on GitHub!
