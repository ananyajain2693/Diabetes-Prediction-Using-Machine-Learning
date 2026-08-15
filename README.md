# Diabetes-Prediction-Using-Machine-Learning
An end-to-end machine learning project for predicting diabetes using patient health and demographic features. The project compares multiple classification algorithms, performs data preprocessing and scaling, evaluates models using accuracy and ROC-AUC, and identifies the strongest-performing model.
# 🩺 Diabetes Prediction Using Machine Learning

An end-to-end machine learning project for predicting diabetes using patient health and demographic features. The project compares multiple classification algorithms, performs data preprocessing and scaling, evaluates models using accuracy and ROC-AUC, and identifies the strongest-performing model.

> **Project Type:** Supervised Machine Learning · Binary Classification · Healthcare Analytics

---

## 📌 Project Overview

Diabetes is a major health condition that can be identified using a combination of demographic, clinical, and physiological measurements.

This project develops and evaluates several machine learning classification models to predict whether a patient is likely to have diabetes.

The workflow includes:

* Exploratory Data Analysis (EDA)
* Data preprocessing
* Missing-value inspection
* Outlier analysis using the IQR method
* Feature scaling using `RobustScaler`
* Train/test splitting
* Multiple machine learning algorithms
* Hyperparameter tuning
* Confusion matrix and classification reports
* ROC curve and AUC evaluation
* Model comparison
* Model serialization

---

## 🎯 Objective

The main objective is to build a reliable binary classification model that predicts the diabetes outcome from patient-related features.

### Target Variable

`Outcome`

* `0` → Non-diabetic
* `1` → Diabetic

### Input Features

| Feature                    | Description                        |
| -------------------------- | ---------------------------------- |
| `Pregnancies`              | Number of pregnancies              |
| `Glucose`                  | Plasma glucose concentration       |
| `BloodPressure`            | Diastolic blood pressure           |
| `SkinThickness`            | Triceps skin fold thickness        |
| `Insulin`                  | Serum insulin level                |
| `BMI`                      | Body Mass Index                    |
| `DiabetesPedigreeFunction` | Diabetes hereditary risk indicator |
| `Age`                      | Patient age                        |

---

## 🧠 Machine Learning Models

Seven classification algorithms were evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest
6. Gradient Boosting
7. XGBoost

Hyperparameter search was also applied to selected models, including SVM, Decision Tree, and Gradient Boosting.

---

## ⚙️ Machine Learning Pipeline

```text
Raw Diabetes Dataset
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Data Cleaning & Preprocessing
        │
        ▼
Outlier Analysis / IQR
        │
        ▼
Feature Scaling
   RobustScaler
        │
        ▼
Train / Test Split
        │
        ▼
Model Training
        │
        ├── Logistic Regression
        ├── KNN
        ├── SVM
        ├── Decision Tree
        ├── Random Forest
        ├── Gradient Boosting
        └── XGBoost
        │
        ▼
Model Evaluation
        │
        ├── Accuracy
        ├── Confusion Matrix
        ├── Precision
        ├── Recall
        ├── F1-Score
        └── ROC-AUC
        │
        ▼
Model Comparison
        │
        ▼
Best Model Selection
```

---

## 📊 Model Performance

The notebook's test-set results produced the following comparison:

| Model                |   Accuracy |
| -------------------- | ---------: |
| 🥇 Gradient Boosting | **91.45%** |
| 🥈 SVM               | **90.79%** |
| Logistic Regression  |     89.47% |
| Decision Tree        |     89.47% |
| Random Forest        |     89.47% |
| KNN                  |     88.16% |
| XGBoost              |     88.16% |

### Best Model

**Gradient Boosting Classifier**

* Test Accuracy: **91.45%**
* Test Precision: approximately **91%**
* Test Recall: approximately **91%**
* Test F1-score: approximately **91%**
* ROC-AUC shown in the evaluation: approximately **0.91**

The ROC analysis also shows strong discrimination across the evaluated models.

---

## 📈 ROC Curve

The project compares the ROC curves of all seven models.

The reported ROC areas are approximately:

| Model               |  ROC-AUC |
| ------------------- | -------: |
| Logistic Regression |     0.89 |
| Decision Tree       |     0.83 |
| SVM                 |     0.90 |
| KNN                 |     0.87 |
| XGBoost             |     0.87 |
| Random Forest       |     0.90 |
| Gradient Boosting   | **0.91** |

![ROC Curve](roc_diabetes.jpeg)

---

## 📊 Performance Comparison

![Model Performance](PE_diabetes.jpeg)

The performance evaluation demonstrates that Gradient Boosting achieved the highest test accuracy among the evaluated models.

---

## 📦 Project Structure

A clean GitHub version of the project can use the following structure:

```text
diabetes-prediction-ml/
│
├── data/
│   └── diabetes.csv
│
├── notebooks/
│   └── Advance Project Diabetes Prediction Using ML.ipynb
│
├── models/
│   └── diabetes_model.pkl
│
├── images/
│   ├── roc_diabetes.jpeg
│   ├── PE_diabetes.jpeg
│   └── IQR.jpeg
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Data Analysis

* NumPy
* Pandas

### Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn
* XGBoost

### Evaluation

* Accuracy Score
* Confusion Matrix
* Classification Report
* ROC Curve
* ROC-AUC

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-prediction-ml.git
cd diabetes-prediction-ml
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Option 1 — Jupyter Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open:

```text
notebooks/Advance Project Diabetes Prediction Using ML.ipynb
```

Run the notebook cells sequentially.

### Option 2 — Python Pipeline

After the project is refactored into the `src/` structure:

```bash
python src/train.py
```

Then use the trained model for prediction:

```bash
python src/predict.py
```

---

## 🔬 Preprocessing

The project performs exploratory analysis and preprocessing before model training.

Feature scaling is performed using:

```python
from sklearn.preprocessing import RobustScaler

transformer = RobustScaler().fit(X)
X = transformer.transform(X)
```

Robust scaling is useful when features contain extreme values because it uses statistics based on the median and interquartile range.

---

## 📐 Outlier Detection

The project also investigates outliers using the **Interquartile Range (IQR)** method.

The standard approach is:

```text
IQR = Q3 - Q1

Lower Bound = Q1 - 1.5 × IQR

Upper Bound = Q3 + 1.5 × IQR
```

![IQR Method](IQR.jpeg)

---

## 🧪 Model Evaluation

The models are evaluated using several complementary metrics.

### Accuracy

Measures the overall percentage of correct predictions.

### Precision

Measures how many predicted diabetic cases were actually diabetic.

### Recall

Measures how many actual diabetic cases were correctly identified.

### F1-Score

Provides a balance between precision and recall.

### ROC-AUC

Measures the model's ability to distinguish between the two classes across different classification thresholds.

For a healthcare prediction problem, accuracy alone should not be treated as the only performance criterion. Recall, precision, F1-score, and ROC-AUC should also be considered.

---

## 🏆 Results & Key Findings

The experiments indicate that:

* **Gradient Boosting** produced the highest test accuracy at **91.45%**.
* **SVM** was the second strongest model with approximately **90.79%** accuracy.
* Gradient Boosting also achieved the strongest ROC-AUC shown in the project, approximately **0.91**.
* The evaluated models generally achieved ROC-AUC values substantially above the random-classifier baseline.
* Ensemble methods and SVM performed particularly well on this dataset.

---

## ⚠️ Important Note

This project is intended for **educational and research purposes**.

The model should **not** be used as a standalone medical diagnostic system. Clinical decisions require validated medical models, appropriate patient data, clinical expertise, and regulatory validation.

---

## 🔧 Recommended Improvements

Future versions of this project can be improved by adding:

* Cross-validation-based performance reporting
* ROC-AUC calculated directly from predicted probabilities
* Precision-Recall curves
* Feature importance analysis
* SHAP explainability
* Calibration curves
* Class imbalance analysis
* Automated preprocessing pipelines
* Experiment tracking
* Streamlit web application
* Docker deployment
* Unit tests
* CI/CD with GitHub Actions
* Model versioning
* Reproducible random seeds

---

## 🐛 Model Serialization Note

The original notebook contains a model-saving step that appears to serialize the accuracy value rather than the trained Gradient Boosting model.

Instead of saving:

```python
model = gbc_acc
pickle.dump(model, open("diabetes.pkl", "wb"))
```

the trained model should be serialized as:

```python
import pickle

with open("diabetes_model.pkl", "wb") as file:
    pickle.dump(gbc, file)
```

Then it can be loaded for prediction with:

```python
with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

prediction = model.predict(X_new)
```

This distinction is important if the GitHub repository is intended to support actual inference rather than only demonstrate model training.

---

## 📚 Project Workflow Summary

```text
EDA
 ↓
Data Preprocessing
 ↓
IQR / Outlier Analysis
 ↓
Robust Scaling
 ↓
Train/Test Split
 ↓
Train 7 ML Models
 ↓
Hyperparameter Tuning
 ↓
Evaluate Models
 ↓
ROC-AUC Analysis
 ↓
Compare Performance
 ↓
Select Gradient Boosting
 ↓
Save Trained Model
 ↓
Future Deployment
```

---

## 👨‍💻 Author

**Ananya Paiya**

Machine Learning | Data Science | Python

If you found this project useful, consider giving the repository a ⭐.

---
