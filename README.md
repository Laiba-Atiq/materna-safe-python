# MaternaSafe – Maternal Health Risk Prediction (Python)

A **machine learning project** that predicts whether a pregnancy is **High** or **Low** risk from the patient's clinical measurements and medical history. It is written in **Python** and covers data analysis, data cleaning, visualisation, and comparing three classification models.

---

## 📌 Overview

The program loads a maternal health dataset, explores and cleans it, trains three classifiers, and uses the saved models to predict the risk level of a new patient.

The project demonstrates:

* Exploratory data analysis (EDA)
* Data cleaning and preprocessing
* Data visualisation
* Supervised classification with three different algorithms
* Model evaluation and comparison
* Saving models and reusing them for prediction

---

## Features

* **Data description**: dataset shape, data types, missing values, descriptive statistics and class distribution
* **Data cleaning**:

  * Missing medical values filled with the **median**
  * Missing or invalid binary values filled with the **mode**
  * Rows with a missing or invalid target label removed
  * Outliers detected with the **IQR method** and clipped
  * Data type conversion
* **Visualisations**: box plots, bar charts, scatter plots and a pair plot
* **Three models**:

  * Logistic Regression
  * Random Forest
  * XGBoost
* **Model evaluation**: confusion matrix, accuracy, precision, recall, F1 score and a classification report
* **Model interpretation**: feature coefficients (Logistic Regression) and feature importances (Random Forest, XGBoost)
* **Risk prediction** for a new patient, with the probability of each class

---

## Dataset

`Dataset.csv` contains **1,205 records** with 11 input features and 1 target column.

| Feature                | Type         | Description                          |
| ---------------------- | ------------ | ------------------------------------ |
| Age                    | Continuous   | Patient age in years                 |
| Systolic BP            | Continuous   | Systolic blood pressure (mmHg)       |
| Diastolic              | Continuous   | Diastolic blood pressure (mmHg)      |
| BS                     | Continuous   | Blood glucose level (mmol/L)         |
| Body Temp              | Continuous   | Body temperature (°F)                |
| BMI                    | Continuous   | Body Mass Index                      |
| Heart Rate             | Continuous   | Pulse rate (bpm)                     |
| Previous Complications | Binary (0/1) | History of obstetric complications   |
| Preexisting Diabetes   | Binary (0/1) | Type 1/2 diabetes before pregnancy   |
| Gestational Diabetes   | Binary (0/1) | Diabetes developed during pregnancy  |
| Mental Health          | Binary (0/1) | Presence of mental health conditions |
| **Risk Level**         | Target       | `High` or `Low`                      |

After cleaning, **1,187 records** remain.

---

## Results

All models use an 80/20 train-test split (`random_state=42`).

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 97.06%   |
| Random Forest       | 99.16%   |
| XGBoost             | 99.16%   |

---

## 🎬 Demo

### Class Distribution

![Class distribution of Risk Level](screenshots/class_distribution.png)

### Outliers Before Cleaning

![Box plots of medical features before outlier handling](screenshots/outliers_before_cleaning.png)

### Numerical Features (after cleaning)

![Box plots of numerical features](screenshots/numerical_features.png)

### Categorical Features

![Bar charts of binary features](screenshots/categorical_features.png)

### Relations Between Numerical Features

![Scatter plots of selected feature pairs](screenshots/feature_relations.png)

### Pair Plot

![Pair plot coloured by Risk Level](screenshots/pair_plot.png)

### Sample Output: Random Forest

```
----------------------------MODEL STATISTICS-----------------------------

Confusion Matrix:
                        Pred High   Pred Low
Actual High                    96          2
Actual Low                      0        140

Performance Metrics:
Metric                     High        Low
----------------------------------------------------
Accuracy                 99.16%
Precision               100.00%     98.59%
Recall                   97.96%    100.00%
F1 Score                 98.97%     99.29%

Feature Importances:
  Preexisting Diabetes       0.2184  (21.84%)
  BMI                        0.2103  (21.03%)
  BS                         0.1730  (17.30%)
  Heart Rate                 0.1498  (14.98%)
  Gestational Diabetes       0.0833  (8.33%)
  Mental Health              0.0640  (6.40%)
  Previous Complications     0.0364  (3.64%)
  Age                        0.0220  (2.20%)
  Diastolic                  0.0216  (2.16%)
  Systolic BP                0.0211  (2.11%)
  Body Temp                  0.0000  (0.00%)
```

### Sample Output: Example Prediction

```
Example Prediction:
Risk Level : High
P(High) : 96.6%
P(Low) : 3.4%
```

---

## Project Structure

```
materna-safe-python/
├── main.py                    # Entry point: runs the full pipeline
├── data_description.py        # Dataset overview and class distribution
├── cleaning.py                # Missing values, outliers, type conversion
├── visuals.py                 # Plots and charts
├── logistic_regression.py     # Logistic Regression training and prediction
├── random_forest.py           # Random Forest training and prediction
├── xgBoost.py                 # XGBoost training and prediction
├── Dataset.csv                # Maternal health dataset
├── requirements.txt           # Python dependencies
├── screenshots/               # Charts used in the README demo
└── *.pkl                      # Saved models and label encoders
```

---

## Development Environment

* Language: **Python 3**
* Libraries: **pandas**, **NumPy**, **scikit-learn**, **XGBoost**, **Matplotlib**, **Seaborn**

---

## ▶️ How to Run

1. Clone the repository:

```bash
git clone https://github.com/Laiba-Atiq/materna-safe-python.git
cd materna-safe-python
```

2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the program:

```bash
python main.py
```

The program prints each stage to the terminal and opens chart windows; close each window to continue. Running it retrains the models and overwrites the `.pkl` files.

To show all visualisations, uncomment `visualisation(df)` in `main.py`.

### Predicting for a new patient

Change the `example` dictionary in `main.py`, or call a model's `predictRisk` function directly:

```python
from random_forest import predictRisk

patient = {
    "Age": 22, "Systolic BP": 90, "Diastolic": 60, "BS": 9, "Body Temp": 100,
    "BMI": 18, "Previous Complications": 1, "Preexisting Diabetes": 1,
    "Gestational Diabetes": 0, "Mental Health": 1, "Heart Rate": 80,
}

print(predictRisk(patient))
# {'label': 'High', 'prob_high': ..., 'prob_low': ...}
```

---

## 📌 Notes

* This project is for **educational purposes only** and is not a substitute for professional medical advice.
* On Windows, if you see a `UnicodeEncodeError` when saving the output to a file, run `set PYTHONIOENCODING=utf-8` first.

---

## Authors

**Laiba Atiq**

* GitHub: [github](https://github.com/Laiba-Atiq)
* Email: [laibatiq@gmail.com](mailto:laibatiq@gmail.com)

**Mina Qayyum**

* GitHub: [github](https://github.com/minaqayyum)

**Shaheer Saikhani**
