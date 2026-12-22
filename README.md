
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0B0D12&height=190&section=header&text=AIRCRAFT%20ENGINE%20FAILURE%20PREDICTION&fontSize=30&fontColor=F5C842&fontAlignY=38&desc=Predicting%20Remaining%20Useful%20Life%20Using%20Machine%20Learning&descSize=14&descColor=FFFFFF&descAlignY=65" width="100%"/>

<br/>

**NASA C-MAPSS · FD001 · PREDICTIVE MAINTENANCE · REGRESSION**

<br/>

<img src="https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/Dataset-NASA-CB2027?style=flat-square"/>
<img src="https://img.shields.io/badge/Problem-Regression-8A2BE2?style=flat-square"/>

</div>

---

# Aircraft Engine Failure Prediction

### Predicting how much useful life an aircraft engine has left before failure.

Aircraft engines operate under demanding conditions, and their components gradually degrade with usage. Detecting these degradation patterns early can help make maintenance decisions more informed.

In this project, I use historical sensor measurements from NASA's C-MAPSS turbofan engine dataset to build a machine learning model that estimates the **Remaining Useful Life (RUL)** of an engine.

Rather than predicting only whether an engine will fail, the model estimates the number of operating cycles remaining before failure.

The project explores data preprocessing, feature engineering, regression modelling and model evaluation using Linear Regression and Random Forest.

---

## 01. The Problem

Imagine an aircraft engine that has been operating for several hundred cycles.

Its sensors continuously record information such as temperature, pressure and other operating measurements. Over time, these measurements may show patterns associated with engine degradation.

The challenge is to understand these patterns and estimate how much operating life remains.

This project addresses the following question:

**Can we predict the remaining operating cycles of an aircraft engine using its sensor measurements?**

The prediction can potentially support:

- Better maintenance planning.
- Early identification of engine degradation.
- Reduction of unexpected equipment failures.
- More informed maintenance scheduling.

---

## 02. Understanding Remaining Useful Life (RUL)

Remaining Useful Life represents the number of operating cycles an engine has left before reaching failure.

For this project, RUL is calculated using:

\[
RUL = \min(125,\;t_{failure}-t)
\]

Where:

- \(t_{failure}\) represents the final operating cycle of an engine.
- \(t\) represents its current operating cycle.
- 125 is the maximum RUL value used in the project.

The target is capped at 125 cycles because early in an engine's life, the exact remaining lifetime is difficult to distinguish from sensor measurements.

**Example:**

If an engine has 80 cycles remaining, its RUL is 80. If it has 180 cycles remaining, its RUL is recorded as 125.

This makes the task a supervised machine learning regression problem.

---

## 03. Dataset

### NASA C-MAPSS Turbofan Engine Degradation Dataset

The project uses the FD001 subset of NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

The dataset contains simulated run-to-failure data from turbofan engines. Sensor measurements are collected over successive operating cycles, allowing the degradation behaviour of individual engines to be studied.

**Dataset source:**

[NASA Prognostics Center of Excellence – Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

### Dataset files

| File | Purpose |
|---|---|
| `train_FD001.txt` | Training engine measurements |
| `test_FD001.txt` | Test engine measurements |
| `RUL_FD001.txt` | Actual remaining useful life for test engines |

### Dataset overview

| Description | Value |
|---|---:|
| Training records | 20,631 |
| Test records | 13,096 |
| Training engines | 100 |
| Test engines | 100 |
| Total recorded columns | 26 |
| Operational settings | 3 |
| Sensor measurements | 21 |

The training dataset contains complete engine run-to-failure histories, while the test dataset contains partial operating histories.

---

## 04. Project Workflow

The complete implementation follows an end-to-end machine learning workflow.

```mermaid
flowchart TD
    A["NASA C-MAPSS Dataset"] --> B["Data Loading"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Data Preprocessing"]
    D --> E["RUL Target Calculation"]
    E --> F["Feature Selection"]
    F --> G["10-Cycle Rolling Mean"]
    G --> H["Model Training"]
    H --> I["Linear Regression"]
    H --> J["Random Forest"]
    I --> K["Validation and Comparison"]
    J --> K
    K --> L["Best Model Selection"]
    L --> M["Final Test Prediction"]
    M --> N["Evaluation and Model Saving"]
```

---

## 05. Data Exploration and Preprocessing

I started by loading the training, testing and RUL files using Pandas.

The training dataset contains 20,631 observations across 100 engines.

Before building the model, I examined the dataset to understand its structure and quality.

Some of the checks performed:

- Checked the dataset dimensions.
- Examined sensor measurements and operating settings.
- Checked for missing values.
- Analysed the operating lifetime of individual engines.

**Missing value check:** The training dataset contained zero missing values.

I also examined the distribution of engine operating lifetimes.

The observed engine lifetimes ranged from 128 to 362 operating cycles, with an average of approximately 206 cycles.

---

## 06. Feature Engineering

Raw sensor readings may not always provide enough information to understand how an engine is degrading.

To capture additional information from the sensor measurements, I introduced rolling averages.

### Feature selection

Initially, the dataset contained 24 operational and sensor features, excluding the engine ID and cycle number.

Features that remained constant throughout the training data were removed because they did not provide useful variation for the model.

After this process, **17 informative features** were selected.

### Rolling average

A 10-cycle rolling mean was calculated for each selected feature, separately for each engine.

This helps capture short-term trends in sensor measurements instead of relying only on individual readings.

The final model input combines:

1. Current operating cycle.
2. Current readings from 17 selected features.
3. 10-cycle rolling means of the same 17 features.

Therefore, the model uses 35 input columns.

---

## 07. Model Development

I experimented with two regression algorithms to understand which one could estimate engine RUL more effectively.

### Model 1: Linear Regression

Linear Regression was implemented as a baseline model.

It attempts to establish a linear relationship between sensor measurements and remaining useful life.

This provided a reference point for comparing more complex models.

### Model 2: Random Forest Regressor

Random Forest was implemented to capture more complex relationships between sensor measurements and engine degradation.

The model was configured with:

| Parameter | Value |
|---|---:|
| Number of estimators | 100 |
| Minimum samples per leaf | 5 |
| Random state | 42 |
| Parallel processing | Enabled |

### Validation strategy

I used `GroupShuffleSplit` with an 80:20 split.

The grouping variable was `engine_id`.

This ensures that observations from the same engine are not distributed between the training and validation sets.

It is important because different observations from the same engine are related to its degradation history.

---

## 08. Model Evaluation and Results

Both models were evaluated using three standard regression metrics.

- **MAE:** Measures the average absolute difference between actual and predicted RUL.
- **RMSE:** Penalizes larger prediction errors more heavily.
- **R²:** Measures how much variation in the target is explained by the model.

### Validation results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 14.14 | 17.61 | 0.822 |
| **Random Forest** | **10.18** | **15.63** | **0.860** |

Random Forest achieved better validation performance across all three metrics.

Based on the lowest validation RMSE, Random Forest was selected for the final test evaluation.

### Final test results

The selected model was retrained using the complete training dataset and evaluated on the last observed cycle of each of the 100 test engines.

| Metric | Final Result |
|---|---:|
| Mean Absolute Error | 14.878 cycles |
| Root Mean Squared Error | 20.466 cycles |
| R² Score | 0.739 |

The final test results show that the model can capture useful relationships between sensor measurements and remaining engine life, although prediction errors remain for some engines.

---

## 09. Actual vs Predicted RUL

One of the important parts of this project was examining how closely the predicted remaining useful life matches the actual RUL values.

The following graph compares the actual and predicted RUL across the 100 test engines.

<div align="center">

<img src="results/rul_prediction.png" width="100%" alt="Actual versus Predicted Remaining Useful Life for 100 test engines"/>

**Figure 1. Comparison of actual and predicted remaining useful life across test engines.**

</div>

### Observations

- The model captures several variations in remaining useful life across the test engines.
- Predictions follow some of the changes in actual RUL values.
- Noticeable differences occur for certain engines.
- The graph highlights that predicting remaining useful life from sensor data is a challenging regression task.

The visualization, together with the evaluation metrics, provides a better understanding of the model's predictive performance.

---

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Development and experimentation |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Scikit-learn | Regression models and evaluation |
| Joblib | Saving the trained model |

---

## 11. Project Structure

```text
Jet-Engine-Failure-Predictor/
│
├── data/
│   └── raw/
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
│
├── notebooks/
│   └── engine_rul.ipynb
│
├── results/
│   ├── rul_prediction.png
│   └── validation_scores.csv
│
├── models/
│   └── rul_model.joblib
│
├── requirements.txt
│
└── README.md
```

---

## 12. How to Run the Project

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor.git
```

### Step 2: Navigate to the project directory

```bash
cd Jet-Engine-Failure-Predictor
```

### Step 3: Install the dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Execute the notebook

Open the notebook inside the `notebooks/` directory and execute the cells in sequence.

Make sure the three NASA dataset files are available inside `data/raw/` before running the notebook.

---

## 13. Model Saving

After completing the final evaluation, the trained Random Forest model was saved using Joblib.

```python
import joblib

joblib.dump(best, ROOT / "models" / "rul_model.joblib")
```

The validation results were also exported as a CSV file for future reference.

```python
results.to_csv(ROOT / "results" / "validation_scores.csv")
```

This allows the trained estimator and evaluation results to be reused without repeating the complete training process.

Note: The saved estimator expects the same feature engineering and column ordering used during training when making new predictions.

---

## 14. Limitations and Future Work

Although the current model produces useful predictions, there are several opportunities to improve the project.

### Current limitations

- The experiments are limited to the FD001 dataset.
- The dataset contains simulated engine measurements rather than live operational aircraft data.
- The final test RMSE is higher than the validation RMSE.
- The current implementation uses Random Forest and Linear Regression without exploring more advanced temporal models.

### Future improvements

**1. Advanced Machine Learning**

Experiment with XGBoost and other ensemble methods to investigate whether prediction performance can be improved.

**2. Deep Learning**

Explore LSTM networks to learn degradation patterns from sequential sensor measurements.

**3. Feature Importance**

Investigate which sensors contribute most to the final RUL predictions.

**4. Dataset Expansion**

Extend the experiments to other NASA C-MAPSS subsets, including FD002, FD003 and FD004.

**5. Interactive Dashboard**

Develop an engine health monitoring dashboard to visualize sensor trends and predicted remaining useful life.

**6. Model Explainability**

Use explainable AI methods to better understand why the model produces particular predictions.

---

## 15. Key Takeaways

This project gave me practical experience in applying machine learning to an engineering problem.

Some of the important concepts I worked with include:

- Understanding and exploring real-world-style sensor datasets.
- Creating target variables for regression problems.
- Performing feature selection and feature engineering.
- Applying rolling averages to time-series sensor measurements.
- Training and comparing different regression algorithms.
- Using group-based validation to avoid engine-level data leakage.
- Evaluating models using MAE, RMSE and R².
- Saving trained models and experimental results.

The main takeaway was understanding how raw sensor measurements can be transformed into useful information about the remaining operating life of an engineering system.

---

<div align="center">

### From Sensor Data to Predictive Maintenance

**Aircraft Engine Failure Prediction | NASA C-MAPSS FD001**

<br/>

Built using Python, Data Analysis and Machine Learning.

<br/>

[View Source Code on GitHub](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)

</div>
