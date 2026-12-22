
<!-- ====================================================== -->
<!-- PROJECT BANNER -->
<!-- ====================================================== -->

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0D0D0D&height=180&section=header&text=PREDICT%20ENGINE%20FAILURE&fontSize=38&fontColor=FFD52A&fontAlignY=42&desc=BEFORE%20IT%20HAPPENS%20%7C%20PREDICTIVE%20MAINTENANCE&descSize=15&descColor=FFFFFF&descAlignY=68" width="100%"/>

<br/>

### ✈️ AI-POWERED PREDICTIVE MAINTENANCE

**Predicting the Remaining Useful Life (RUL) of Aircraft Turbofan Engines Using Machine Learning**

<br/>

<img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Machine%20Learning-Regression-orange?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Dataset-NASA-red?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge"/>

</div>

---

## 01. THE PROBLEM

### What if we could predict an engine failure before it happens?

Aircraft engines operate under extreme conditions. Over time, continuous operation causes components to degrade, increasing the risk of unexpected failures.

Traditional maintenance approaches often rely on fixed inspection schedules or react to problems after they occur.

**But what if we could use sensor data to estimate how many operating cycles an engine has left before failure?**

This project explores that possibility using Machine Learning.

Instead of simply identifying whether an engine is healthy or failing, the model estimates its **Remaining Useful Life (RUL)** — the number of operational cycles remaining before the engine reaches failure.

### Why does this matter?

- Reduce unexpected engine failures.
- Support data-driven maintenance planning.
- Improve aircraft operational reliability.
- Avoid unnecessary maintenance through better predictions.

---

## 02. PROJECT OVERVIEW

| Component | Description |
|---|---|
| Domain | Predictive Maintenance |
| Problem Type | Regression |
| Industry | Aviation / Aerospace |
| Dataset | NASA C-MAPSS |
| Subset | FD001 |
| Target Variable | Remaining Useful Life (RUL) |
| Models | Linear Regression, Random Forest |
| Best Model | Random Forest Regressor |

### The prediction objective

The target variable represents the number of operating cycles remaining before engine failure.

The RUL values are capped at 125 cycles:

\[
RUL = \min(125,\;t_{failure}-t)
\]

Where:

- \(t_{failure}\) = cycle at which the engine fails.
- \(t\) = current operating cycle.
- 125 = maximum RUL value considered.

---

## 03. DATASET

### NASA C-MAPSS Turbofan Engine Degradation Dataset

This project uses the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

The dataset contains simulated turbofan engine run-to-failure data, including operational settings and sensor measurements collected over successive operating cycles.

**Dataset source:**

[NASA Prognostics Center of Excellence – Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

**Selected dataset:** FD001

The dataset is used to study engine degradation patterns and build a regression model capable of estimating remaining useful life.

---

## 04. PROJECT WORKFLOW

The project follows an end-to-end machine learning workflow.

```text
        NASA C-MAPSS DATASET
                 |
                 v
        DATA LOADING
                 |
                 v
       DATA EXPLORATION
                 |
                 v
      DATA PREPROCESSING
                 |
                 v
       FEATURE ENGINEERING
                 |
                 v
       MODEL DEVELOPMENT
                 |
          +------+------+
          |             |
          v             v
    LINEAR REGRESSION  RANDOM FOREST
          |             |
          +------+------+
                 |
                 v
        MODEL EVALUATION
                 |
                 v
       FINAL RUL PREDICTION
```

### Step 1 – Data Exploration

- Loaded NASA engine sensor data.
- Explored operational cycles and sensor measurements.
- Studied sensor behaviour over engine operating life.

### Step 2 – Feature Engineering

- Created Remaining Useful Life (RUL) target values.
- Applied a maximum RUL cap of 125 cycles.
- Generated 10-cycle rolling averages for sensor readings.
- Selected useful sensor features based on their variability.

### Step 3 – Model Development

Two regression algorithms were implemented and compared:

**1. Linear Regression**

Used as a baseline model to establish an initial prediction benchmark.

**2. Random Forest Regressor**

Used to capture more complex relationships between sensor measurements and engine degradation.

### Step 4 – Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

---

## 05. MODEL PERFORMANCE

### Validation Results

The models were compared using engines held out from the training data.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 14.14 | 17.61 | 0.822 |
| **Random Forest** | **10.18** | **15.63** | **0.860** |

### Final Test Results

The selected Random Forest model was evaluated on 100 test engines.

| Metric | Test Performance |
|---|---:|
| MAE | 14.88 cycles |
| RMSE | 20.47 cycles |
| R² Score | 0.739 |

### Key Observations

- Random Forest outperformed Linear Regression on all three validation metrics.
- The validation R² score reached 0.860.
- The final test evaluation produced an R² score of 0.739.
- The final test RMSE was 20.47 cycles.

**Important:** Validation and final test results are reported separately because they represent different evaluation stages.

---

## 06. TECHNOLOGY STACK

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Model development and experimentation |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning algorithms |
| Matplotlib | Data visualization |

---

## 07. PROJECT STRUCTURE

```text
Jet-Engine-Failure-Predictor/
│
├── data/
│   └── raw/
│
├── notebooks/
│   └── engine_rul.ipynb
│
├── results/
│
├── requirements.txt
│
└── README.md
```

---

## 08. HOW TO RUN THIS PROJECT

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Git

### Step 1 – Clone the repository

```bash
git clone https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor.git
```

### Step 2 – Navigate to the project

```bash
cd Jet-Engine-Failure-Predictor
```

### Step 3 – Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5 – Run the notebook

Open:

`notebooks/engine_rul.ipynb`

Select **Run All Cells** to execute the complete workflow.

---

## 09. KEY LEARNINGS

Through this project, I explored:

- Working with real-world time-series sensor data.
- Data preprocessing and feature engineering.
- Creating target variables for regression problems.
- Applying rolling averages to sensor measurements.
- Comparing baseline and ensemble machine learning models.
- Evaluating regression models using multiple performance metrics.
- Understanding predictive maintenance applications in aerospace engineering.

---

## 10. FUTURE IMPROVEMENTS

Some potential directions for extending this project:

- Experiment with XGBoost and other ensemble algorithms.
- Explore LSTM-based models for sequential sensor data.
- Extend experiments to other NASA C-MAPSS subsets.
- Investigate feature importance and explainable AI techniques.
- Develop an interactive engine health monitoring dashboard.
- Explore real-time Remaining Useful Life prediction.

---

## 11. ACKNOWLEDGEMENT

Dataset provided by NASA's Prognostics Center of Excellence (PCoE).

**Dataset:** C-MAPSS Turbofan Engine Degradation Simulation.

---

<div align="center">

## BUILT WITH PYTHON & MACHINE LEARNING

**Turning sensor data into predictive insights.**

<br/>

If you find this project interesting, consider giving the repository a ⭐.

[![GitHub](https://img.shields.io/badge/GitHub-View%20Repository-181717?style=for-the-badge&logo=github)](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)

</div>
