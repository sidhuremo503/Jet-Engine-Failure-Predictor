
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=0B0D12&height=190&section=header&text=JET%20ENGINE%20FAILURE%20PREDICTOR&fontSize=32&fontColor=F5C842&fontAlignY=40&desc=Predicting%20Engine%20Health%20Before%20Failure&descSize=16&descColor=FFFFFF&descAlignY=65" width="100%"/>

### Machine Learning | Predictive Maintenance | Aerospace

**Can we estimate when an aircraft engine will fail using its sensor data?**

This project uses machine learning to estimate the Remaining Useful Life (RUL) of aircraft turbofan engines using NASA's C-MAPSS degradation dataset.

<br/>

[Dataset](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [Source Code](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)

</div>

---

# 1. The Problem

An aircraft engine does not usually fail without showing signs of degradation.

As an engine operates, its internal components gradually wear down. Changes in temperature, pressure and other operating conditions can provide useful information about its health.

Airlines need to understand not only whether an engine is currently functioning, but also how much useful operating life it has left.

This is where predictive maintenance becomes important.

**The objective of this project is to predict the Remaining Useful Life (RUL) of a turbofan engine using its historical sensor measurements.**

In simple terms:

> Given the sensor readings of an engine at its current operating cycle, can a machine learning model estimate how many more cycles it can operate before failure?

# 2. Understanding the Problem

This is a supervised regression problem.

Instead of predicting a category such as healthy or unhealthy, the model predicts a numerical value representing the remaining operating cycles.

The target variable is calculated as:

\[
RUL = \min(125,\;t_{failure}-t)
\]

Where:

- \(t_{failure}\): Final operating cycle before failure.
- \(t\): Current operating cycle.
- \(125\): Maximum RUL value used in this project.

For example, if an engine has 80 operating cycles remaining, its target RUL is 80.

If it has more than 125 cycles remaining, the target is capped at 125.

# 3. Dataset

### NASA C-MAPSS Turbofan Engine Degradation Dataset

The project uses the FD001 subset of NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

The dataset contains simulated run-to-failure records of turbofan engines.

Each engine is monitored over multiple operating cycles, with sensor measurements recorded throughout its operating life.

**Dataset source:**

[NASA Prognostics Center of Excellence – Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

The dataset provides the foundation for studying how engine measurements change as degradation progresses.

# 4. Approach and Methodology

I divided the project into several stages, starting with understanding the sensor data and ending with evaluating the predictions.

```mermaid
flowchart TD
    A["NASA C-MAPSS Dataset"] --> B["Data Exploration"]
    B --> C["Data Preprocessing"]
    C --> D["RUL Target Calculation"]
    D --> E["Feature Engineering"]
    E --> F["Model Training"]
    F --> G["Linear Regression"]
    F --> H["Random Forest"]
    G --> I["Model Evaluation"]
    H --> I
    I --> J["RUL Prediction"]
```

### Stage 1 – Data Exploration

The first step was to understand the structure of the dataset.

I explored the operating cycles and sensor measurements to understand how the recorded values behave across different stages of engine operation.

### Stage 2 – Data Preprocessing

The dataset was prepared for machine learning.

The Remaining Useful Life target was calculated using the final operating cycle of each engine, with a maximum target value of 125 cycles.

### Stage 3 – Feature Engineering

Raw sensor readings do not always clearly represent the underlying degradation pattern.

To capture additional information, I generated 10-cycle rolling averages of sensor measurements.

I also examined sensor variability and selected useful sensor features for model development.

### Stage 4 – Model Development

I experimented with two regression algorithms.

**Linear Regression**

I used Linear Regression as a baseline model to establish an initial level of predictive performance.

**Random Forest Regressor**

I then implemented Random Forest to model more complex relationships between sensor measurements and remaining engine life.

The performance of both models was compared using the same validation evaluation.

### Stage 5 – Evaluation

The models were evaluated using three regression metrics:

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- R² – Coefficient of Determination

# 5. Results and Model Performance

The validation results show that Random Forest performed better than Linear Regression across all three evaluation metrics.

### Validation Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 14.14 | 17.61 | 0.822 |
| **Random Forest** | **10.18** | **15.63** | **0.860** |

### Final Test Performance

The selected Random Forest model was evaluated on 100 test engines.

| Evaluation Metric | Result |
|---|---:|
| MAE | 14.88 cycles |
| RMSE | 20.47 cycles |
| R² Score | 0.739 |

### What do these numbers tell us?

**MAE – 14.88 cycles**

On average, the absolute difference between the predicted and actual RUL values was approximately 14.88 cycles.

**RMSE – 20.47 cycles**

RMSE gives greater weight to larger prediction errors. It helps understand how significantly incorrect predictions affect the overall model performance.

**R² – 0.739**

The model achieved an R² score of 0.739 on the final test evaluation, indicating that it explains a substantial portion of the variation in the target values.

### My observation

Random Forest provided better validation performance than the Linear Regression baseline.

However, the final test performance was lower than the validation performance. This is an important observation because a model should be evaluated on unseen data rather than judged only by its training or validation results.

# 6. Technology Stack

| Technology | Application |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Experimentation and development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Model development and evaluation |
| Matplotlib | Data visualization |

# 7. Repository Structure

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

# 8. Running the Project

You can reproduce the project on your local machine using the following steps.

### Clone the repository

```bash
git clone https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor.git
```

### Move into the project directory

```bash
cd Jet-Engine-Failure-Predictor
```

### Install the required libraries

```bash
pip install -r requirements.txt
```

### Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the following notebook:

`notebooks/engine_rul.ipynb`

Run all cells to explore the data, perform feature engineering, train the models and evaluate their performance.

# 9. Limitations

There are a few important limitations to consider:

- The experiments are based on simulated NASA C-MAPSS data rather than live aircraft engine measurements.
- The current implementation focuses on the FD001 subset.
- The model's performance on other operating conditions and datasets has not yet been established.
- The predictions are estimates and should not be treated as direct evidence that an aircraft engine is safe to operate.

# 10. Future Improvements

There are several directions in which this project can be extended:

1. **Advanced Models:** Experiment with XGBoost and other ensemble learning methods.
2. **Deep Learning:** Explore LSTM networks to learn temporal patterns from sequential sensor measurements.
3. **Feature Analysis:** Investigate which sensors contribute most to RUL predictions.
4. **Dataset Expansion:** Evaluate the approach on FD002, FD003 and FD004.
5. **Visualization:** Develop an interactive dashboard to monitor engine health and predicted RUL.
6. **Model Interpretability:** Use explainable AI techniques to understand the factors influencing predictions.

# 11. What I Learned

Working on this project helped me understand how machine learning can be applied to an engineering problem.

Some of the key concepts I worked with include:

- Exploring and understanding sensor-based datasets.
- Preparing data for supervised learning.
- Creating meaningful features from time-series measurements.
- Understanding regression algorithms.
- Comparing baseline and ensemble models.
- Evaluating predictions using multiple regression metrics.
- Understanding the practical challenges of predictive maintenance.

The most interesting part was moving beyond simply training a model and understanding how sensor measurements can be translated into useful predictions about equipment health.

---

<div align="center">

### Built as a Machine Learning Project

**From sensor measurements to remaining useful life predictions.**

[View Repository](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)

</div>
