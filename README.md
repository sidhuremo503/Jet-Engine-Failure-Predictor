<div align="center">

# ✈️ PREDICT FAILURE — *Before the Engine Breaks*

**Predictive Maintenance · Remaining Useful Life (RUL) Regression · NASA C-MAPSS**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Task-Regression-F59E0B?style=for-the-badge)](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)
[![Domain](https://img.shields.io/badge/Domain-Predictive_Maintenance-10B981?style=for-the-badge)](https://github.com/sidhuremo503/Jet-Engine-Failure-Predictor)

*Predicting how many flight cycles a turbofan jet engine has left using multivariate time-series sensor telemetry.*

</div>

---

## 💡 Why Build This?

Unplanned engine failure costs airlines millions in grounded fleets, emergency maintenance, and safety risks. On the flip side, replacing healthy parts too early wastes massive capital.

**The Challenge:** NASA simulated **200 turbofan jet engines** running from healthy operation until complete failure. Using readings from **14 informative sensors** (temperature, pressure, fan speed, etc.), this project predicts the exact **Remaining Useful Life (RUL)** of unseen engines so maintenance teams can intervene at the optimal moment.

---

## 📊 Executive Results (100 Unseen Engines)

| 🎯 Model Error (RMSE) | ✅ Within ±20 Cycles | 📉 Naive Baseline Error | 🚀 Error Reduction |
| :---: | :---: | :---: | :---: |
| **18.3 cycles** | **75%** | **43.1 cycles** | **~57.5% better than baseline** |

> *Replace the values above with your exact test-set metrics if they differ from the reference benchmark.*

---

## 🧮 Problem Formulation

Degradation in turbofan engines is negligible during early life and accelerates sharply near failure. To prevent the model from overfitting to flat, healthy early cycles, the target variable is modeled using a **piecewise linear RUL cap**:

$$\text{RUL} = \min(t_{\text{fail}} - t,\ 125)$$

- $t$ = current operational cycle  
- $t_{\text{fail}}$ = cycle at which the engine fails  
- **125** = upper cap representing healthy baseline operation before measurable degradation begins  

---

## 📈 Visual Diagnostics

<!-- Replace the image paths below with the actual paths to your saved plots in the repo -->
| Sensor Drift Before Failure | Prediction vs. Ground Truth (±20 Cycle Band) |
| :---: | :---: |
| ![Sensor Drift](assets/sensor_drift.png) | ![Prediction vs Truth](assets/prediction_vs_truth.png) |
| *Sensor 4 (LPT outlet temperature) remains stable early on, then drifts sharply upward in the final ~100 cycles.* | *Model predictions closely track true remaining cycles across 100 unseen test engines, with 75% falling inside the ±20 cycle tolerance band.* |

---

## ⚙️ Pipeline & Methodology

1. **Data Cleaning & Sensor Selection**
   - Removed constant / zero-variance sensors and operational settings that carry no degradation signal, retaining **14 informative sensors**.
2. **Feature Engineering**
   - Computed rolling statistics (moving averages, standard deviations) and lag/trend features to capture sensor drift over time.
   - Normalized sensor readings to align scales across temperature, pressure, and RPM channels.
3. **Modeling**
   - Trained and tuned `[Insert Your Model: e.g., XGBoost / LightGBM / Random Forest / LSTM]` against a naive "average RUL" baseline (**43.1 RMSE**).
4. **Evaluation**
   - Evaluated strictly on **100 unseen test engines** using **RMSE** and **±20 cycle accuracy** to reflect real-world maintenance scheduling tolerances.

---

## 🗂️ Project Structure

```text
Jet-Engine-Failure-Predictor/
├── data/                  # NASA C-MAPSS dataset (train/test/RUL files)
├── notebooks/             # Exploratory Data Analysis & model experimentation
├── src/                   # Data preprocessing, feature engineering & training scripts
├── assets/                # Evaluation plots (sensor drift, prediction vs truth)
├── requirements.txt       # Python dependencies
└── README.md
