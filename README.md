# Jet Engine Failure Predictor

Predicts the Remaining Useful Life (RUL) of turbofan engines using machine learning and NASA's C-MAPSS dataset (FD001).

## What it does
- Explores engine sensor data
- Builds features from sensor readings and their 10-cycle rolling averages
- Compares Linear Regression and Random Forest
- Predicts how many cycles each test engine has left

## Results

Validation (engines held out from training):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 14.14 | 17.61 | 0.822 |
| Random Forest | 10.18 | 15.63 | 0.860 |

Final test (Random Forest, 100 test engines):

| MAE | RMSE | R² |
|---|---|---|
| 14.88 | 20.47 | 0.739 |

RUL is capped at 125 cycles.

![Actual vs predicted RUL](results/rul_prediction.png)

## How to run
1. `pip install -r requirements.txt`
2. Open `notebooks/engine_rul.ipynb`
3. Choose Run All Cells

## Tools
Python, Jupyter Notebook, pandas, NumPy, scikit-learn, Matplotlib

## Dataset
NASA C-MAPSS Turbofan Engine Degradation Simulation
