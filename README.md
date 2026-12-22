# Aircraft Engine Failure Prediction

Predicts the Remaining Useful Life (RUL) of turbofan engines using NASA's C-MAPSS dataset (FD001).

## How to run
1. `pip install -r requirements.txt`
2. Put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/raw/`
3. `jupyter notebook`, open `notebooks/engine_rul.ipynb`, then Run All

## Results
  {'MAE': 14.878, 'RMSE': 20.466, 'R2': 0.739}.

![RUL prediction](results/rul_prediction.png)
