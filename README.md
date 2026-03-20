## Weather Forecasting & Temperature Prediction (ETS/ARIMA + ML)

### Overview
This project analyzes a weather dataset (`weatherHistory.csv`) to model temperature over time and predict temperature categories using:
- Time-series forecasting (ETS and ARIMA)
- Supervised ML (Linear Regression for temperature prediction, KNN for high/low temperature classification)

### Goal
Predict daily temperature patterns using historical weather features and evaluate which modeling approach performs best using simple, portfolio-ready metrics.

### Dataset
`weatherHistory.csv` (Weather History dataset).
The notebook expects a dataset with at least these columns:
- `Formatted Date`
- `Temperature (C)`
- `Apparent Temperature (C)`
- `Humidity`
- `Wind Speed (km/h)`
- `Wind Bearing (degrees)`
- `Visibility (km)`
- `Pressure (millibars)`


### Tools / Libraries Used
- `pandas`, `numpy`, `matplotlib`
- `statsmodels` (`seasonal_decompose`, `ExponentialSmoothing`, `ARIMA`)
- `scikit-learn` (`train_test_split`, `StandardScaler`, `LinearRegression`, `KNeighborsClassifier`, `accuracy_score`, `mean_squared_error`, `mean_absolute_error`)

### Workflow (Notebook Steps)
1. Load the CSV and parse `Formatted Date` into a datetime index (sorted by time).
2. Clean/prepare data by selecting relevant numeric weather features.
3. Visualize the temperature time series and inspect trends/seasonality.
4. Build and evaluate forecasting models:
   - ETS (Exponential Smoothing)
   - ARIMA
5. Feature-engineer lag/rolling + calendar features for ML.
6. Train and evaluate:
   - Linear Regression (temperature prediction)
   - KNN (high vs low temperature classification with a small K sweep)
7. Add diagnostic plots (residual/error plots) to understand where models fail.

### Key Findings
- ETS outperforms ARIMA for temperature forecasting on the notebook’s evaluation split:
  - ETS: `MSE ≈ 29.81`, `MAE ≈ 4.64`
  - ARIMA: `MSE ≈ 304.95`, `MAE ≈ 15.45`
- Linear Regression achieves strong regression performance on the ML test set (`MSE ≈ 3.68`).
- KNN performs well for high/low temperature classification:
  - Best `K = 18`
  - Final accuracy: `≈ 0.948`
  - Misclassifications: `42 out of 803`

### How to Run
1. Download `weatherHistory.csv`.
2. Put the file somewhere on your computer (any location is fine).
3. Open `Weather Forecasting & Temperature Prediction.ipynb`.
4. Update the notebook’s CSV load line to point to your local file path (the notebook currently uses a hardcoded Windows path).
5. Run the notebook top-to-bottom.

### Suggested Portfolio Assets
Screenshots for GitHub (optional) that match the notebook include:
- Time series plot of daily temperature
- ETS vs ARIMA forecast comparison plot
- Residual/error plot(s)
- KNN classification performance (accuracy + best K)

