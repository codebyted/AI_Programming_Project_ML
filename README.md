# AI_Programming_Project_ML: Gold Price Analysis and Forecasting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/codebyted/AI_Programming_Project_ML/blob/main/ML_Gold_Price_Predictor.ipynb)

The notebook [`ML_Gold_Price_Predictor.ipynb`](ML_Gold_Price_Predictor.ipynb) analyses daily gold prices and tests a simple trading rule:

1. **Price history:** plots the closing price over time.
2. **Seasonal decomposition:** splits the price into trend, seasonal and residual parts (multiplicative, period of 365 rows).
3. **ARIMA forecast:** fits ARIMA(5, 1, 0) on the first 80% of days, forecasts the last 20%, and prints the RMSE.
4. **Moving averages:** adds the 50-day and 200-day simple moving averages.
5. **Crossover strategy:** holds gold while the 50-day average is above the 200-day average and stays out otherwise. It compares the cumulative return with buy and hold, and prints the total return and the annualised Sharpe ratio (252 trading days).
6. **Sentiment (disabled):** the merge with market sentiment is commented out until a dataset with a `Price Sentiment` column is added.

## Data

`gold.csv` is not included. Use any CSV of daily gold prices with at least a `Date` and a `Close` column, and save it as `gold.csv` next to the notebook. In Colab, upload it with the **Files** panel. Seasonal decomposition needs at least two years of rows.

## Run

- **Colab:** click the badge above, upload `gold.csv`, then **Runtime → Run all**.
- **Locally:**

  ```bash
  pip install -r requirements.txt jupyter
  jupyter notebook ML_Gold_Price_Predictor.ipynb
  ```

## Reading the results

- The ARIMA model forecasts the whole test period in one go, so the forecast quickly levels off. The RMSE describes that long-range forecast, not day-ahead accuracy.
- Strategy returns ignore trading costs and taxes. It is an exercise, not investment advice.

## Tests

```bash
pip install -r requirements.txt pytest
pytest
```

The tests run the notebook's code on synthetic prices and check the strategy calculations.
