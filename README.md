[🇹🇷 Türkçe için tıklayın](README.tr.md)

# House Price Prediction: LightGBM + Ridge Blend

Regression pipeline for the Kaggle competition [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames, Iowa housing data): data cleaning, feature engineering, a LightGBM model and a Ridge model, blended into one submission.

Group project of three students for the Data Mining course (Bitlis Eren University, spring 2025). Python, scikit-learn, LightGBM, run in Google Colab.

## Pipeline

All steps are in [`house_price_prediction.ipynb`](house_price_prediction.ipynb):

1. **Outliers**: rows with `GrLivArea > 4000` and a low sale price, plus Id 1299 and Id 524, are removed (1,460 → 1,458 training rows)
2. **Target**: `SalePrice` is transformed with `log1p`
3. **Missing values**: categorical "no feature" columns filled with `None`, area / count columns with 0, some categorical columns with the mode, `LotFrontage` with the neighborhood median
4. **Feature engineering**: `TotalSF`, `TotalBath`, `TotalPorchSF`, age features (`HouseAge`, `RemodAge`, `GarageAge`), binary flags (`HasPool`, `HasGarage`, `HasFireplace`, ...), and interaction features such as `OverallQual × TotalSF`
5. **Skewness**: numeric features with |skew| > 0.5 are transformed with `log1p`
6. **Encoding and scaling**: one-hot encoding (316 features), `RobustScaler`
7. **Models**: `LGBMRegressor` (`num_leaves=20`, `learning_rate=0.01`, `n_estimators=5000`, plus regularization) and `Ridge(alpha=15)` in a pipeline with `RobustScaler`
8. **Blend**: simple 50 / 50 average of the two predictions in log space, converted back with `expm1` and written to `submission_tuned_blended.csv`

## Results

5-fold cross-validation on the log-transformed target (RMSE on the log scale, which is the competition metric RMSLE):

| Model | CV RMSLE (mean ± std) |
|---|---|
| LightGBM | 0.11603 ± 0.00536 |
| Ridge | 0.11502 ± 0.00690 |

Kaggle public leaderboard: the project report states **0.12026** for the blended submission (about rank 290 at the time). It was submitted from a teammate's Kaggle account, and leaderboard ranks change over time.

![LightGBM feature importance](images/feature_importance.png)

The plot shows LightGBM split-count importance on the scaled data (top 30 features).

### Notes and limitations

- In cross-validation, Ridge was slightly better than LightGBM. The blend weights (50 / 50) were not tuned.
- Hyperparameters were set by hand. The notebook imports `GridSearchCV` and `LassoCV` but does not use them, so there was no systematic hyperparameter search.
- The CV helper passes `KFold(...).get_n_splits(...)` to `cross_val_score`, which is just the integer 5. scikit-learn therefore used 5 contiguous folds without shuffling, and the `shuffle=True, random_state=42` setting has no effect.
- Skewness is computed on the combined train + test features, and the public leaderboard covers only part of the test data, so the leaderboard score is an estimate.
- Split-count importance favors continuous features. `OverallQual` is one-hot encoded, so it does not appear as a single bar.

## Data

The competition data (`train.csv`, `test.csv`, `sample_submission.csv`) is **not included**. Download it from the competition page (a Kaggle account is required). The notebook reads the files from `/content/sample_data/` (Google Colab). To run it elsewhere, change those three paths at the top of the notebook.

The saved notebook outputs have the verbose LightGBM warning logs removed. The code itself is unchanged.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## AI usage

AI assistants were used to help write this documentation.

## Authors

Group project by three students. Repository owner: Şeydanur Kurbetoğlu, Computer Engineering graduate, Bitlis Eren University.
