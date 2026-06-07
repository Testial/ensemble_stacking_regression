# Ensemble Regression with Uncertainty Analysis

This project focuses on building a robust regression pipeline with an ensemble approach. The main idea is to combine several complementary machine learning models, compare their out-of-fold performance, and then train a meta-model on top of their predictions to improve final quality. The notebook also includes a residual analysis step to get a practical view of prediction uncertainty.

## Project Overview

The project uses 5-fold `KFold` cross-validation to generate out-of-fold predictions for the base models, which helps reduce leakage and gives a more reliable estimate of generalization quality.

The ensemble includes five base regressors:

- `RandomForestRegressor`
- `XGBRegressor`
- `LGBMRegressor`
- `CatBoostRegressor`
- `SVR`

This combination was chosen to mix tree-based models with a kernel-based method, making the ensemble more diverse and less dependent on a single learning bias. For the meta-layer, the project uses `CatBoostRegressor` to learn how to combine the base-model outputs into a stronger final prediction.

## Key Technical Decisions

A major part of the pipeline is categorical feature handling. For all models except CatBoost, categorical variables are encoded with `CatBoostEncoder`, which is fit only on the training fold and then applied to validation and test data. This keeps the preprocessing consistent and avoids information leakage across folds.

`SVR` required a separate preprocessing branch: the encoded features are standardized with `StandardScaler`, and missing values are imputed using a small `DecisionTreeRegressor`. This makes the feature space better suited for an RBF-kernel SVM.

The final stacking stage uses the out-of-fold predictions of the base models as training features for the meta-model. After that, the same base models are refit on the full training data to produce test-time meta-features. This design keeps the stacking process clean and makes the final score directly comparable to the individual base models.

## Uncertainty Analysis

In addition to prediction quality, the project looks at residual distributions with KDE plots. This helps visualize whether errors are concentrated, symmetric, or heavy-tailed. In this case, there is a weak epistemic uncertainty and visible heavy tails, which suggests that some of the remaining error may come from noisy data or aleatoric uncertainty rather than model instability alone.

## Tech Stack

`pandas`, `numpy`, `scikit-learn`, `catboost`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`.

## Summary

This project demonstrates a practical regression pipeline built around model diversity, fold-based validation, stacking, and error analysis. It is a good example of how classical ML tools can be combined into a structured solution with strong emphasis on preprocessing, validation, and interpretation.
