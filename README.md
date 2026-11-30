# House Price Prediction — Machine Learning

An AI-assisted educational portfolio project exploring supervised regression, data preprocessing, and model evaluation in Python. All property records are synthetic; this is not a real-estate valuation tool or an original university submission.

## Objective

Predict a synthetic property price from five features: floor area, number of rooms, building age, distance from the city center, and property condition.

## Workflow

1. Generate 5,000 reproducible synthetic records (seed 42).
2. Split the dataset into 4,000 training and 1,000 held-out test records.
3. Fit preprocessing on the training data only using a scikit-learn pipeline: scale numeric columns and one-hot encode the condition.
4. Train a mean baseline, linear regression, and random forest with fixed hyperparameters.
5. Compare MAE, RMSE and R² on the same held-out test set.

## Results

| Model | MAE (EUR) | RMSE (EUR) | R² |
|---|---:|---:|---:|
| Mean baseline | 143,068 | 167,003 | -0.0038 |
| Linear regression | 20,775 | 26,410 | 0.9749 |
| Random forest | 22,986 | 28,674 | 0.9704 |

Linear regression achieves the lowest test MAE in this experiment. This is unsurprising given the largely additive synthetic data-generating process. The result does not establish that either model performs well on real house prices. No hyperparameter search or external validation was performed.

MAE measures average absolute prediction error in euros. RMSE gives larger errors more weight. R² compares squared prediction errors to the variance of the observed targets.

### Model comparison
![Test MAE for three models](model_comparison.png)

### Actual versus predicted (random forest)
![Predicted prices against actual prices](predictions.png)

### Residual distribution (random forest)
![Test residuals](residuals.png)

## Run locally

Requires Python 3 and the packages listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python generate_data.py
python train.py
python -m unittest -v
```

Both unit tests passed in the preparation environment. Results were generated using scikit-learn 1.8.0. Small numerical differences may occur with different library versions.

## Files

- `generate_data.py`: reproducible synthetic dataset generator
- `housing.csv`: synthetic dataset
- `train.py`: train/test split, preprocessing, model training, evaluation and plots
- `test_project.py`: data and model tests
- `metrics.csv`: held-out evaluation results
- `model_comparison.png`, `predictions.png`, `residuals.png`: evaluation charts
- `requirements.txt`: dependencies

## Limitations and learning goals

This project uses synthetic labels created from a known mathematical formula, plus random noise. High R² is not evidence of real-world predictive accuracy. A next step would be to use properly licensed real data, cross-validation, and an independent external test set. Reproduce the results and understand each step before discussing the project in an interview.
