# Machine Learning Practice

Hands-on machine learning projects focused on understanding and applying the end-to-end machine learning lifecycle.

This repository is a practical learning space: the goal is not just to train a model, but to understand how raw data moves through exploration, feature engineering, preprocessing, model development, evaluation, and prediction.

## Project: Heavy Equipment Selling Price Prediction

### Problem Statement

Can we estimate the selling price of heavy equipment from its characteristics, specifications, operational information, and transaction details?

This project treats the task as a **supervised regression problem**. Historical records contain the features and known selling prices used to train a model. The trained model is then used to predict prices for a separate, previously unseen test dataset.

### The Machine Learning Lifecycle

The notebook is organized around the main stages of an end-to-end machine learning workflow:

1. **Data collection and loading** – Load the training, test, and sample-submission CSV files from this repository.
2. **Data understanding and preparation** – Inspect dataset dimensions and identify the target and available input features.
3. **Feature engineering** – Derive useful information such as transaction year/month/quarter, equipment age, age buckets, operational-hour indicators, and structured values extracted from equipment specifications.
4. **Data preprocessing** – Handle missing numerical and categorical values, encode selected categorical features, and apply scaling where appropriate.
5. **Train/validation splitting** – Keep a portion of the labelled data aside to evaluate predictions on records not used to fit the model.
6. **Model development** – Use a configurable model factory to select a regression algorithm.
7. **Model training** – Fit the selected model using the prepared training data.
8. **Model evaluation** – Measure validation performance with MAE, RMSE, and R².
9. **Prediction and output** – Predict selling prices for the test records and create a CSV file in the expected submission format.

The workflow is modular so that different algorithms can be explored without rewriting the complete pipeline.

### Dataset

The notebook expects these files under `data/`:

| File | Purpose |
|---|---|
| `train.csv` | Labelled historical records, including `TargetValue`, the selling-price target. |
| `test.csv` | Unlabelled records for which selling prices must be predicted. |
| `sample_submission.csv` | Template defining the expected prediction-output structure. |

The notebook's recorded dataset dimensions are:

- Training data: **138,701 rows × 50 columns**
- Test data: **15,000 rows × 49 columns**
- Sample submission: **15,000 rows × 2 columns**

### Algorithms

The notebook's model factory supports the following regression algorithms:

- **Linear Regression** – A baseline model that estimates a linear relationship between features and the target.
- **Random Forest Regressor** – An ensemble of decision trees whose predictions are combined.
- **XGBoost Regressor** – A gradient-boosted decision-tree implementation.
- **CatBoost Regressor** – A gradient-boosting algorithm with native support for categorical features.
- **LightGBM Regressor** – A gradient-boosting framework designed for efficient tree-based learning.

The active execution cell currently selects **LightGBM**. The presence of multiple supported algorithms does not mean that every model has been trained and compared in the current notebook run; change the model setting and run the notebook to experiment with another algorithm.

### Evaluation Metrics

The validation workflow reports:

- **MAE (Mean Absolute Error):** The average absolute difference between actual and predicted target values.
- **RMSE (Root Mean Squared Error):** The square root of the average squared prediction error; larger errors have a stronger influence.
- **R² (Coefficient of Determination):** Indicates how much of the variation in the target is explained by the model.

The notebook can apply `log1p()` to the target during training. When that option is enabled, the current MAE and RMSE are calculated on the **log-transformed target scale**, not directly in the original selling-price currency. The submission-generation step applies `expm1()` to convert predictions back to the original scale.

A recorded LightGBM run in the notebook reports:

| Metric | Recorded value |
|---|---:|
| MAE (log-transformed target scale) | 0.1420 |
| RMSE (log-transformed target scale) | 0.1992 |
| R² | 0.9115 |

These values describe the saved notebook execution and may change when the data, features, configuration, or library versions change.

## Repository Structure

```text
machine-learning-practice/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── heavy_equipment_selling_price_prediction.ipynb
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/asishsathyaseelan/machine-learning-practice.git
cd machine-learning-practice
```

### 2. Install dependencies

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the notebook

Open `heavy_equipment_selling_price_prediction.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.

The notebook loads the CSV files directly from the GitHub repository's `main/data/` directory, so the configured GitHub raw URLs must remain valid.

## Configuration

The notebook uses a central `CONFIG` dictionary to control the workflow. The model is selected in the execution section:

```python
CONFIG["model"] = "lightgbm"
```

Supported values:

```text
linear
random_forest
xgboost
catboost
lightgbm
```

The notebook also configures target transformation, scaling, random state, validation split, and model-specific hyperparameters.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Category Encoders
- XGBoost
- CatBoost
- LightGBM
- Google Colab / Jupyter Notebook

## Learning Focus

This project is part of an ongoing effort to build practical understanding of machine learning concepts through implementation and experimentation.

The emphasis is on understanding **why each stage exists, how it affects the next stage, and how to evaluate the final result**—not simply running an algorithm and reporting a score.

## Disclaimer

This is a learning and experimentation project. Model predictions are estimates based on historical data and should not be treated as professional equipment valuations or financial advice.
