# Health Insurance Cost Prediction (Smoker)

Predicting yearly medical insurance charges from personal and lifestyle factors with Python and machine learning.

Midterm project for ITE211(A) Evening, The University of Cambodia. Presented on 17 December 2026.

## Overview

Insurance companies must price each customer fairly. This project uses a regression workflow to answer two questions:

1. Which personal factors influence insurance charges the most?
2. Can we predict the yearly charge for a new customer?

## Dataset

Medical Cost Personal Dataset (Kaggle), 1,338 rows and 7 columns. One duplicate row was removed, leaving 1,337 customers. There are no missing values.

| Column | Description |
|---|---|
| age | Age of the customer |
| sex | Male or female |
| bmi | Body Mass Index |
| children | Number of children covered |
| smoker | Smoker: yes or no |
| region | Region in the US |
| charges | Yearly insurance cost in USD (target) |

## Method

1. **Explore and clean:** check missing values and duplicates, plot the distribution of charges, compare smokers and non-smokers.
2. **Encode:** convert `smoker` and `sex` to 0/1 and one-hot encode `region`.
3. **Simple linear regression:** fit each factor alone against `charges` and compare R².
4. **Machine learning:** split the data 80% training and 20% testing, then compare Linear Regression, Random Forest and Gradient Boosting.
5. **Evaluate:** R², MAE and RMSE on the held-out 20%.
6. **Predict:** a `predict_cost` function estimates the charge for new customers.

## Results

**R² of each factor on its own (simple linear regression)**

| Factor | R² |
|---|---|
| smoker | 0.620 |
| age | 0.089 |
| bmi | 0.039 |
| children | 0.005 |
| sex | 0.003 |

**Model comparison on the test set**

| Model | R² | MAE (USD) | RMSE (USD) |
|---|---|---|---|
| Gradient Boosting | 0.903 | 2,484 | 4,231 |
| Random Forest | 0.898 | 2,465 | 4,326 |
| Linear Regression | 0.807 | 4,177 | 5,956 |

**Example predictions (Gradient Boosting)**

| Customer | Predicted yearly charge |
|---|---|
| Age 25, non-smoker, BMI 22, no children | about $3,627 |
| Same customer as a smoker | about $15,693 |
| Age 50, smoker, BMI 33, 1 child | about $41,833 |

**Key findings**

- Smoking is by far the strongest factor. Smokers pay about $32,050 on average and non-smokers about $8,441, roughly 3.8 times more.
- Combining all factors raises R² from 0.62 (smoking alone) to about 0.90.
- Tree-based models beat Linear Regression because they capture interactions, such as a smoker with a high BMI.

## Run it yourself

Requires Python 3.9 or newer.

```bash
git clone https://github.com/<your-username>/insurance-cost-prediction.git
cd insurance-cost-prediction

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `Health_Insurance_Cost_Prediction.ipynb` in VS Code or Jupyter, select the `.venv` kernel and run all cells. Keep `insurance.csv` in the same folder as the notebook. Exact numbers can differ slightly between library versions.

## Repository contents

```
.
├── Health_Insurance_Cost_Prediction.ipynb   # full analysis and model code
├── insurance.csv                            # dataset
├── requirements.txt
└── README.md
```

## Limitations

- The data comes from the US and has only 1,337 customers.
- It has no medical history, diagnoses or claims, so the model estimates cost from basic risk factors and not from illness. Smoking likely acts as a signal of health risk.
- Results come from a single train/test split. Cross-validation would give a more reliable estimate.

## Future work

- Add medical history, past claims and occupation.
- Tune the models with cross-validation.
- Build a small web app for entering a customer and seeing the predicted cost.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter, VS Code.

## Authors

Simleng and Vatta. Lecturer: Dr. Long Pakrigna

## Data source

Medical Cost Personal Dataset, available on [Kaggle](https://www.kaggle.com/). Check the dataset page for its license before reusing it.
