# Bank Customer Churn: Exploratory Data Analysis and Churn Prediction

An analysis of why a bank's credit-card customers close their cards, plus a model that flags customers at risk of churning.

| File | Contents |
|---|---|
| `Analysis.ipynb` | The full notebook: EDA, encoding, feature selection, resampling, model comparison and feature importance |
| `Data.csv` | The dataset the notebook reads (see [Data](#data)) |

## Results

**ExtraTreesClassifier trained on SMOTE-balanced data** was selected as the final model. On a held-out test set of 3,342 customers:

| Metric | Value |
|---|---|
| Test accuracy | **97.3%** |
| AUC | **≈ 0.98** |
| Churners caught (recall) | 598 of 649 (**92.1%**) |
| Flagged customers who really churned (precision) | **93.6%** |

**Main finding:** churn is driven by how customers use the card, not by who they are. Churners make fewer and smaller transactions, carry lower revolving balances, hold fewer products, cut their activity from Q1 to Q4, and are inactive and in contact with the bank more often. Age, gender, income, education, card type and tenure have almost no link with churn.

## Data

`Data.csv` contains 10,127 customers and 21 columns. **1,815 (17.9%) churned.** It is a modified version of the Kaggle [Credit Card Customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) dataset:

- The customer IDs, demographics and credit limits match the original.
- The behavioural columns and some churn labels differ.
- The two `Naive_Bayes_Classifier_…` columns are removed, because they are predictions of the target and would leak the answer.

| Group | Columns |
|---|---|
| Demographics | Age, gender, dependents, education, marital status, income band |
| Relationship | Card category, months on book, number of products |
| Engagement (12 months) | Months inactive, contacts with the bank |
| Credit | Credit limit, revolving balance, open-to-buy, utilisation ratio |
| Transactions (12 months) | Transaction amount and count, Q4/Q1 change in amount and count |

## Approach

1. **Data check:** no missing values. Columns are renamed to shorter names.
2. **EDA:** class balance (82:18), correlation heatmap, box plots and interactive plotly scatter plots comparing churners with existing customers.
3. **Encoding:** categorical columns are label-encoded.
4. **Feature selection:** `CLIENTNUM` (an ID) and `Avg_Open_To_Buy` are dropped. `Avg_Open_To_Buy` has a 0.997 correlation with credit limit and almost none with churn. That leaves 18 features (10% fewer).
5. **Train/test split:** 67% / 33% (6,785 / 3,342 customers).
6. **Resampling:** SMOTE and ADASYN are applied to the **training set only**. SMOTE raises churners from 17.2% to 50% of the training data, and the test set keeps only real customers.
7. **Models compared:** KNN, decision tree, random forest, gradient boosting, XGBoost, LightGBM and Extra Trees, each with SMOTE and with ADASYN.
8. **Feature importance:** permutation importance on the test set.

| Model (best run) | Sampling | Test accuracy |
|---|---|---|
| KNN (k = 1) | SMOTE | 86.5% |
| Decision tree | ADASYN | 94.3% |
| Gradient boosting (tuned) | ADASYN | 96.9% |
| XGBoost | ADASYN | 97.1% |
| Random forest | SMOTE | 97.2% |
| LightGBM | ADASYN | 97.2% |
| **Extra Trees** | **SMOTE** | **97.3%** |

The top predictors are revolving balance, transaction amount and transaction count, followed by the Q4/Q1 changes, contacts, number of products, inactivity and utilisation.

## Run it

```bash
pip install pandas numpy matplotlib seaborn plotly statsmodels scipy scikit-learn imbalanced-learn xgboost lightgbm jupyter
jupyter notebook Analysis.ipynb
```

Keep `Data.csv` in the same folder as the notebook. The tree models have no fixed random seed, so re-running gives slightly different numbers (about ±0.1 percentage point).

## Limitations

- The results come from a single train/test split. Random forest, XGBoost, LightGBM and Extra Trees are within 0.3 points of each other, so cross-validation could change the ranking.
- The notebook's "overall" metrics are computed on the full dataset, which includes training rows. The test-set figures above are the fair ones.
- Label encoding gives income, education and card category an arbitrary alphabetical order. One-hot encoding would avoid this.
- There are no dates or cost data, so the model can't be tied to a prediction window or a profit-based decision threshold.
