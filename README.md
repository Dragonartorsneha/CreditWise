# CreditWise
Built an end-to-end supervised ML pipeline using KNN, Logistic Regression and Naive Bayes tp predict loan approval. Implemented Binray classification along with EDA, feature engineering &amp; model evaluation (Precision,Recall,F1)) 
##  Overview

| Item | Details |
|------|---------|
| Task | Binary classification (`Loan_Approved`: Yes / No) |
| Dataset | `loan_approval_data.csv` (~1,000 applicants, 20 columns) |
| Split | 80% train / 20% test (`random_state=42`) |
| Models | Logistic Regression, KNN, Gaussian Naive Bayes |
| Best model | Gaussian Naive Bayes (after feature engineering) |

## Dataset Features

- **Applicant info:** Age, Gender, Marital_Status, Dependents, Education_Level, Employment_Status, Employer_Category
- **Financial:** Applicant_Income, Coapplicant_Income, Credit_Score, Existing_Loans, DTI_Ratio, Savings, Collateral_Value
- **Loan details:** Loan_Amount, Loan_Term, Loan_Purpose, Property_Area
- **Target:** Loan_Approved

> `Applicant_ID` is dropped before modeling since it has no predictive value.

## Pipeline

1. **Load & split:** drop rows with a missing target, then split before any preprocessing to avoid data leakage.
2. **Missing values:** mean imputation for numerical columns, most-frequent for categorical (fit on train only).
3. **EDA:** class balance, gender and education counts, income distributions, boxplots vs. approval, credit score histogram.
4. **Encoding:** `LabelEncoder` for `Education_Level` and the target, `OneHotEncoder` (`drop="first"`) for the other categoricals.
5. **Correlation analysis:** `Credit_Score` is the strongest correlate with approval (~0.46), followed by `Applicant_Income` (~0.13).
6. **Scaling:** `StandardScaler` fit on train, applied to test.
7. **Modeling:** precision, recall, F1, accuracy and confusion matrix for each model.
8. **Feature engineering:** added `DTI_Ratio_sq` and `Credit_Score_sq`, then retrained.

## Results

**Baseline**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Logistic Regression | 0.895 | 0.873 | 0.787 | 0.828 |
| KNN (k=5) | 0.789 | 0.733 | 0.541 | 0.623 |
| Naive Bayes | 0.884 | 0.898 | 0.721 | 0.800 |

**After feature engineering**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Logistic Regression | 0.905 | 0.864 | 0.836 | 0.850 |
| KNN (k=5) | 0.842 | 0.804 | 0.672 | 0.732 |
| **Naive Bayes** | **0.947** | **0.905** | **0.934** | **0.919** |

Adding squared `DTI_Ratio` and `Credit_Score` improved every model, with Naive Bayes gaining the most.

## Tech Stack

Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · Jupyter Notebook

## Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-username>/credit-wise.git
cd credit-wise

# Install dependencies
pip install pandas numpy seaborn matplotlib scikit-learn jupyter

# Option 1: run the notebook
jupyter notebook credit_wise.ipynb

# Option 2: run the script
python train.py --data loan_approval_data.csv
```

## Project Structure

```
credit-wise/
├── credit_wise.ipynb        # Notebook with EDA and modeling
├── train.py                 # Script version of the pipeline
├── loan_approval_data.csv   # Dataset
└── README.md
```

## 🔮 Future Improvements

- [ ] Cross-validation and hyperparameter tuning
- [ ] Tree-based models (Random Forest, XGBoost)
- [ ] Handle class imbalance (class weights / SMOTE)
- [ ] Wrap preprocessing in a scikit-learn `Pipeline`
- [ ] Check fairness across demographic features such as gender
