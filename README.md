# Online Shoppers Purchase Prediction

An end-to-end machine learning project on `12,205` deduplicated online shopping sessions (`84.37%` non-purchase, `15.63%` purchase) from the **Online Shoppers Purchasing Intention** dataset. Using `log1p` transformation, `74` one-hot encoded features, and 5-fold cross-validation, nine classifiers are benchmarked to predict purchase intention (`Revenue`), alongside nine regression techniques predicting session `PageValues`.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `online_shoppers_predictor.ipynb` | Main notebook covering data cleaning, EDA, 9 classifiers, and 9 regression models (Parts A–G) |
| `online_shoppers_intention.csv` | Raw dataset (`12,330` rows × `18` columns, `0` missing values, `125` duplicate rows) |

---

## Workflow Summary

1. **Data Cleaning & Feature Engineering (Part A):**
   - Removed `125` exact duplicate rows (`12,330` → `12,205` sessions).
   - Applied `np.log1p()` to right-skewed continuous features (`Administrative_Duration`, `Informational_Duration`, `ProductRelated_Duration`, `PageValues`).
   - Analyzed IQR outliers on the `10` continuous/count features.
   - One-hot encoded `VisitorType` and converted `Weekend` and `Revenue` booleans to `0`/`1`.

2. **Exploratory Data Analysis & Preparation (Part B):**
   - Class distribution: `10,297` No Purchase (`84.37%`) vs. `1,908` Purchase (`15.63%`).
   - Strongest linear correlations with `Revenue`: `PageValues` (`0.6343`), `ExitRates` (`-0.2043`), `ProductRelated_Duration` (`0.1962`), `Administrative_Duration` (`0.1632`), `ProductRelated` (`0.1560`), and `BounceRates` (`-0.1451`).
   - One-hot encoded `Month`, `OperatingSystems`, `Browser`, `Region`, and `TrafficType` (`74` features total) and performed a stratified 80/20 split (`9,764` train / `2,441` test, `RANDOM_STATE = 42`).

3. **Classification Models (`Revenue`) (Parts C & D):**
   - Evaluated using Accuracy, Precision, Recall, **F1-score** (primary metric due to class imbalance), Balanced Accuracy, and ROC-AUC.
   - SVM uses a curated 9-column subset (`PageValues`, `ExitRates`, `BounceRates`, `ProductRelated`, `ProductRelated_Duration`, `Administrative`, `Month`, `TrafficType`, `VisitorType_Returning_Visitor`) with `StandardScaler` + `OneHotEncoder`.

4. **Secondary Regression Models (`PageValues`) (Parts E & F):**
   - Predicts raw `PageValues` from `9` numeric behavioral features (`Revenue` excluded) using from-scratch and `scikit-learn` implementations, evaluated via MAE, RMSE, and R².

---

## Results

### Classification (`Revenue` — Test Set, `n = 2,441`)

| Model | Accuracy | Precision | Recall | F1 | Balanced Accuracy | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | 0.8812 | 0.5885 | 0.8010 | **0.6785** | 0.8486 | 0.9259 |
| **Random Forest** | 0.8816 | 0.5924 | 0.7801 | 0.6734 | 0.8403 | **0.9295** |
| **Logistic Regression** | 0.8697 | 0.5578 | 0.8089 | 0.6603 | 0.8450 | 0.9247 |
| **ID3-style (Entropy)** | 0.8492 | 0.5109 | 0.8586 | 0.6406 | **0.8531** | 0.9255 |
| **CART (Gini)** | 0.8341 | 0.4832 | 0.8665 | 0.6204 | 0.8473 | 0.9265 |
| **KNN (`K=11`)** | **0.8947** | **0.7163** | 0.5419 | 0.6170 | 0.7510 | 0.9066 |
| **Multinomial NB** | 0.8509 | 0.5165 | 0.7356 | 0.6069 | 0.8039 | 0.8931 |
| **Bernoulli NB** | 0.8574 | 0.5366 | 0.6518 | 0.5887 | 0.7737 | 0.8832 |
| **Gaussian NB** | 0.3736 | 0.1954 | **0.9634** | 0.3249 | 0.6138 | 0.8159 |

### Regression (`PageValues` — Test Set, `n = 2,441`)

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **Lasso (`alpha=0.01`)** | 8.8854 | **16.7223** | **0.0399** |
| **Ridge (From Scratch)** | 8.8878 | 16.7234 | 0.0398 |
| **Ridge (`sklearn`)** | 8.8878 | 16.7234 | 0.0398 |
| **Multiple Linear Regression** | 8.8880 | 16.7235 | 0.0398 |
| **Gradient Descent (From Scratch)** | 9.0530 | 17.0681 | -0.0002 |
| **Simple Linear Regression** | 9.0530 | 17.0681 | -0.0002 |
| **Normal Equation (From Scratch)** | 9.0530 | 17.0681 | -0.0002 |
| **Polynomial Regression (`degree=2`)** | 9.0228 | 17.2981 | -0.0274 |
| **SVR (RBF)** | **5.4072** | 17.6474 | -0.0693 |

---

## Getting Started

### Tech Stack
- Python 3.10+
- `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `ipython`

### Running Locally
1. Clone the repository and open `online_shoppers_predictor.ipynb`.
2. Ensure `online_shoppers_intention.csv` is in the same working directory as the notebook.
3. Install dependencies and run all cells:
   ```bash
   pip install pandas numpy matplotlib scikit-learn ipython jupyter
   ```

### Running in Google Colab
Upload `online_shoppers_predictor.ipynb` to Colab and upload `online_shoppers_intention.csv` to the Colab session storage (`/content/`) before executing the cells.
