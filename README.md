# Adult Income Prediction - Machine Learning Pipeline

## Στοιχεία Φοιτητή
* **Όνομα:** Χρυσούλα Α. Βαλίνου
* **ΑΜ:** 09325002

## 1. Problem Description
This work has a complete machine learning system for predicting whether a person's annual income exceeds $50K, based on the Adult Income census dataset (which I found from Google Dataset Search). This is a **binary classification (binary classification)** problem.
*Why is it useful?* Predicting income class based on demographics is extremely useful for designing targeted social policies, analyzing inequalities (e.g., racial or gender pay gaps), as well as for commercial purposes, such as targeted marketing for premium products. It includes preprocessing, training classical and neural networks, evaluation, hyperparameter tuning, and creating a REST API.

---
## Task 1: Dataset Description
**Domain** – Demographic and employment data from the 1994 US Census database.
**Features** – `age` (int), `workclass` (categorical), `fnlwgt` (int, continuous), `education` (categorical), `education_num` (int), `marital_status` (categorical), `occupation` (categorical), `relationship` (categorical), `race` (categorical), `sex` (binary: Male, Female), `capital_gain` (int, highly right-skewed), `capital_loss` (int, highly right-skewed), `hours_per_week` (int), `native_country` (categorical).
**Target variable** – `income` (binary: 0 = <=50K, 1 = >50K). Problem type: classification. Total rows: 32,561 (standard training set) / 48,842 (full dataset).

## Task 2.1: Train / Validation / Test Split
**Example Format:**
The Adult Income dataset (32,561 rows) is split 80/10/10. Because the target variable `income` is imbalanced (~76% <=50K, ~24% >50K), `stratify=y` is used in both split steps to preserve the class ratio across all partitions. 
Final shapes: Train (26,047 rows), Validation (3,257 rows), Test (3,257 rows). 
All subsequent preprocessing statistics (imputation modes, scaler bounds) are computed exclusively on the 26,047 training rows to prevent data leakage.


## Task 2.2: Missing Value Treatment
**Example Format:**
In the training set, missing values were detected exclusively in categorical columns (`workclass`, `occupation`, and `native_country`). To strictly prevent data leakage, the mode of each column was computed solely from `X_train`. Specifically, `workclass` was imputed with "Private", `occupation` with "Prof-specialty", and `native_country` with "United-States". These exact mode values were then used to fill missing entries in `X_val` and `X_test` — their own modes were never computed separately. Numerical columns had no missing values, and no target rows needed to be dropped.

## Task 2.3: Outlier Detection and Treatment
**Example Format:**
The IQR bounds for numerical features were calculated strictly on `X_train`. For example, the bounds for `age` were calculated as Lower=-2.0 and Upper=78.0, and for `hours_per_week` as Lower=32.5 and Upper=52.5. Values outside these ranges in `X_train`, `X_val`, and `X_test` are all capped at these boundaries (Winsorizing). These bounds are never recalculated on the validation or test sets. 

*Justification for Capping vs. Removal:* Capping (Winsorizing) was chosen over row removal to preserve the dataset's size and to avoid losing valuable information from the minority class (>50K), which is crucial for this imbalanced classification problem. 
*Note on Skewed Features:* Due to the extreme right-skewness of `capital_gain` and `capital_loss` (where the majority of values are 0), their Q1 and Q3 were both 0, resulting in IQR bounds of Lower=0.0 and Upper=0.0. Consequently, all values for these two specific features were capped at 0.0.

## Task 2.4: Encoding Categorical Variables
**Example Format:**
The binary column `sex` (2 unique values: Female, Male) is label encoded into a single binary column (0/1). Nominal categorical columns with multiple unique values and no inherent order (`workclass`, `education`, `marital_status`, `occupation`, `relationship`, `race`, `native_country`) are one-hot encoded. The target variable `income` is also label encoded into binary format (0 for <=50K, 1 for >50K). After applying these transformations, the dataset expanded to a total of 99 columns.

## Task 2.5: Feature Engineering
**Example Format:**
*Feature 1* – `capital_net` = `capital_gain` - `capital_loss`: This captures the actual net monetary profit or loss from investments. It provides a more consolidated financial signal to the model than using gains and losses as separate, sparse inputs.
*Feature 2* – `work_index` = `age` * `hours_per_week`: This feature captures the cumulative "work intensity" or life-stage labor effort. It helps the model distinguish between young people working many hours (early career) and older individuals with similar working hours (established professionals), which is a strong proxy for income levels.
Both features were added as new columns, while the original `age`, `hours_per_week`, `capital_gain`, and `capital_loss` columns were retained in the dataset.

## Task 2.6: Feature Scaling
**Example Format:**
`StandardScaler` is fitted on `X_train` and then used to transform all numerical features, including `age`, `fnlwgt`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, and the engineered features `capital_net` and `work_index`, across all three splits. This ensures that no single feature dominates the model's weight updates due to its magnitude. The fitted scaler is saved as `models/scaler.pkl` for future use in Homework 2.

## Task 2.7: Exploratory PCA (Dimensionality Insight)
**Example Format:**
PCA was performed on the scaled `X_train` (99 features post-encoding). 

* **Variance Explanation (Scree Plot):** The cumulative variance plot shows a very gradual ascent. This indicates that the information is widely distributed across many features rather than being concentrated in just a few. Specifically, it takes approximately **70-75 components** to capture 90% of the total variance, confirming the high dimensionality and complexity of the Adult Income dataset.
* **Feature Loadings (PC1):** Inspecting the loadings for the first principal component reveals that `work_index` (0.398), `marital_status_Never-married` (0.349), and `age` (0.343) dominate the axis. This confirms that labor effort, life stage, and age are the most informative axes of variation in our data.
* **2D Projection:** The scatter plot of the first two principal components shows a significant overlap between the two income classes (0 and 1). However, a rough trend is visible where the high-income class (orange) tends to cluster towards higher values of PC1. The lack of a clear linear separation suggests that a non-linear model (like Random Forest) is necessary for accurate classification.

## Task 3.1: Classical ML Model
**Example Format:**
*Problem type* – Binary classification.
*Model chosen* – `RandomForestClassifier` with `n_estimators=100`, `max_depth=10`, and `class_weight='balanced'` to account for the severe class imbalance in the target variable `income`. The model was trained exclusively on `X_train` / `y_train`.
*Validation performance* – F1-score for the minority class (>50K) on `X_val`: 0.66. Overall Accuracy: 0.79. 
*Feature importance* – Inspecting the tree splits reveals that the model relies heavily on relationship status and education. Top 5 features: `marital_status_Married-civ-spouse` (0.22), `marital_status_Never-married` (0.11), `education_num` (0.10), `work_index` (0.08 - engineered feature), and `age` (0.07). The trained model is saved as `models/classical_model.pkl`.

## Task 3.2: Neural Network
**Example Format:**
*Architecture* – Input(99) -> Dense(64, ReLU) -> Dropout(0.3) -> Dense(32, ReLU) -> Dense(1, Sigmoid).
*Training* – Adam optimizer, Binary Cross Entropy (BCE) loss, early stopping with `patience=10` monitoring `val_loss`.
*Validation performance* – The lowest validation loss was reached around epoch 6. Training was officially halted at epoch 16 via early stopping.
*Observation* – As seen in `loss_curves.png`, the validation loss (orange line) reaches its minimum around epoch 4-6 and then gradually begins to rise, while the training loss (blue line) continues its steady decline. This divergence is a textbook indicator of overfitting. The early stopping mechanism successfully detected this trend and stopped the training process at epoch 16 (patience=10), restoring the model's weights to their optimal state before the overfitting worsened.

## Task 4: Evaluation & Model Comparison

**4.1 & 4.2: Side-by-Side Comparison**

| Metric (Target Class: >50K) | Random Forest | Neural Network |
| :--- | :--- | :--- |
| Accuracy (Overall) | 0.78 | 0.84 |
| Precision | 0.53 | 0.71 |
| Recall | 0.88 | 0.57 |
| F1-score | 0.66 | 0.63 |
| ROC-AUC | 0.8980 | 0.8974 |

*Discussion:*
* **Which model performs better?** The Random Forest outperforms the Neural Network on the most critical metric for this imbalanced dataset: the F1-score for the minority class (0.66 vs 0.63). While the Neural Network yields a higher overall accuracy (0.84 vs 0.78), this is misleading due to the severe class imbalance. The confusion matrices reveal that the Neural Network achieves its high accuracy by predicting the majority class conservatively, thus missing almost half of the actual high-income earners (337 False Negatives). The Random Forest aggressively and successfully identifies the minority class (Recall: 0.88).
* **Neural Network's learning behavior:** The loss curves from Task 3 show that the Neural Network did not struggle to converge; instead, the validation loss stopped improving very early (around epoch 6) while training loss continued to drop. This indicates rapid overfitting, meaning the model quickly extracted the available signal from the tabular data and then started memorizing noise.
* **Feature Importance vs. PCA:** The classical model's feature importance aligns perfectly with the PCA insights from Task 2. Both approaches identified `marital_status`, `work_index`, and `age` as the most dominant and informative axes of variation in the dataset.
* **Justification of Complexity:** The performance difference firmly favors the classical model. Given that the Random Forest provides better minority class detection, requires less tuning, and offers high interpretability, the added computational complexity of the Neural Network is completely unjustified for this specific tabular dataset.
* **Does the outcome surprise you?** No, the outcome is not surprising. Despite the Neural Network's theoretical power, it is a well-documented empirical finding that classical tree-based ensemble models (like Random Forest and XGBoost) frequently match or outperform simple Neural Networks on medium-sized, tabular datasets with mixed feature types (categorical and numerical). Neural Networks typically require much larger datasets or complex unstructured data (images, text) to truly shine.

**4.3: Designating the Best Model**
The Random Forest is clearly designated as the best model. It has been saved as `models/best_model.pkl` and will be loaded as the primary prediction tool in Homework 2.

## Task 5: FastAPI Endpoint (Bonus)

**Example Format:**
*Input payload* – `{"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education_num": 13, "marital_status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital_gain": 2174.0, "capital_loss": 0.0, "hours_per_week": 40.0, "native_country": "United-States"}`

*Response* – `{"prediction": 0, "label": "<=50K", "probability": 0.32}`

The best model (Random Forest) was successfully exposed as a REST API using FastAPI. The endpoint `/predict` accepts input features as a JSON payload, applies the entire saved preprocessing pipeline (including outlier capping, feature engineering, and scaling), and returns the model's prediction. `Pydantic` was used to define the input schema (`AdultData`) for automatic validation and documentation. The application was run with `uvicorn` and successfully verified through the auto-generated Swagger UI at `http://127.0.0.1:8000/docs`, returning a 200 OK status with the correct probability estimation.


## Task 6: Hyperparameter Tuning (Bonus)

**Example Format:**
*Search space* – Systematically searched for optimal combinations of `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf` using `RandomizedSearchCV` (n_iter=15, cv=3 on `X_train`).
*Result* – Best params: `n_estimators=200`, `max_depth=20`, `min_samples_split=10`, `min_samples_leaf=4`.
*Validation confirmation* – ROC-AUC on `X_val`: 0.8820 (baseline) -> 0.8886 (tuned).
*Test set improvement* – ROC-AUC on `X_test`: 0.8980 (baseline) -> 0.8999 (tuned).

The tuning process yielded a slight but consistent improvement across both validation and test sets, indicating a more robust model without overfitting. The improved model was saved as `models/tuned_classical_model.pkl`.


## 8. Installation & Execution
Follow these steps to set up the environment and run the complete ML pipeline:

**Step 1: Clone the repository**
```bash
git clone https://github.com/ChrysoulaValinou/adult-income-prediction.git
cd adult-income-prediction


