# Exploratory Data Analysis (EDA) Report
**Date Generated:** Automatically generated via data pipeline.

## 1. Dataset Overview
* **Total Records:** 2200
* **Total Features:** 8
* **Features List:** N, P, K, temperature, humidity, ph, rainfall, label

## 2. Data Integrity
* **Missing Values:** No missing values detected across any feature.
* **Duplicate Rows:** 0 duplicates found.

## 3. Class Balance
The dataset contains **22 unique crop categories**. 
* **Distribution:** Perfectly balanced. Every single class contains exactly 100 instances.
* **Categories:** rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee

## 4. Statistical Summary (Environmental & Soil Metrics)
|       |       N |       P |       K |   temperature |   humidity |      ph |   rainfall |
|:------|--------:|--------:|--------:|--------------:|-----------:|--------:|-----------:|
| count | 2200    | 2200    | 2200    |       2200    |    2200    | 2200    |    2200    |
| mean  |   50.55 |   53.36 |   48.15 |         25.62 |      71.48 |    6.47 |     103.46 |
| std   |   36.92 |   32.99 |   50.65 |          5.06 |      22.26 |    0.77 |      54.96 |
| min   |    0    |    5    |    5    |          8.83 |      14.26 |    3.5  |      20.21 |
| 25%   |   21    |   28    |   20    |         22.77 |      60.26 |    5.97 |      64.55 |
| 50%   |   37    |   51    |   32    |         25.6  |      80.47 |    6.43 |      94.87 |
| 75%   |   84.25 |   68    |   49    |         28.56 |      89.95 |    6.92 |     124.27 |
| max   |  140    |  145    |  205    |         43.68 |      99.98 |    9.94 |     298.56 |

## 5. Analytical Observations
* **Scale Discrepancy:** The features operate on entirely different numerical scales. Potassium (K) ranges up to 205, while pH remains strictly between 3.5 and 9.9. This indicates a strict requirement for feature scaling (e.g., StandardScaler) before passing this data into distance-based algorithms or gradient descent optimizers.
* **Cleanliness:** The dataset is exceptionally clean. No imputation pipelines are strictly necessary for the historical data, though the pipeline must still account for missing values in production inference.
