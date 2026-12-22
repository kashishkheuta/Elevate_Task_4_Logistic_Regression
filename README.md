# Task 4: Logistic Regression – Binary Classification

## Objective
Build a binary classification model using Logistic Regression to classify breast cancer data into Malignant and Benign categories.

## Dataset
- Dataset: Breast Cancer Wisconsin Dataset
- Source: Scikit-learn
- Total records: 569
- Features: 30
- Target classes: Malignant (0), Benign (1)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Steps Performed
1. Loaded the Breast Cancer Wisconsin dataset.
2. Checked missing values and dataset information.
3. Separated features and target.
4. Split data into training and testing sets.
5. Standardized the features using StandardScaler.
6. Trained a Logistic Regression model.
7. Evaluated the model using a confusion matrix, precision, recall, and ROC-AUC.
8. Plotted the ROC curve and confusion matrix.
9. Visualized the sigmoid function.
10. Performed threshold tuning using 0.3, 0.5, and 0.7.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 98.25% |
| Precision (Benign) | 98.61% |
| Recall (Benign) | 98.61% |
| ROC-AUC | 99.54% |

## Threshold Tuning

| Threshold | Precision (Benign) | Recall (Benign) |
|---|---:|---:|
| 0.3 | 97.30% | 100% |
| 0.5 | 98.61% | 98.61% |
| 0.7 | 98.53% | 93.06% |

## Project Structure

- `task4.py` – Python implementation
- `breast_cancer.csv` – Dataset
- `plots/` – Model evaluation graphs

## Conclusion
The Logistic Regression model achieved 98.25% accuracy and a 99.54% ROC-AUC score on the test set. Threshold tuning demonstrated how changing the classification threshold affects precision and recall.

This project is for educational purposes and is not intended for medical diagnosis.