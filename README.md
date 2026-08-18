# Support Vector Machine (SVM) - Purchase Prediction

This project uses Support Vector Machine (SVM) with a linear kernel to predict whether social network users will purchase a product based on their age and estimated salary.

## Dataset

**File:** `Social_Network_Ads.csv`

This dataset contains information about 400 social network users:

### Features:
- **Age**: User's age (18-60 years)
- **EstimatedSalary**: User's estimated annual salary ($15,000-$150,000)
- **Purchased**: Target variable (0 = Did not purchase, 1 = Purchased)

### Dataset Characteristics
- **400 observations** total
- **Binary classification**: Predicting yes/no purchase decision
- **Two numerical features**: Age and Salary
- Same dataset for comparing different classifiers

## Implementation

**File:** `support_vector_machine.ipynb`

The notebook includes:

### 1. Data Import
Loading the social network ads dataset.

### 2. Data Preparation
- Features (X): Age and EstimatedSalary
- Target (y): Purchased (0 or 1)

### 3. Train-Test Split
- **Training set**: 75% of data (300 observations)
- **Test set**: 25% of data (100 observations)
- **random_state=0**: For reproducibility

### 4. Feature Scaling
**Essential for SVM:**
- SVM is sensitive to feature scales
- Uses `StandardScaler` to normalize features
- Transforms both features to mean=0, std=1
- Critical for optimal hyperplane calculation

### 5. Training the SVM Model
- Using `SVC` (Support Vector Classifier) from scikit-learn
- **kernel='linear'**: Linear kernel for linear decision boundary
- **random_state=0**: For consistency

### 6. Making Predictions
**Single Prediction Example:**
- User: 30 years old, $87,000 salary
- SVM determines which side of hyperplane user falls on
- Prediction based on maximum margin separation

**Test Set Predictions:**
- Predicts for all 100 test users
- Compares predictions with actual outcomes

### 7. Model Evaluation
- **Confusion Matrix**: Breakdown of prediction accuracy
- **Accuracy Score**: Overall performance metric

### 8. Visualization
- **Training set**: Linear decision boundary on training data
- **Test set**: Linear decision boundary on test data
- Shows the maximum margin hyperplane

## Key Libraries Used

- `numpy`: Numerical computations
- `pandas`: Data loading and manipulation
- `matplotlib`: Data visualization
- `scikit-learn`:
  - `SVC`: Support Vector Classification
  - `StandardScaler`: Feature scaling
  - `train_test_split`: Data splitting
  - `confusion_matrix`: Model evaluation
  - `accuracy_score`: Performance metric

## What is Support Vector Machine?

### Core Concept

SVM finds the **optimal hyperplane** that separates classes with **maximum margin**:

- **Hyperplane**: Decision boundary that separates classes
- **Support Vectors**: Data points closest to the hyperplane
- **Margin**: Distance between hyperplane and nearest points
- **Goal**: Maximize this margin

### Why "Support Vector"?

The decision boundary is **only determined by** the support vectors:
- Only a few critical points define the hyperplane
- Other points don't affect the boundary
- Makes SVM memory-efficient and robust

### Linear SVM

For linearly separable data:
1. **Find all possible hyperplanes** that separate classes
2. **Calculate margin** for each hyperplane
3. **Select hyperplane** with maximum margin
4. **Support vectors** are the points on the margin boundaries

## How SVM Works

### The Mathematics (Simplified)

For a linear SVM in 2D:
```
Decision boundary: w₁·Age + w₂·Salary + b = 0
```

Where:
- **w₁, w₂**: Weights (defines hyperplane orientation)
- **b**: Bias (defines hyperplane position)
- **Margin**: 2/||w|| (want to maximize this)

### Classification Rule

For a new point (age, salary):
- If w₁·age + w₂·salary + b > 0 → Class 1 (Purchase)
- If w₁·age + w₂·salary + b < 0 → Class 0 (No purchase)
- If w₁·age + w₂·salary + b = 0 → On the boundary

### Support Vectors

- Points that lie **exactly on the margin boundaries**
- If removed, decision boundary would change
- All other points could be removed without affecting boundary
- Typically only 10-30% of training data

## SVM vs Other Classifiers

| Aspect | SVM | Logistic Regression | K-NN |
|--------|-----|---------------------|------|
| Decision Boundary | **Maximum margin line** | Probability-based line | Non-linear, irregular |
| Training | Optimization (find margin) | Gradient descent | No training (lazy) |
| Prediction Speed | Fast | Fast | Slow |
| Memory | Stores support vectors | Stores parameters | Stores all data |
| Interpretability | Moderate | High | Low |
| Feature Scaling | **Required** | Required | Required |
| Robustness | **High** (margin-based) | Moderate | Sensitive to noise |
| Outliers | Less sensitive | More sensitive | More sensitive |

## Why Feature Scaling is Critical

SVM optimization depends on **distance calculations**:

Without scaling:
- Feature with larger range dominates
- Margin calculation becomes biased
- Hyperplane orientation is incorrect

With scaling:
- All features contribute equally
- Proper margin maximization
- Optimal hyperplane found

## Model Parameters

### Key Hyperparameters:

**kernel**
- Type of decision boundary
- 'linear': Straight line/hyperplane (this project)
- 'rbf': Radial basis function (non-linear)
- 'poly': Polynomial (non-linear)
- 'sigmoid': Sigmoid function

**C** (Regularization parameter)
- Default: 1.0
- **Small C**: Larger margin, more misclassifications (soft margin)
- **Large C**: Smaller margin, fewer misclassifications (hard margin)
- Trade-off between margin width and classification accuracy

**gamma** (for RBF, poly, sigmoid kernels)
- Defines influence of single training point
- Not used in linear kernel

**random_state**
- For reproducibility

## Soft vs Hard Margin

### Hard Margin SVM
- **No misclassifications** allowed in training
- Only works if data is perfectly linearly separable
- Sensitive to outliers
- Rarely used in practice

### Soft Margin SVM
- **Allows some misclassifications** (controlled by C parameter)
- More flexible and practical
- Handles noisy data better
- Default in scikit-learn

## How to Run

1. Install required libraries:
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```

2. Open and run the Jupyter notebook:
   ```bash
   jupyter notebook support_vector_machine.ipynb
   ```

3. Execute cells sequentially to:
   - Load the dataset
   - Split and scale the data
   - Train the SVM classifier
   - Make predictions
   - Evaluate performance
   - Visualize the maximum margin hyperplane

## Advantages of SVM

1. **Effective in high dimensions**: Works well with many features
2. **Memory efficient**: Only uses support vectors
3. **Versatile**: Different kernels for different data patterns
4. **Robust**: Maximum margin provides good generalization
5. **Less prone to overfitting**: Especially in high-dimensional spaces
6. **Works well with clear margin**: Excellent when classes are separable
7. **Outlier resistant**: Focus on support vectors reduces outlier impact

## Disadvantages of SVM

1. **Requires feature scaling**: Essential preprocessing step
2. **Sensitive to kernel choice**: Wrong kernel = poor performance
3. **Not probabilistic**: Doesn't output probability estimates by default
4. **Slow on large datasets**: Training time grows with dataset size
5. **Black box for non-linear kernels**: Hard to interpret RBF decisions
6. **Requires parameter tuning**: C, kernel, gamma need optimization
7. **Binary classification focus**: Multi-class requires one-vs-rest strategy

## When to Use SVM

**Ideal for:**
- Clear margin of separation exists
- High-dimensional data (many features)
- Small to medium datasets
- Binary classification problems
- When robust decision boundary is needed
- Non-linear patterns (with kernel trick)

**Not ideal for:**
- Very large datasets (millions of samples)
- Noisy data with overlapping classes
- When probability estimates are crucial
- Real-time predictions at massive scale
- When interpretability is top priority

## Real-World Applications

SVM is widely used for:
- **Text Classification**: Spam detection, sentiment analysis
- **Image Recognition**: Face detection, handwriting recognition
- **Bioinformatics**: Protein classification, gene expression
- **Finance**: Credit risk assessment, stock price prediction
- **Healthcare**: Disease diagnosis, medical image analysis
- **Marketing**: Customer segmentation, churn prediction
- **Anomaly Detection**: Fraud detection, intrusion detection

## Linear vs Non-Linear SVM

### Linear SVM (This Project)
- **Decision boundary**: Straight line/hyperplane
- **Use when**: Data is linearly separable or nearly so
- **Advantages**: Fast, interpretable, works well
- **Example**: Age and salary forming clear groups

### Non-Linear SVM (Kernel SVM)
- **Decision boundary**: Curves and complex shapes
- **Use when**: Data has non-linear patterns
- **Kernel trick**: Maps data to higher dimensions
- **Example**: XOR problem, circular boundaries

## Performance Optimization

### Tips for Better SVM Performance:

1. **Feature Scaling**: Always use StandardScaler
2. **Feature Selection**: Remove irrelevant features
3. **Cross-Validation**: Tune C parameter
4. **Kernel Selection**: Start with linear, try RBF if needed
5. **Handle Imbalance**: Use class_weight='balanced'
6. **Outlier Removal**: Clean obvious outliers before training

## Maximum Margin Intuition

Think of SVM as finding the "safest" decision boundary:

- **Not too close** to class 0 points
- **Not too close** to class 1 points
- **Maximum distance** from both classes
- **Most robust** to new, unseen data

This is why SVM often generalizes better than other linear classifiers.

## Decision Boundary Visualization

The linear SVM creates:
- **Straight line** separating the two classes
- **Parallel margin lines** on both sides
- **Support vectors** on the margin lines
- **Maximum distance** between margin lines

Unlike logistic regression, SVM focuses on the margin rather than all training points.

## Comparison with Logistic Regression

Both create linear boundaries, but:

| Aspect | SVM | Logistic Regression |
|--------|-----|---------------------|
| Objective | Maximize margin | Minimize log loss |
| Focus | Support vectors | All points |
| Outliers | Less sensitive | More sensitive |
| Probability | Not default | Native output |
| Speed | Comparable | Comparable |
| Robustness | Higher | Lower |

## Learning Objectives

- Understand maximum margin classification
- Learn the role of support vectors
- Apply linear SVM to binary classification
- Interpret hyperplane and margin
- Compare SVM with other classifiers
- Tune SVM parameters
- Visualize decision boundaries

## Next Steps

After linear SVM, explore:
- **Kernel SVM**: Non-linear decision boundaries with RBF kernel
- **Naive Bayes**: Probabilistic classification
- **Decision Trees**: Rule-based classification
- **Random Forest**: Ensemble of decision trees
- **Neural Networks**: Deep learning approaches
