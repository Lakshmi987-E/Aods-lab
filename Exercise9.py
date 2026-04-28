# Install (run in terminal)
# pip install pandas
# pip install scikit-learn

from sklearn.datasets import make_classification
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Generate synthetic dataset
X, y = make_classification(
    n_samples=100,
    n_features=10,
    n_informative=5,
    n_redundant=2,
    random_state=42
)

# 2. Split dataset (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create Logistic Regression model
model = LogisticRegression(max_iter=200)

# 4. Apply RFE
rfe = RFE(estimator=model, n_features_to_select=5)
rfe.fit(X_train, y_train)

# 5. Selected features and ranking
selected_features = rfe.support_
feature_ranking = rfe.ranking_

print("Selected Features (True = Selected):")
print(selected_features)

print("\nFeature Ranking (1 = Most Important):")
print(feature_ranking)

# 6. Transform dataset using selected features
X_train_selected = rfe.transform(X_train)
X_test_selected = rfe.transform(X_test)

# 7. Train model using selected features
model.fit(X_train_selected, y_train)

# 8. Predict and evaluate
y_pred = model.predict(X_test_selected)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy after Feature Selection: {:.2f}%".format(accuracy * 100))
