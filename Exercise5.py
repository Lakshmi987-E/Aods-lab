# Install (run in terminal)
# pip install pandas
# pip install scikit-learn

# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create base model
base_model = DecisionTreeClassifier(random_state=42)

# Create Bagging Classifier
bagging_clf = BaggingClassifier(
    estimator=base_model,
    n_estimators=50,
    random_state=42
)

# Train the model
bagging_clf.fit(X_train, y_train)

# Make predictions
y_pred_bagging = bagging_clf.predict(X_test)

# Evaluate accuracy
accuracy_bagging = accuracy_score(y_test, y_pred_bagging)

# Print result
print("Bagging Classifier Accuracy: {:.2f}%".format(accuracy_bagging * 100))