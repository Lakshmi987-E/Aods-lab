# Install (run in terminal, not inside Python)
# pip install pandas
# pip install scikit-learn

# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create individual models
model1 = LogisticRegression(max_iter=200)
model2 = DecisionTreeClassifier(random_state=42)

# Create Voting Classifier (Hard Voting)
voting_clf = VotingClassifier(
    estimators=[('lr', model1), ('dt', model2)],
    voting='hard'
)

# Train the model
voting_clf.fit(X_train, y_train)

# Make predictions
y_pred = voting_clf.predict(X_test)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Print result
print("Voting Classifier Accuracy: {:.2f}%".format(accuracy * 100))