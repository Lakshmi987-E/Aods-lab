# Install (run in terminal)
# pip install pandas
# pip install scikit-learn

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Generate synthetic dataset
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    random_state=42
)

# Split into labeled (10%) and unlabeled (90%)
X_labeled, X_unlabeled, y_labeled, y_unlabeled = train_test_split(
    X, y, test_size=0.9, random_state=42
)

print("Initial labeled data size:", len(y_labeled))

# Train initial model
clf = RandomForestClassifier(n_estimators=50, random_state=42)
clf.fit(X_labeled, y_labeled)

# Self-training loop
n_iterations = 5
confidence_threshold = 0.9

for i in range(n_iterations):

    if len(X_unlabeled) == 0:
        print("No unlabeled data left.")
        break

    # Predict probabilities
    probs = clf.predict_proba(X_unlabeled)
    preds = clf.predict(X_unlabeled)
    confidences = np.max(probs, axis=1)

    # Select high-confidence samples
    confident_indices = np.where(confidences >= confidence_threshold)[0]

    if len(confident_indices) == 0:
        print(f"No confident predictions in iteration {i+1}. Stopping early.")
        break

    # Add new labeled data
    X_new = X_unlabeled[confident_indices]
    y_new = preds[confident_indices]

    X_labeled = np.vstack((X_labeled, X_new))
    y_labeled = np.concatenate((y_labeled, y_new))

    # Remove from unlabeled set
    mask = np.ones(len(X_unlabeled), dtype=bool)
    mask[confident_indices] = False
    X_unlabeled = X_unlabeled[mask]
    y_unlabeled = y_unlabeled[mask]

    # Retrain model
    clf.fit(X_labeled, y_labeled)

    print(f"Iteration {i+1}: Labeled data size = {len(y_labeled)}")

# Final evaluation
if len(X_unlabeled) > 0:
    y_pred = clf.predict(X_unlabeled)
    accuracy = accuracy_score(y_unlabeled, y_pred)
    print("Final Accuracy: {:.2f}%".format(accuracy * 100))
else:
    print("No data left for testing.")