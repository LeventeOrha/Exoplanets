import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

np.random.seed(19937)   # To always have the same result
plt.rcParams.update({'font.size': 18})   # Having bigger font

'''Read in and preprocess data'''
data = np.genfromtxt("Selected_data.csv", delimiter=";", skip_header=1)

# Filter into habitable and non habitable
ones = data[data[:, -1] == 1]
zeros = data[data[:, -1] == 0]

# Want to have the same amount of both (habitable are more rare)
num_ones = ones.shape[0]
random_zeros = zeros[np.random.choice(zeros.shape[0], num_ones, replace=False)]

# Create back into one array and shuffle it
filtered_data = np.vstack((ones, random_zeros))
np.random.shuffle(filtered_data)

# Create inputs and outputs, cutting out some rows
#  0 - originally text, names of the planets (nan)
# -1 - target values
# -2 - flux, hard to find data with it (but gives better result with it)
# 15 - from here, the data is calculated and have assumptions
inputs = filtered_data[:,1:-1]
targets = filtered_data[:,-1]
targets = targets[:,np.newaxis]

# Scaling data
scaler = StandardScaler()
#inputs = scaler.fit_transform(inputs)   # Can be left out, then it'll show the right values

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(inputs, targets, test_size=0.3)

# Initialize the decision tree classifier
clf = DecisionTreeClassifier()

# Fit the model on the training data
clf.fit(X_train, y_train)

# Predict on the test set
y_pred = clf.predict(X_test)

# Evaluate the model's performance
accuracy = metrics.accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

feature_names = []
with open("Names_n_dims.txt") as inp:
    for line in inp:
        line = line.strip("\n")
        parts = line.split(";")
        feature_names.append("$" + parts[0] + "$")

# Optionally, visualize the decision tree
plt.figure(figsize=(12, 8))
plot_tree(clf, filled=True, feature_names=feature_names, class_names=["Non-habitable", "Habitable"], rounded=True)
plt.tight_layout()
plt.savefig("Decision_tree_basic.pdf")