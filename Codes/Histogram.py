'''
Code for just plotting the features on a histogram
First all features in one histogram, and then the most important ones
'''

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

'''Some pre-setting'''
np.random.seed(19937)   # To always have the same result
plt.rcParams.update({'font.size': 22})   # Having bigger font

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
# 0 - originally text, names of the planets (nan)
# -1 - target values
# -2 - flux, hard to find data with it (but gives better result with it)
inputs = filtered_data[:,1:-1]
targets = filtered_data[:,-1]
targets = targets[:,np.newaxis]

# Scaling data
scaler = StandardScaler()
inputs = scaler.fit_transform(inputs)

print("Inputs and targets succesfully created!")

'''Create histograms'''
# Separating the habitable and non-habitable
inputs_0 = inputs[targets[:,0] == 0]
inputs_1 = inputs[targets[:,0] == 1]

# Define the names and dimensions of the features
feature_names = []
xlabels = []
with open("Names_n_dims.txt") as inp:
    for line in inp:
        line = line.strip("\n")
        parts = line.split(";")
        feature_names.append("$" + parts[0] + "$")
        xlabels.append("$[" + parts[1] + "]$")

# Creating plot
fig, ax = plt.subplots((inputs_0.shape[1]//2 + 1), 2, figsize=(20, 2.5*inputs_0.shape[1]))

axes = []
for i in range(ax.shape[0]):
    for j in range(ax.shape[1]):
        axes.append(ax[i][j])

# Plotting
for i in range(inputs_0.shape[1]):
    axes[i].hist(inputs_0[:,i], bins=20, density=True, alpha=0.5, label="Unhabitable", color="blue")
    axes[i].hist(inputs_1[:,i], bins=20, density=True, alpha=0.5, label="Habitable", color="orange")
    axes[i].set_title(feature_names[i])
    axes[i].set_xlabel(xlabels[i])
    axes[i].legend()

# Saving figure
plt.tight_layout()
fig.tight_layout()
fig.savefig("Features_histogram.pdf")

print("All histograms done!")

'''Creating a histogram from the important properties'''
# Important features to plot:
#  Planet period [3], eccentricity [5], stellar temperature [8], log(g) [14] - for basic features
#  Planet temperatures (3) [25, 26, 27], Abio_S [30] - for all features

# Creating plot
fig, ax = plt.subplots(4, 2, figsize=(20,30))

# Adding all into one list, easier loop
axes = []
for i in range(ax.shape[0]):
    for j in range(ax.shape[1]):
        axes.append(ax[i,j])

# Saving needed indeces
indeces = [2, 4, 7, 13, 24, 25, 26, 29]

# Plotting
for i in range(len(axes)):
    axes[i].hist(inputs_0[:,indeces[i]], bins=20, density=True, alpha=0.5, label="Unhabitable", color="blue")
    axes[i].hist(inputs_1[:,indeces[i]], bins=20, density=True, alpha=0.5, label="Habitable", color="orange")
    axes[i].set_title(feature_names[indeces[i]])
    axes[i].set_xlabel(xlabels[indeces[i]])
    axes[i].legend()

# Saving plot
fig.tight_layout()
plt.tight_layout()
fig.savefig("Important_features_hist.pdf")

print("Important features plot done!")