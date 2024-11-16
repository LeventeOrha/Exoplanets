import matplotlib.pyplot as plt
import matplotlib.cm as cm
import autograd.numpy as np
from LogisticRegression import *
from FFNN import *
warnings.filterwarnings("ignore", category=RuntimeWarning) # Hide "divide by zero" or "overflow in exp" warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) # Hide warning about "get_cmap()"

'''Some pre-setting'''
np.random.seed(19937)   # To always have the same result
plt.rcParams.update({'font.size': 22})   # Having bigger font
out = open("Optimal_parameters_basic.txt", 'w')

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
inputs = filtered_data[:,1:15]
targets = filtered_data[:,-1]
targets = targets[:,np.newaxis]

# Scaling data
scaler = StandardScaler()
inputs = scaler.fit_transform(inputs)

print("Inputs and targets succesfully created!")

# Define the names and dimensions of the features
feature_names = []
xlabels = []
with open("Names_n_dims.txt") as inp:
    for line in inp:
        line = line.strip("\n")
        parts = line.split(";")
        feature_names.append("$" + parts[0] + "$")
        xlabels.append("$[" + parts[1] + "]$")


'''Train-test split'''
train_inputs, test_inputs, train_targets, test_targets = train_test_split(inputs, targets, test_size=0.3)

'''Logistic regression'''
print("Starting Logistic Regression:")

# Need some modification
x_train = np.hstack((np.ones((train_inputs.shape[0], 1)), train_inputs))
x_test = np.hstack((np.ones((test_inputs.shape[0], 1)), test_inputs))

# Regularisation parameter (lambda)
best_lambda = 0
lambdas = np.logspace(-10, 4, 15)
lambda_accuracies = []
best_accuracy = 0
for i in lambdas:
    weights = calc_weights_adam(x_train, train_targets, lambd=i)
    prediction = predict(x_test, weights)
    accurac = np.mean(prediction == test_targets)
    lambda_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_lambda = i
print(f" Best learning rate found! ({best_lambda})")

# Finding best-fitting learning rate (eta)
best_eta = 0
etas = np.logspace(-10, -1, 15)
eta_accuracies = []
best_accuracy = 0
for i in etas:
    weights = calc_weights_adam(x_train, train_targets, learning_rate = i, lambd=best_lambda)
    prediction = predict(x_test, weights)
    accurac = np.mean(prediction == test_targets)
    eta_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_eta = i
print(f" Best learning rate found! ({best_eta})")

# Epoch
best_epoch = 0
epochs = range(100, 1600, 100)
epoch_accuracies = []
best_accuracy = 0
for i in epochs:
    weights = calc_weights_adam(x_train, train_targets, learning_rate=best_eta, lambd=best_lambda, epochs=i)
    prediction = predict(x_test, weights)
    accurac = np.mean(prediction == test_targets)
    epoch_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_epoch = i
print(f" Best epoch found! ({best_epoch})")

# Plotting these results
names = [r'$\lambda$', r"$\eta$", "Epoch"]
ranges = [lambdas, etas, epochs]
accuracies = [lambda_accuracies, eta_accuracies, epoch_accuracies]
colors = ["green", "orange", "blue"]
fig, ax = plt.subplots(3, figsize=(8,10))
for i in range(0,3):
    ax[i].plot(ranges[i], accuracies[i], color=colors[i], marker = 'o')
    if names[i] != "Epoch":
        ax[i].set_xscale("log")
    ax[i].set_xlabel(names[i])
    ax[i].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
plt.tight_layout()
fig.savefig("Logistic_parameters_basic.pdf")

print(f" Parameters plotted!")

# Making best prediction
weights = calc_weights_adam(x_train, train_targets, learning_rate=best_eta, lambd=best_lambda, epochs=best_epoch)
prediction = predict(x_test, weights)
accurac = np.mean(prediction == test_targets)
print(f" Best accuracy is {accurac*100:.2f} %")

# Showing the importance of each feature (leaving out the intercept)
importance = np.abs(weights[1:]).flatten()
sorted_indices = np.argsort(importance)[::-1]
sorted_importance = importance[sorted_indices]
sorted_features = [feature_names[i] for i in sorted_indices]

norm = plt.Normalize(sorted_importance.min(), sorted_importance.max())
cmap = cm.get_cmap('autumn_r')
colors = cmap(norm(sorted_importance))

fig, ax = plt.subplots(figsize=(10,15))
ax.barh(sorted_features, sorted_importance, color=colors)
ax.set_xlabel("Feature Importance (|x|)")
ax.invert_yaxis()
plt.tight_layout()
fig.savefig("Importance_basic.pdf")
print(" Importance of features plotted!")

# Plotting confusion matrix
skplt.metrics.plot_confusion_matrix(test_targets, prediction, normalize=True)
plt.title(f"Accuracy: {accurac*100:.2f} %")
plt.tight_layout()
plt.savefig("Logistic_confusion_basic.pdf")
print(" Confusion matrix done!")

# Save results to file (easier later)
out.write("Logistic regression:\n")
out.write(f" Learning rate: {best_eta}\n")
out.write(f" Regularisation parameter: {best_lambda}\n")
out.write(f" Epoch: {best_epoch}\n")



'''With Feed Forward Neural Network'''
print("Feed Forward Neural Network:")
# Creating layers
activation_funcs = [ReLU, sigmoid]
activation_ders = [ReLU_der, sigmoid_der]
network_input = inputs.shape[1]
layer_outputs = [32, targets.shape[1]]

# Finding best parameters (lambda)
best_lambda = 0
lambdas = np.logspace(-10, -1, 15)
lambda_accuracies = []
best_accuracy = 0
for i in lambdas:
    layers = create_layers_batch(network_input, layer_outputs)
    train_network_2(train_inputs, layers, activation_funcs, activation_ders, train_targets, lambd=i)
    prediction = feed_forward_saver_batch(train_inputs, layers, activation_funcs)[2]
    accurac = accuracy(prediction, train_targets)
    lambda_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_lambda = i
print(f" Best lambda found! ({best_lambda})")

# Regularisation parameter (eta)
best_eta = 0
etas = np.logspace(-10, 4, 15)
eta_accuracies = []
best_accuracy = 0
for i in etas:
    layers = create_layers_batch(network_input, layer_outputs)
    train_network_2(train_inputs, layers, activation_funcs, activation_ders, train_targets, lambd=best_lambda, learning_rate=i)
    prediction = feed_forward_saver_batch(train_inputs, layers, activation_funcs)[2]
    accurac = accuracy(prediction, train_targets)
    eta_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_eta = i
print(f" Best eta found! ({best_eta})")

# Epoch
best_epoch = 0
epochs = range(100, 1600, 100)
epoch_accuracies = []
best_accuracy = 0
for i in epochs:
    layers = create_layers_batch(network_input, layer_outputs)
    train_network_2(train_inputs, layers, activation_funcs, activation_ders, train_targets, lambd=best_lambda, learning_rate=best_eta, epochs=i)
    prediction = feed_forward_saver_batch(train_inputs, layers, activation_funcs)[2]
    accurac = accuracy(prediction, train_targets)
    epoch_accuracies.append(accurac)
    if accurac > best_accuracy:
        best_accuracy = accurac
        best_epoch = i
print(f" Best epoch found! ({best_epoch})")

# Plotting these results
names = [r'$\lambda$', r"$\eta$", "Epoch"]
ranges = [lambdas, etas, epochs]
accuracies = [lambda_accuracies, eta_accuracies, epoch_accuracies]
colors = ["green", "orange", "blue"]
fig, ax = plt.subplots(3, figsize=(8,10))
for i in range(0,3):
    ax[i].plot(ranges[i], accuracies[i], color=colors[i], marker = 'o')
    if names[i] != "Epoch":
        ax[i].set_xscale("log")
    ax[i].set_xlabel(names[i])
    ax[i].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
plt.tight_layout()
fig.savefig("FFNN_parameters_basic.pdf")
print(f" Parameters plotted!")

# Making best prediction
layers = create_layers_batch(network_input, layer_outputs)
train_network_2(train_inputs, layers, activation_funcs, activation_ders, train_targets, lambd=best_lambda, learning_rate=best_eta, epochs=best_epoch)
predictions = feed_forward_saver_batch(test_inputs, layers, activation_funcs)[2]
accurac = accuracy(predictions, test_targets)
print(f" Best accuracy is {accurac*100:.2f} %")

# Plotting the confusion matrix
skplt.metrics.plot_confusion_matrix(test_targets, predictions, normalize=True)
plt.title(f"Accuracy: {accurac*100:.2f} %")
plt.tight_layout()
plt.savefig("FFNN_confusion_basic.pdf")
print(" Confusion matrix done!")

# Save results to file (easier later)
out.write("Feed Forward Neural Network:\n")
out.write(f" Learning rate: {best_eta}\n")
out.write(f" Regularisation parameter: {best_lambda}\n")
out.write(f" Epoch: {best_epoch}")
print("Output file complete.")

'''Close output file'''
out.close()