import autograd.numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from autograd import grad
import warnings

# Defining activation functions with their derivatives
def ReLU(z):
    return np.where(z > 0, z, 0)

def ReLU_der(z):
    return np.where(z > 0, 1, 0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_der(z):
    return sigmoid(z) * (1-sigmoid(z))


def softmax(z):
    """Compute softmax values for each set of scores in the rows of the matrix z.
    Used with batched input data."""
    e_z = np.exp(z - np.max(z, axis=0))
    return e_z / np.sum(e_z, axis=1)[:, np.newaxis]

def softmax_vec(z):
    """Compute softmax values for each set of scores in the vector z.
    Use this function when you use the activation function on one vector at a time"""
    e_z = np.exp(z - np.max(z))
    return e_z / np.sum(e_z)

# Defining the mean squared error
def mse(predict, target):
    return np.mean((predict - target) ** 2)

def mse_der(predict, target):
    dCda = 2.0/predict.shape[0] * (predict-target)
    return dCda

# Create layers with batch
def create_layers_batch(network_input_size, layer_output_sizes):
    layers = []

    i_size = network_input_size
    for layer_output_size in layer_output_sizes:
        W = np.random.randn(layer_output_size, i_size).T * 0.01 # In order to not have too large W
        b = np.random.randn(layer_output_size) * 0.01
        layers.append((W, b))

        i_size = layer_output_size
    return layers

# Feed forward part of network
def feed_forward_saver_batch(input, layers, activation_funcs):
    layer_inputs = []
    zs = []
    a = input
    for (W, b), activation_func in zip(layers, activation_funcs):
        layer_inputs.append(a)
        z = a @ W + b
        a = activation_func(z)

        zs.append(z)
    return layer_inputs, zs, (a > 0.5).astype(int)

def indicator(a, b):
    r = 1 if a == b else 0
    return r

def accuracy(predicts, targets):
    szum = 0
    for i in range(len(targets)):
        szum += indicator(targets[i], predicts[i])
    return szum/len(targets)

# Train the network
def train_network_2(inputs, layers, activation_funcs, activation_ders, targets, epochs=1000, learning_rate=0.001, lambd=0.0):
    # Convert targets to one-hot 
    targets = targets.reshape(-1, 1)
    
    for epoch in range(epochs):
        # Forward pass
        layer_inputs, zs, predictions = feed_forward_saver_batch(inputs, layers, activation_funcs)

        # Backpropagation
        penalty = 0
        for W, b in layers:
            penalty += np.sum(W**2)
        dCda = mse_der(predictions, targets) + lambd/predictions.shape[0] * penalty  # Compute initial derivative of cost w.r.t. predictions (output layer)

        # Backpropagation through layers
        for i in reversed(range(len(layers))):
            W, b = layers[i]
            z = zs[i]
            a_prev = layer_inputs[i]
            activation_der = activation_ders[i]

            # Compute gradients for W and b
            dCdz = dCda * activation_der(z)
            dCdW = a_prev.T @ dCdz# + lambd * W
            dCdb = np.sum(dCdz, axis=0)

            # Update weights and biases
            layers[i] = (W - learning_rate * dCdW, b - learning_rate * dCdb)

            # Update dCda for the previous layer (backpropagate)
            dCda = dCdz @ W.T

def train_network_adam(inputs, layers, activation_funcs, activation_ders, targets, 
                       epochs=1000, learning_rate=0.001, lambd=0.0, 
                       beta1=0.9, beta2=0.999, epsilon=1e-8):
    # Convert targets to one-hot if necessary
    targets = targets.reshape(-1, 1)
    
    # Initialize Adam parameters for each layer's weights and biases
    m_W = [np.zeros_like(W) for W, b in layers]  # First moment estimates for weights
    m_b = [np.zeros_like(b) for W, b in layers]  # First moment estimates for biases
    v_W = [np.zeros_like(W) for W, b in layers]  # Second moment estimates for weights
    v_b = [np.zeros_like(b) for W, b in layers]  # Second moment estimates for biases

    for epoch in range(epochs):
        # Forward pass
        layer_inputs, zs, predictions = feed_forward_saver_batch(inputs, layers, activation_funcs)

        # Compute the penalty term for regularization
        penalty = sum(np.sum(W**2) for W, b in layers)
        # Derivative of cost w.r.t. predictions (output layer) + L2 penalty
        dCda = mse_der(predictions, targets) + (lambd / predictions.shape[0]) * penalty

        # Backpropagation through layers with Adam updates
        for i in reversed(range(len(layers))):
            W, b = layers[i]
            z = zs[i]
            a_prev = layer_inputs[i]
            activation_der = activation_ders[i]

            # Compute gradients for W and b
            dCdz = dCda * activation_der(z)
            dCdW = a_prev.T @ dCdz + lambd * W   # Gradient of cost w.r.t weights with L2 regularization
            dCdb = np.sum(dCdz, axis=0)          # Gradient of cost w.r.t biases

            # Update first and second moments
            m_W[i] = beta1 * m_W[i] + (1 - beta1) * dCdW
            m_b[i] = beta1 * m_b[i] + (1 - beta1) * dCdb
            v_W[i] = beta2 * v_W[i] + (1 - beta2) * (dCdW ** 2)
            v_b[i] = beta2 * v_b[i] + (1 - beta2) * (dCdb ** 2)

            # Bias-corrected moments
            m_W_hat = m_W[i] / (1 - beta1 ** (epoch + 1))
            m_b_hat = m_b[i] / (1 - beta1 ** (epoch + 1))
            v_W_hat = v_W[i] / (1 - beta2 ** (epoch + 1))
            v_b_hat = v_b[i] / (1 - beta2 ** (epoch + 1))

            # Update weights and biases
            layers[i] = (
                W - learning_rate * m_W_hat / (np.sqrt(v_W_hat) + epsilon),
                b - learning_rate * m_b_hat / (np.sqrt(v_b_hat) + epsilon)
            )

            # Update dCda for the previous layer (backpropagate)
            dCda = dCdz @ W.T