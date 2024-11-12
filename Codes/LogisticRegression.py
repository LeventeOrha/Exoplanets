import autograd.numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import scikitplot as skplt
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def calc_weights(x, y, learning_rate = 0.01, epochs = 1000, lambd=0.1): # Returning the parameter beta, the weights
    m, n = x.shape # Used for shaping
    beta = np.zeros(n) # Initialise weights
    beta = beta[:,np.newaxis]

    for i in range(epochs): # Performing gradient descend on it
        z = np.dot(x, beta)
        predictions = sigmoid(z)

        gradient = (x.T @ (predictions - y)) / m  + lambd / m * beta # Gradient of the loss function

        beta -= learning_rate * gradient # Updating weights

    return beta

def calc_weights_adam(x, y, learning_rate=0.01, epochs=1000, lambd=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8):
    m, n = x.shape
    beta = np.zeros((n, 1))  # Initialize weights as a column vector
    
    # Adam-specific parameters
    m_t = np.zeros((n, 1))  # First moment vector (mean of gradients)
    v_t = np.zeros((n, 1))  # Second moment vector (uncentered variance of gradients)
    t = 0  # Time step

    for i in range(epochs):
        t += 1  # Increment time step
        
        # Forward pass: calculate predictions
        z = np.dot(x, beta)
        predictions = sigmoid(z)
        
        # Compute gradient of the cost function (with optional L2 regularization)
        gradient = (x.T @ (predictions - y)) / m + (lambd / m) * beta
        
        # Update biased first and second moment estimates
        m_t = beta1 * m_t + (1 - beta1) * gradient
        v_t = beta2 * v_t + (1 - beta2) * (gradient ** 2)
        
        # Correct bias in first and second moment estimates
        m_t_hat = m_t / (1 - beta1 ** t)
        v_t_hat = v_t / (1 - beta2 ** t)
        
        # Update weights using Adam update rule
        beta -= learning_rate * m_t_hat / (np.sqrt(v_t_hat) + epsilon)

    return beta

def predict(x, beta, border=0.5):
    probs = sigmoid(np.dot(x, beta))
    return (probs > border).astype(int)