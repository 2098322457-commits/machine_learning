"""Fully connected regression with NumPy only, including backpropagation and Adam."""
import numpy as np


class NumpyMLP:
    def __init__(self, hidden=(32,), epochs=55, batch_size=96, learning_rate=.001,
                 weight_decay=.0001, seed=2026):
        self.hidden = tuple(hidden)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

    def initialize(self, n_features):
        self.rng = np.random.default_rng(self.seed)
        sizes = (n_features, *self.hidden, 1)
        self.weights = []
        self.biases = []
        for inputs, outputs in zip(sizes[:-1], sizes[1:], strict=True):
            self.weights.append(self.rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs)))
            self.biases.append(np.zeros(outputs))

    def forward(self, x):
        # Keep each activation for the backward pass. Only hidden layers use ReLU.
        activations = [x]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1], strict=True):
            activations.append(np.maximum(0, activations[-1] @ weight + bias))
        activations.append(activations[-1] @ self.weights[-1] + self.biases[-1])
        return activations

    def loss_gradients(self, x, y):
        activations = self.forward(x)
        errors = activations[-1] - y[:, None]
        penalty = sum(np.square(w).sum() for w in self.weights)
        loss = np.square(errors).mean() + .5 * self.weight_decay * penalty
        delta = 2 * errors / len(x)
        grad_w, grad_b = [], []
        for i in reversed(range(len(self.weights))):
            # delta is d(loss)/d(preactivation). Backpropagate through each affine map
            # and the preceding ReLU. Biases do not receive the L2 penalty.
            grad_w.append(activations[i].T @ delta + self.weight_decay * self.weights[i])
            grad_b.append(delta.sum(axis=0))
            if i:
                delta = (delta @ self.weights[i].T) * (activations[i] > 0)
        return loss, grad_w[::-1] + grad_b[::-1]

    def fit(self, x, y):
        self.initialize(x.shape[1])
        parameters = self.weights + self.biases
        first = [np.zeros_like(p) for p in parameters]
        second = [np.zeros_like(p) for p in parameters]
        step = 0
        for _ in range(self.epochs):
            # Shuffle within the eligible training prefix only.
            order = self.rng.permutation(len(x))
            for offset in range(0, len(order), self.batch_size):
                batch = order[offset:offset + self.batch_size]
                _, gradients = self.loss_gradients(x[batch], y[batch])
                step += 1
                for p, m, v, g in zip(parameters, first, second, gradients, strict=True):
                    m *= .9
                    m += .1 * g
                    v *= .999
                    v += .001 * np.square(g)
                    # Adam bias correction is indexed by update, not epoch.
                    p -= self.learning_rate * (m / (1 - .9 ** step)) / (
                        np.sqrt(v / (1 - .999 ** step)) + 1e-8)
        return self

    def predict(self, x):
        return self.forward(x)[-1][:, 0]
