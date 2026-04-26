import numpy as np
from typing import Dict, Tuple, Optional

class MLPClassifier:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        activation: str = 'relu',
        reg_lambda: float = 0.01
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.activation_name = activation.lower()
        self.reg_lambda = reg_lambda

        self.params = {}
        self.grads = {}
        self.cache = {}

        self._init_weights()

    def _init_weights(self):
        scale_1 = np.sqrt(2.0 / self.input_dim)
        self.params['W1'] = np.random.randn(self.hidden_dim, self.input_dim) * scale_1
        self.params['b1'] = np.zeros((self.hidden_dim, 1))

        scale_2 = np.sqrt(2.0 / self.hidden_dim)
        self.params['W2'] = np.random.randn(self.hidden_dim, self.hidden_dim) * scale_2
        self.params['b2'] = np.zeros((self.hidden_dim, 1))

        scale_3 = np.sqrt(2.0 / self.hidden_dim)
        self.params['W3'] = np.random.randn(self.output_dim, self.hidden_dim) * scale_3
        self.params['b3'] = np.zeros((self.output_dim, 1))

    def _activate(self, z: np.ndarray, derivative: bool = False) -> np.ndarray:
        if self.activation_name == 'relu':
            if derivative:
                return (z > 0).astype(float)
            return np.maximum(0, z)
        elif self.activation_name == 'sigmoid':
            sig = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            if derivative:
                return sig * (1 - sig)
            return sig
        elif self.activation_name == 'tanh':
            if derivative:
                return 1 - np.tanh(z) ** 2
            return np.tanh(z)
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")

    def _softmax(self, z: np.ndarray) -> np.ndarray:
        shift_z = z - np.max(z, axis=0, keepdims=True)
        exp_z = np.exp(shift_z)
        return exp_z / (np.sum(exp_z, axis=0, keepdims=True) + 1e-8)

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.cache['X'] = X

        z1 = self.params['W1'] @ X + self.params['b1']
        a1 = self._activate(z1)
        self.cache['z1'] = z1
        self.cache['a1'] = a1

        z2 = self.params['W2'] @ a1 + self.params['b2']
        a2 = self._activate(z2)
        self.cache['z2'] = z2
        self.cache['a2'] = a2

        z3 = self.params['W3'] @ a2 + self.params['b3']
        a3 = self._softmax(z3)
        self.cache['z3'] = z3
        self.cache['a3'] = a3

        return a3

    def backward(self, y_true: np.ndarray) -> Dict[str, np.ndarray]:
        X = self.cache['X']
        a1 = self.cache['a1']
        a2 = self.cache['a2']
        a3 = self.cache['a3']
        z1 = self.cache['z1']
        z2 = self.cache['z2']

        m = X.shape[1]

        dz3 = a3 - y_true
        self.grads['dW3'] = (dz3 @ a2.T) / m + 2 * self.reg_lambda * self.params['W3']
        self.grads['db3'] = np.sum(dz3, axis=1, keepdims=True) / m

        da2 = self.params['W3'].T @ dz3
        dz2 = da2 * self._activate(z2, derivative=True)
        self.grads['dW2'] = (dz2 @ a1.T) / m + 2 * self.reg_lambda * self.params['W2']
        self.grads['db2'] = np.sum(dz2, axis=1, keepdims=True) / m

        da1 = self.params['W2'].T @ dz2
        dz1 = da1 * self._activate(z1, derivative=True)
        self.grads['dW1'] = (dz1 @ X.T) / m + 2 * self.reg_lambda * self.params['W1']
        self.grads['db1'] = np.sum(dz1, axis=1, keepdims=True) / m

        return self.grads

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        m = y_true.shape[1]
        eps = 1e-8
        ce_loss = -np.sum(y_true * np.log(y_pred + eps)) / m

        l2_reg = 0
        for key in ['W1', 'W2', 'W3']:
            l2_reg += np.sum(self.params[key] ** 2)
        l2_loss = self.reg_lambda * l2_reg

        return ce_loss + l2_loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.forward(X)
        return np.argmax(probs, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def set_params(self, params: Dict[str, np.ndarray]):
        self.params = params

    def get_params(self) -> Dict[str, np.ndarray]:
        return self.params

    def get_weight_matrix(self, layer: int = 1) -> np.ndarray:
        if layer == 1:
            return self.params['W1']
        elif layer == 2:
            return self.params['W2']
        elif layer == 3:
            return self.params['W3']
        else:
            raise ValueError("Layer must be 1, 2, or 3")

def compute_numerical_gradient(
    model: MLPClassifier,
    X: np.ndarray,
    y_true: np.ndarray,
    epsilon: float = 1e-5
) -> Dict[str, np.ndarray]:
    numerical_grads = {}

    for key in model.params.keys():
        numerical_grads[key] = np.zeros_like(model.params[key])

        it = np.nditer(model.params[key], flags=['multi_index'], op_flags=['readwrite'])
        while not it.finished:
            idx = it.multi_index
            orig_value = model.params[key][idx]

            model.params[key][idx] = orig_value + epsilon
            loss_plus = model.compute_loss(model.forward(X), y_true)

            model.params[key][idx] = orig_value - epsilon
            loss_minus = model.compute_loss(model.forward(X), y_true)

            numerical_grads[key][idx] = (loss_plus - loss_minus) / (2 * epsilon)

            model.params[key][idx] = orig_value
            it.iternext()

    return numerical_grads

def gradient_check(
    model: MLPClassifier,
    X: np.ndarray,
    y_true: np.ndarray,
    tolerance: float = 1e-5
) -> bool:
    model.forward(X)
    analytical_grads = model.backward(y_true)
    numerical_grads = compute_numerical_gradient(model, X, y_true)

    for key in analytical_grads.keys():
        diff = np.abs(analytical_grads[key] - numerical_grads[key])
        avg_norm = (np.abs(analytical_grads[key]) + np.abs(numerical_grads[key])) / 2
        relative_diff = diff / (avg_norm + 1e-8)
        max_diff = np.max(relative_diff)

        if max_diff > tolerance:
            print(f"Gradient check FAILED for {key}, max relative diff: {max_diff}")
            return False

    print("Gradient check PASSED!")
    return True
