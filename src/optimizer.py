import numpy as np
from typing import Dict, Callable, Optional

class SGD:
    def __init__(
        self,
        lr: float = 0.01,
        momentum: float = 0.0,
        nesterov: bool = False,
        clip_grad: Optional[float] = None
    ):
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.clip_grad = clip_grad
        self.velocity = None

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        if self.velocity is None:
            self.velocity = {key[1:]: np.zeros_like(params[key[1:]]) for key in grads.keys()}

        for grad_key in grads.keys():
            param_key = grad_key[1:]

            if self.clip_grad is not None:
                grads[grad_key] = np.clip(grads[grad_key], -self.clip_grad, self.clip_grad)

            if self.momentum > 0:
                self.velocity[param_key] = self.momentum * self.velocity[param_key] - self.lr * grads[grad_key]

                if self.nesterov:
                    grads_update = self.momentum * self.velocity[param_key] - self.lr * grads[grad_key]
                else:
                    grads_update = self.velocity[param_key]

                params[param_key] += grads_update
            else:
                params[param_key] -= self.lr * grads[grad_key]

    def reset_velocity(self):
        self.velocity = None


class LearningRateScheduler:
    def __init__(
        self,
        initial_lr: float,
        decay_type: str = 'step',
        decay_rate: float = 0.5,
        decay_step: int = 30,
        min_lr: float = 1e-6
    ):
        self.initial_lr = initial_lr
        self.decay_type = decay_type.lower()
        self.decay_rate = decay_rate
        self.decay_step = decay_step
        self.min_lr = min_lr
        self.current_lr = initial_lr

    def step(self, epoch: int):
        if self.decay_type == 'step':
            self.current_lr = self.initial_lr * (self.decay_rate ** (epoch // self.decay_step))
        elif self.decay_type == 'exponential':
            self.current_lr = self.initial_lr * np.exp(-self.decay_rate * epoch)
        elif self.decay_type == 'cosine':
            import math
            self.current_lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * \
                              (1 + np.cos(np.pi * epoch / self.decay_step))
        elif self.decay_type == 'none':
            self.current_lr = self.initial_lr
        else:
            raise ValueError(f"Unknown decay type: {self.decay_type}")

        self.current_lr = max(self.current_lr, self.min_lr)
        return self.current_lr

    def get_lr(self) -> float:
        return self.current_lr


class EarlyStopping:
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode.lower()
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False

    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False
