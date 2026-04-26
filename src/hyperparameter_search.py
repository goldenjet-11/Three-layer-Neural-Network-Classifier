import numpy as np
import itertools
from typing import Dict, List, Tuple, Any
from .model import MLPClassifier
from .optimizer import SGD, LearningRateScheduler, EarlyStopping
from .trainer import Trainer

class HyperparameterSearch:
    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        input_dim: int,
        output_dim: int
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.results = []

    def grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        epochs: int = 50,
        batch_size: int = 64,
        print_every: int = 20
    ) -> Dict[str, Any]:
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        all_combinations = list(itertools.product(*param_values))

        print(f"Starting Grid Search with {len(all_combinations)} combinations...")
        print(f"Parameters: {param_grid}\n")

        best_score = 0.0
        best_params = None
        best_history = None

        for idx, combo in enumerate(all_combinations):
            params = dict(zip(param_names, combo))

            print(f"[{idx+1}/{len(all_combinations)}] Testing: {params}")

            score, history = self._train_with_params(
                params, epochs, batch_size, print_every
            )

            self.results.append({
                'params': params,
                'val_accuracy': score,
                'history': history
            })

            if score > best_score:
                best_score = score
                best_params = params
                best_history = history
                print(f"  -> New best! Val Acc: {score:.4f}")

        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_history': best_history,
            'all_results': self.results
        }

    def random_search(
        self,
        param_distributions: Dict[str, List[Any]],
        n_trials: int = 20,
        epochs: int = 50,
        batch_size: int = 64,
        print_every: int = 20
    ) -> Dict[str, Any]:
        print(f"Starting Random Search with {n_trials} trials...")
        print(f"Distributions: {param_distributions}\n")

        best_score = 0.0
        best_params = None
        best_history = None

        np.random.seed(42)

        for trial in range(n_trials):
            params = {}
            for param_name, values in param_distributions.items():
                params[param_name] = values[np.random.randint(len(values))]

            print(f"[Trial {trial+1}/{n_trials}] Testing: {params}")

            score, history = self._train_with_params(
                params, epochs, batch_size, print_every
            )

            self.results.append({
                'params': params,
                'val_accuracy': score,
                'history': history
            })

            if score > best_score:
                best_score = score
                best_params = params
                best_history = history
                print(f"  -> New best! Val Acc: {score:.4f}")

        return {
            'best_params': best_params,
            'best_score': best_score,
            'best_history': best_history,
            'all_results': self.results
        }

    def _train_with_params(
        self,
        params: Dict[str, Any],
        epochs: int,
        batch_size: int,
        print_every: int
    ) -> Tuple[float, Dict]:
        hidden_dim = params.get('hidden_dim', 256)
        activation = params.get('activation', 'relu')
        reg_lambda = params.get('reg_lambda', 0.001)
        lr = params.get('learning_rate', 0.01)

        model = MLPClassifier(
            input_dim=self.input_dim,
            hidden_dim=hidden_dim,
            output_dim=self.output_dim,
            activation=activation,
            reg_lambda=reg_lambda
        )

        optimizer = SGD(lr=lr)
        lr_scheduler = LearningRateScheduler(
            initial_lr=lr,
            decay_type='step',
            decay_rate=0.5,
            decay_step=30
        )
        early_stopping = EarlyStopping(patience=15, mode='max')

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            early_stopping=early_stopping,
            print_every=print_every
        )

        history = trainer.train(
            self.X_train, self.y_train,
            self.X_val, self.y_val,
            epochs=epochs,
            batch_size=batch_size
        )

        return trainer.best_val_acc, history

    def print_results_summary(self):
        print("\n" + "=" * 80)
        print("HYPERPARAMETER SEARCH RESULTS SUMMARY")
        print("=" * 80)

        sorted_results = sorted(self.results, key=lambda x: x['val_accuracy'], reverse=True)

        print(f"\n{'Rank':<6} {'Val Acc':<10} {'Parameters'}")
        print("-" * 80)

        for rank, result in enumerate(sorted_results[:10], 1):
            print(f"{rank:<6} {result['val_accuracy']:<10.4f} {result['params']}")

        print("=" * 80 + "\n")

    def get_best_params(self) -> Dict[str, Any]:
        if not self.results:
            return None
        return max(self.results, key=lambda x: x['val_accuracy'])['params']
