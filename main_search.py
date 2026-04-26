import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.hyperparameter_search import HyperparameterSearch
from src.visualization import plot_hyperparameter_results

def parse_args():
    parser = argparse.ArgumentParser(description='Hyperparameter Search for MLP Classifier')

    parser.add_argument('--data_dir', type=str, default='EuroSAT_RGB',
                        help='Path to EuroSAT_RGB dataset directory')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Directory to save search results')

    parser.add_argument('--method', type=str, default='grid',
                        choices=['grid', 'random'],
                        help='Search method')
    parser.add_argument('--n_trials', type=int, default=20,
                        help='Number of trials for random search')

    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs for each trial')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Mini-batch size')

    parser.add_argument('--learning_rates', type=float, nargs='+',
                        default=[0.001, 0.01, 0.1],
                        help='Learning rates to search')
    parser.add_argument('--hidden_dims', type=int, nargs='+',
                        default=[128, 256, 512],
                        help='Hidden dimensions to search')
    parser.add_argument('--reg_lambdas', type=float, nargs='+',
                        default=[0.0001, 0.001, 0.01],
                        help='L2 regularization strengths to search')
    parser.add_argument('--activations', type=str, nargs='+',
                        default=['relu', 'tanh'],
                        choices=['relu', 'sigmoid', 'tanh'],
                        help='Activation functions to search')

    parser.add_argument('--print_every', type=int, default=20,
                        help='Print frequency (epochs)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    print("=" * 60)
    print("Hyperparameter Search for MLP Classifier")
    print("=" * 60)
    print(f"\nSearch Method: {args.method.upper()}")
    print(f"Epochs per trial: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print()

    print("Loading dataset...")
    data_loader = DataLoader(
        data_dir=args.data_dir,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        shuffle=True
    )
    data_loader.load_dataset()

    info = data_loader.get_dataset_info()
    print(f"\nDataset Info:")
    print(f"  Input Dimension: {info['input_dim']}")
    print(f"  Number of Classes: {info['num_classes']}")
    print(f"  Training Samples: {info['train_size']}")
    print(f"  Validation Samples: {info['val_size']}")

    X_train, y_train = data_loader.get_train()
    X_val, y_val = data_loader.get_val()

    param_grid = {
        'learning_rate': args.learning_rates,
        'hidden_dim': args.hidden_dims,
        'reg_lambda': args.reg_lambdas,
        'activation': args.activations
    }

    print(f"\nSearch Space:")
    for key, values in param_grid.items():
        print(f"  {key}: {values}")
    print()

    searcher = HyperparameterSearch(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        input_dim=info['input_dim'],
        output_dim=info['num_classes']
    )

    if args.method == 'grid':
        results = searcher.grid_search(
            param_grid=param_grid,
            epochs=args.epochs,
            batch_size=args.batch_size,
            print_every=args.print_every
        )
    else:
        results = searcher.random_search(
            param_distributions=param_grid,
            n_trials=args.n_trials,
            epochs=args.epochs,
            batch_size=args.batch_size,
            print_every=args.print_every
        )

    searcher.print_results_summary()

    os.makedirs(args.results_dir, exist_ok=True)

    print("\nSaving hyperparameter search results...")
    np.savez(
        os.path.join(args.results_dir, 'search_results.npz'),
        best_params=str(results['best_params']),
        best_score=results['best_score']
    )

    print(f"\nBest Hyperparameters Found:")
    print(f"  {results['best_params']}")
    print(f"  Validation Accuracy: {results['best_score']:.4f}")

    print("\n" + "=" * 60)
    print("Hyperparameter search finished successfully!")
    print(f"Results saved to: {args.results_dir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
