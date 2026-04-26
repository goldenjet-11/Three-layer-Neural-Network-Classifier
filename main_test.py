import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.model import MLPClassifier
from src.evaluator import Evaluator
from src.visualization import plot_confusion_matrix, visualize_error_samples

def parse_args():
    parser = argparse.ArgumentParser(description='Test MLP Classifier on EuroSAT Dataset')

    parser.add_argument('--data_dir', type=str, default='EuroSAT_RGB',
                        help='Path to EuroSAT_RGB dataset directory')
    parser.add_argument('--model_path', type=str, default='saved_models/best_model.npz',
                        help='Path to trained model weights')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Directory to save test results')

    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden layer dimension (must match training)')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'sigmoid', 'tanh'],
                        help='Activation function (must match training)')
    parser.add_argument('--reg_lambda', type=float, default=0.001,
                        help='L2 regularization (must match training)')

    parser.add_argument('--max_errors', type=int, default=10,
                        help='Maximum number of error samples to visualize')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    print("=" * 60)
    print("MLP Classifier Testing on EuroSAT Dataset")
    print("=" * 60)

    print("\nLoading dataset...")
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
    print(f"  Test Samples: {info['test_size']}")

    X_test, y_test = data_loader.get_test()

    print("\nInitializing model...")
    model = MLPClassifier(
        input_dim=info['input_dim'],
        hidden_dim=args.hidden_dim,
        output_dim=info['num_classes'],
        activation=args.activation,
        reg_lambda=args.reg_lambda
    )

    if not os.path.exists(args.model_path):
        print(f"\nError: Model file not found at {args.model_path}")
        print("Please train a model first using main_train.py")
        sys.exit(1)

    print(f"\nLoading model from {args.model_path}...")
    model_data = np.load(args.model_path)
    model.set_params({key: model_data[key] for key in model_data.files})
    print("Model loaded successfully!")

    print("\nEvaluating on test set...")
    evaluator = Evaluator(model)
    results = evaluator.evaluate(X_test, y_test)

    evaluator.print_results()

    os.makedirs(args.results_dir, exist_ok=True)

    print("\nSaving confusion matrix...")
    plot_confusion_matrix(
        results['confusion_matrix'],
        save_path=os.path.join(args.results_dir, 'confusion_matrix.png')
    )

    if len(results['error_samples']) > 0:
        print("\nSaving error samples visualization...")
        visualize_error_samples(
            results['error_samples'],
            save_path=os.path.join(args.results_dir, 'error_samples.png'),
            max_samples=args.max_errors
        )

    print("\nSaving error analysis report...")
    error_report_path = os.path.join(args.results_dir, 'error_analysis.txt')
    with open(error_report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("ERROR ANALYSIS REPORT\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"Total Test Samples: {X_test.shape[1]}\n")
        f.write(f"Correct Predictions: {X_test.shape[1] - len(results['error_samples'])}\n")
        f.write(f"Incorrect Predictions: {len(results['error_samples'])}\n")
        f.write(f"Test Accuracy: {results['accuracy']:.4f}\n\n")

        f.write("-" * 60 + "\n")
        f.write("MISCLASSIFIED SAMPLES\n")
        f.write("-" * 60 + "\n\n")

        for i, sample in enumerate(results['error_samples'][:20]):
            f.write(f"[{i+1}] Index: {sample['index']}\n")
            f.write(f"    True Label: {sample['true_label']}\n")
            f.write(f"    Predicted: {sample['predicted_label']}\n\n")

    print(f"Error analysis saved to {error_report_path}")

    print("\n" + "=" * 60)
    print("Testing finished successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main()
