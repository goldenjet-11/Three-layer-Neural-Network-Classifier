import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.model import MLPClassifier
from src.optimizer import SGD, LearningRateScheduler, EarlyStopping
from src.trainer import Trainer
from src.visualization import plot_training_curves, visualize_first_layer_weights

def parse_args():
    parser = argparse.ArgumentParser(description='Train MLP Classifier on EuroSAT Dataset')

    parser.add_argument('--data_dir', type=str, default='EuroSAT_RGB',
                        help='Path to EuroSAT_RGB dataset directory')
    parser.add_argument('--save_dir', type=str, default='saved_models',
                        help='Directory to save trained models')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Directory to save results')

    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden layer dimension')
    parser.add_argument('--activation', type=str, default='relu',
                        choices=['relu', 'sigmoid', 'tanh'],
                        help='Activation function')
    parser.add_argument('--reg_lambda', type=float, default=0.001,
                        help='L2 regularization strength')

    parser.add_argument('--learning_rate', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--decay_type', type=str, default='step',
                        choices=['none', 'step', 'exponential', 'cosine'],
                        help='Learning rate decay type')
    parser.add_argument('--decay_rate', type=float, default=0.5,
                        help='Learning rate decay rate')
    parser.add_argument('--decay_step', type=int, default=30,
                        help='Learning rate decay step')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='Mini-batch size')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')

    parser.add_argument('--print_every', type=int, default=10,
                        help='Print frequency (epochs)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)

    print("=" * 60)
    print("MLP Classifier Training on EuroSAT Dataset")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Hidden Dimension: {args.hidden_dim}")
    print(f"  Activation: {args.activation}")
    print(f"  Regularization Lambda: {args.reg_lambda}")
    print(f"  Learning Rate: {args.learning_rate}")
    print(f"  Decay Type: {args.decay_type}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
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
    print(f"  Test Samples: {info['test_size']}")

    X_train, y_train = data_loader.get_train()
    X_val, y_val = data_loader.get_val()
    X_test, y_test = data_loader.get_test()

    print("\nInitializing model...")
    model = MLPClassifier(
        input_dim=info['input_dim'],
        hidden_dim=args.hidden_dim,
        output_dim=info['num_classes'],
        activation=args.activation,
        reg_lambda=args.reg_lambda
    )

    optimizer = SGD(lr=args.learning_rate)

    lr_scheduler = None
    if args.decay_type != 'none':
        lr_scheduler = LearningRateScheduler(
            initial_lr=args.learning_rate,
            decay_type=args.decay_type,
            decay_rate=args.decay_rate,
            decay_step=args.decay_step
        )

    early_stopping = EarlyStopping(patience=args.patience, mode='max')

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        early_stopping=early_stopping,
        print_every=args.print_every
    )

    print("\nStarting training...")
    print("-" * 60)

    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=os.path.join(args.save_dir, 'best_model.npz')
    )

    print("-" * 60)
    print(f"\nTraining completed!")
    print(f"Best Validation Accuracy: {trainer.best_val_acc:.4f}")

    os.makedirs(args.results_dir, exist_ok=True)

    print("\nSaving training curves...")
    plot_training_curves(
        history,
        save_path=os.path.join(args.results_dir, 'training_curves.png')
    )

    print("Saving first layer weight visualization...")
    weight_matrix = model.get_weight_matrix(layer=1)
    visualize_first_layer_weights(
        weight_matrix,
        save_path=os.path.join(args.results_dir, 'first_layer_weights.png'),
        max_neurons=64
    )

    print("\nEvaluating on test set...")
    test_preds = model.predict(X_test)
    test_labels = np.argmax(y_test, axis=0)
    test_acc = np.mean(test_preds == test_labels)
    print(f"Test Accuracy: {test_acc:.4f}")

    print("\n" + "=" * 60)
    print("Training finished successfully!")
    print(f"Model saved to: {os.path.join(args.save_dir, 'best_model.npz')}")
    print(f"Results saved to: {args.results_dir}/")
    print("=" * 60)


if __name__ == '__main__':
    main()
