#!/usr/bin/env python3
"""Tune a digit classifier with a fixed budget of 30 training runs."""
from pathlib import Path

import GPyOpt
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


SEED = 42
TARGET = 0.97
DOMAIN = [
    dict(name='width', type='discrete', domain=(32, 64, 96, 128)),
    dict(name='batch', type='discrete', domain=(32, 64, 128)),
    dict(name='log10_rate', type='continuous', domain=(-3, -1)),
    dict(name='log10_alpha', type='continuous', domain=(-6, -2)),
    dict(name='momentum', type='continuous', domain=(0.5, 0.95)),
]


def split_digits():
    """Divide the digits into stratified training, validation and test sets."""
    pixels, labels = load_digits(return_X_y=True)
    X, X_test, y, y_test = train_test_split(
        pixels / 16, labels, test_size=0.2, stratify=labels, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def train(params, trial, train_set, validation):
    """Save each new best epoch and stop after six epochs without progress."""
    width, batch, log_rate, log_alpha, momentum = params
    rate, alpha = 10 ** log_rate, 10 ** log_alpha
    model = MLPClassifier(
        hidden_layer_sizes=(int(width),), batch_size=int(batch), solver='sgd',
        learning_rate_init=rate, alpha=alpha, momentum=momentum,
        random_state=np.random.RandomState(SEED))
    checkpoint = Path('checkpoints') / (
        f'{trial:02d}_width{width:g}_batch{batch:g}_rate{rate:.6g}'
        f'_alpha{alpha:.6g}_momentum{momentum:.6g}.joblib')
    best = -1
    for epoch in range(1, 61):
        model.partial_fit(*train_set, classes=np.arange(10))
        accuracy = model.score(*validation)
        if accuracy > best:
            best, best_epoch = accuracy, epoch
            joblib.dump(model, checkpoint)
        elif epoch - best_epoch >= 6:
            break
    print(f'{checkpoint.name}: {best:.4%} at epoch {best_epoch}/{epoch}')
    return best, checkpoint


def main():
    """Minimize validation error and test the selected checkpoint once."""
    np.random.seed(SEED)
    train_set, validation, test_set = split_digits()
    Path('checkpoints').mkdir(exist_ok=True)
    checkpoints = []

    def objective(points):
        """Evaluate the single candidate supplied by GPyOpt."""
        accuracy, path = train(points[0], len(checkpoints) + 1,
                               train_set, validation)
        checkpoints.append(path)
        return 1 - accuracy

    search = GPyOpt.methods.BayesianOptimization(
        f=objective, domain=DOMAIN, acquisition_type='EI', exact_feval=True,
        initial_design_numdata=5, de_duplication=True)
    search.run_optimization(max_iter=25, report_file='bayes_opt.txt')
    search.plot_convergence(filename='convergence.png')
    winner = checkpoints[np.argmin(search.Y)]
    accuracy = 1 - search.fx_opt
    test_accuracy = joblib.load(winner).score(*test_set)
    with open('bayes_opt.txt', 'a', encoding='utf-8') as report:
        print(f'Best checkpoint: {winner}', file=report)
        print(f'Validation accuracy: {accuracy:.4%}', file=report)
        print(f'Target of {TARGET:.0%} met: {accuracy >= TARGET}', file=report)
        print(f'Test accuracy: {test_accuracy:.4%}', file=report)


if __name__ == '__main__':
    main()
