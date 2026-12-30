# Hyperparameter tuning

Files 0–2 build a noiseless Gaussian process using a radial basis kernel.
Prediction returns the mean and marginal **variance** at each test point.
Files 3–5 search a bounded grid for a minimum or maximum. The examples in
this project use the returned variance directly as the scale in expected
improvement. The optimizer stops when it proposes an observed point.

## Digit classifier experiment

Run `python3 /path/to/6-bayes_opt.py` from the directory where you want
the results. The experiment uses NumPy 1.25.2, SciPy 1.11.4, scikit-learn
1.5.0, joblib, Matplotlib, GPy 1.13.2 and GPyOpt 1.2.6. The digits dataset
ships with scikit-learn.

The search tests five random configurations and up to 25 proposals from
GPyOpt. Each run tunes hidden width, batch size, learning rate, L2 penalty
and momentum. The target is 97% validation accuracy. Only validation error
guides selection. The held-out test split is scored after selection.

The script writes the best model of each run under `checkpoints/`, a
convergence plot in `convergence.png` and a summary in `bayes_opt.txt`.
