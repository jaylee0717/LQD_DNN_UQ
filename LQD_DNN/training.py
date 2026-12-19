"""Data preparation, simpleQQ fitting and ordered validation searches."""
import gc
import itertools
import time

import numpy as np
from keras.callbacks import EarlyStopping
from keras.models import Model
from sklearn.model_selection import train_test_split

from .models import get_model_simpleQQ


def reformat_data(X_centered_list, y_centered, p_grid=None):
    """
    Reformats the input data into the required shapes for Keras model training.

    Inputs:
        X_centered_list: List of M numpy arrays, each of shape (N, K, 1).
        y_centered: Numpy array of shape (N, K, 1).
        p_grid: Numpy array of shape (K,) representing the quantile grid. If None, a default grid will be created.

    Returns:
        inputs_formatted: List of Keras input arrays [p_k, cov_1, cov_2, ...],
                          where each array is of shape (N, K, 1).
        y_formatted: Numpy array of shape (N, K, 1) for the target.
    """
    n_samples = y_centered.shape[0]
    K = y_centered.shape[1]

    # Handle X: Convert 3D array to list, or ensure list items have correct shape
    if isinstance(X_centered_list, np.ndarray) and len(X_centered_list.shape) == 3:
        M = X_centered_list.shape[1] # Assumes shape (N, M, K)
        X_list = [X_centered_list[:, m, :].reshape(n_samples, K, 1) for m in range(M)]

    elif isinstance(X_centered_list, list):
        # Safety check: Force (N, K, 1) just in case raw (N, K) arrays are passed
        X_list = [X_m.reshape(n_samples, K, 1) if len(X_m.shape) == 2 else X_m
                  for X_m in X_centered_list]
    else:
        raise ValueError("X_centered_list must be a list of arrays or a 3D numpy array.")

    # Handle y: ensure it has the trailing channel dimension (N, K, 1)
    if len(y_centered.shape) == 2:
        y_formatted = y_centered.reshape(n_samples, K, 1)
    else:
        y_formatted = y_centered

    # Create the Quantile Grid (p_k)
    if p_grid is None:
        grid = np.linspace(0.001, 0.999, K)
    else:
        grid = p_grid
    p_k = np.tile(grid, (n_samples, 1)).reshape(n_samples, K, 1)

    # Combine into final Keras input list: [p_k, cov_1, cov_2, ...]
    inputs_formatted = [p_k] + X_list

    return inputs_formatted, y_formatted


def prepare_train_test_data(X_centered_list, y_centered, test_size, random_state=42):
    """
    Formats bulk data via `reformat_data` and splits it for training/testing.
    Inputs:
        X_centered_list: List of M numpy arrays, each of shape (N_total, K, 1).
        y_centered: Numpy array of shape (N_total, K, 1).
        test_size: Proportion of the data to reserve for out-of-sample testing.

    Returns:
        tuple: (inputs_train, y_train, inputs_test, y_test)

    """
    # Standardize the data shapes and build the p_k grid
    inputs_full, y_full = reformat_data(X_centered_list, y_centered)

    # Split
    split_results = train_test_split(*inputs_full, y_full,
                                     test_size=test_size,
                                     random_state=random_state)

    # Even indices are train arrays, odd indices are test arrays
    y_train = split_results[-2]
    y_test = split_results[-1]
    inputs_train = list(split_results[:-2:2])
    inputs_test = list(split_results[1:-2:2])

    return inputs_train, y_train, inputs_test, y_test


def train_model(inputs_train, y_train, dropout_p, l2_reg, activation, depth, mc,
                hidden_dim=128, loss='mse', max_epochs=1000, batch_size=64,
                patience=20, verbose=0,
                extra_callbacks=None):
    """
    Trains the simpleQQ model with early stopping and returns the trained model,
    an alpha extractor model, and the training history.

    Parameters:
    - inputs_train: List of Keras input arrays [p_k, cov_1, cov_2, ...], each of shape (N_train, K, 1).
    - y_train: Numpy array of shape (N_train, K, 1)
    - dropout_p: float, Dropout probability
    - l2_reg: float, L2 regularization strength
    - activation: str or list of str, Activation function(s) for the hidden layers.
    - depth: int, Number of hidden layers in each alpha block
    - mc: bool, Boolean indicating whether to use Monte Carlo dropout (True) or standard dropout (False)
    - hidden_dim: int, Number of neurons in each hidden layer
    - loss: str or callable, Loss function for training
    - max_epochs: int, Maximum number of training epochs
    - batch_size: int, Size of training batches
    - patience: int, Number of epochs with no improvement after which training will be stopped
    - verbose: int, Verbosity mode (0 = silent, 1 = progress bar, 2 = one line per epoch)
    - extra_callbacks: list of Keras callbacks to include in addition to early stopping

    Returns:
    - model: Trained Keras model
    - alpha_extractor: Keras model that extracts the alpha outputs for each covariate
    - history: Keras History object containing training metrics and loss values
    """
    K = inputs_train[0].shape[1]
    M = len(inputs_train) - 1

    model = get_model_simpleQQ(n_grid=K, n_covariates=M, dropout_p=dropout_p,
                               hidden_dim=hidden_dim, l2_reg=l2_reg,
                               activation=activation, depth=depth, loss=loss, mc=mc)

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    # Combine early stopping with any user-supplied callbacks
    callbacks = [early_stopping]
    if extra_callbacks is not None:
        callbacks.extend(extra_callbacks)

    history = model.fit(
        x=inputs_train,
        y=y_train,
        epochs=max_epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=verbose
    )

    alpha_layer_names = [f'alpha_{i}_out' for i in range(M)]
    alpha_outputs = [model.get_layer(name).output for name in alpha_layer_names]
    alpha_extractor = Model(inputs=model.input, outputs=alpha_outputs)

    return model, alpha_extractor, history


def split_center_and_format(p, X, y, mu, test_fraction, seed, *, formatter=reformat_data):
    """Center both splits using training means and preserve the true mean."""
    n = len(y)
    rng = np.random.default_rng(seed)
    ids = rng.permutation(n)
    n_test = max(1, int(round(n * test_fraction)))
    test_idx, train_idx = ids[:n_test], ids[n_test:]
    Xtrain, ytrain, ytest = X[train_idx], y[train_idx], y[test_idx]
    Xmean = Xtrain.mean(axis=0, keepdims=True)
    ymean = ytrain.mean(axis=0, keepdims=True)
    train_inputs, train_targets = formatter(Xtrain - Xmean, ytrain - ymean, p)
    test_inputs, test_targets = formatter(X[test_idx] - Xmean, ytest - ymean, p)
    return dict(train_inputs=train_inputs, train_y=train_targets,
                test_inputs=test_inputs, test_y=test_targets,
                y_test=ytest, mu_test=mu[test_idx], ymean=ymean.reshape(-1),
                train_idx=train_idx, test_idx=test_idx)


def dnn_data(part, p, *, formatter=reformat_data):
    """Keep the study grid and the three simpleQQ branches (1, z, psi_X)."""
    psi_x = part["psi_x"].astype("float32")
    covariates = [
        np.ones_like(psi_x),
        np.broadcast_to(part["z"][:, None], psi_x.shape).astype("float32"),
        psi_x,
    ]
    return formatter(
        covariates, part["psi_y"].astype("float32"), p_grid=p.astype("float32")
    )


def _grid_search(x, y, candidates, *, fit_options, seed_for_trial=None,
                 on_trial=None, keep_best=False, ignore_nan=False, fit_fn=None):
    """Search in caller order. Each candidate is (depth, activation, dropout, L2).

    The original public tuner retains the best model. Simulation studies refit
    from scratch and release each candidate. Section 3.1 requests per-trial timing and
    nanmin. Section 3.2 uses min and skips nonfinite scores.
    """
    import tensorflow as tf

    fit = train_model if fit_fn is None else fit_fn
    best_loss = float("inf")
    best_params, best_fit, trials = {}, (None, None, None), []
    for j, (depth, activation, dropout, l2) in enumerate(candidates):
        if keep_best:
            print(f"Testing L2: {l2}, Dropout: {dropout}, Activation: {activation}, Depth: {depth}")
        else:
            tf.keras.backend.clear_session()
            if seed_for_trial is not None:
                tf.keras.utils.set_random_seed(seed_for_trial(j))
        if on_trial is not None:
            start = time.perf_counter()
        model = extractor = history = None
        try:
            model, extractor, history = fit(
                x, y, depth=depth, activation=[activation] if keep_best else activation,
                dropout_p=dropout, l2_reg=l2, mc=True, verbose=0, **fit_options
            )
            if keep_best:
                score = min(history.history["val_loss"])
            elif ignore_nan:
                values = history.history.get("val_loss", [])
                if not values or not np.any(np.isfinite(values)):
                    raise RuntimeError("No finite validation losses from train_model")
                score = float(np.nanmin(values))
            else:
                score = float(np.min(history.history["val_loss"]))

            if on_trial is not None:
                elapsed = time.perf_counter() - start
            params = dict(depth=depth, dropout_p=dropout, l2_reg=l2)
            if not keep_best:
                trial = dict(params, val_loss=score)
                trials.append(trial)
                if on_trial is not None:
                    on_trial(j, trial, len(history.history.get("loss", [])), elapsed)

            if score < best_loss and (keep_best or ignore_nan or np.isfinite(score)):
                best_loss = score
                best_params = params
                if keep_best:
                    best_params = dict(l2_reg=l2, dropout_p=dropout, activation=activation, depth=depth)
                    best_fit = (model, extractor, history)
        finally:
            if not keep_best:
                del model, extractor, history
                tf.keras.backend.clear_session()
                gc.collect()
    return best_params, best_loss, trials, best_fit


def tune_hyperparameters(
    x_train, y_train, depths=[3, 4, 5], activations=["relu"],
    l2_candidates=[1e-5, 1e-6], dropout_candidates=[0.05, 0.1],
    max_epochs=1000, hidden_dim=128, batch_size=64, **train_kwargs
):
    """Original public API with its original grid order and five return values."""
    candidates = ((d, a, p, l2) for d, a, l2, p in
                  itertools.product(depths, activations, l2_candidates, dropout_candidates))
    options = dict(max_epochs=max_epochs, hidden_dim=hidden_dim, batch_size=batch_size,
                   loss='mse', **train_kwargs)
    params, loss, _, fitted = _grid_search(
        x_train, y_train, candidates, fit_options=options, keep_best=True
    )
    print(f"\nSearch complete. Best Val MSE: {loss}")
    print(f"Best Params: {params}")
    return (*fitted, params, loss)


def tune_dnn(inputs, y, *, depths, dropouts, l2s, seed, seed_step=1,
             activation="relu", hidden_dim=128, max_epochs=200, patience=20,
             batch_size=64, on_trial=None, ignore_nan=False, fit_fn=None):
    """Return parameters, ordered trials, and elapsed seconds.

    With on_trial(index, trial, epochs, seconds), the caller times the entire
    study and the third result is None. Seeds advance by seed_step per trial.
    """
    candidates = list(itertools.product(depths, (activation,), dropouts, l2s))
    options = dict(hidden_dim=hidden_dim, max_epochs=max_epochs,
                   patience=patience, batch_size=batch_size)
    start = time.perf_counter() if on_trial is None else None
    params, _, trials, _ = _grid_search(
        inputs, y, candidates, fit_options=options, seed_for_trial=lambda j: seed + seed_step*j,
        on_trial=on_trial, ignore_nan=ignore_nan, fit_fn=fit_fn,
    )
    if not params:
        raise RuntimeError("No finite DNN validation losses")
    return params, trials, time.perf_counter() - start if start is not None else None
