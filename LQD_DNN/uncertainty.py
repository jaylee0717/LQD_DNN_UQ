import numpy as np


def sample_mc_dropout(model, inputs, num_passes=100, *, out=None):
    """Draw fitted means without residual noise. An output buffer sets storage precision."""
    if out is None:
        return np.stack([model(inputs, training=True).numpy()[..., 0]
                         for _ in range(num_passes)], axis=0)
    for i in range(num_passes):
        out[i] = model(inputs, training=True).numpy().reshape(out.shape[1:])
    return out


def get_uq_for_y_predictions(model, K, inputs_train, inputs_test, y_train, y_test, band_type="quantile", num_passes=100):
    """
    Runs MC Dropout to get the posterior mean and 95% credible intervals for y predictions

    Parameters:
    - model : Keras model for prediction
    - K : int, number of quantile grid points
    - inputs_train : list of Keras input arrays for training [p_k, cov_1, cov_2, ...]
    - inputs_test : list of Keras input arrays for testing [p_k, cov_1, cov_2, ...]
    - y_train : numpy array of shape (N_train, K, 1) for training targets
    - y_test : numpy array of shape (N_test, K, 1) for testing targets
    - band_type : str, "normal" for normal approximation or "quantile" for empirical quantiles
    - num_passes : int, number of MC passes for dropout

    Returns:
    - y_pred_mean : (N_test, K) mean predictions
    - y_pred_lower : (N_test, K) lower bound of 95% credible interval
    - y_pred_upper : (N_test, K) upper bound of 95% credible interval
    - mc_predictions : (num_passes, N_test, K) all MC predictions
    - total_predictions : (num_passes, N_test, K) all MC predictions with noise added (for quantile band)
    """
    n_train = y_train.shape[0]
    n_test = y_test.shape[0]
    # Ensure y_train is 2D for easier MSE broadcasting: (N_train, K)
    y_train_2d = y_train.reshape(n_train, K)

    # 1. Estimate the data noise variance (tau^2) from training set
    train_mc_preds = sample_mc_dropout(
        model, inputs_train, num_passes, out=np.zeros((num_passes, n_train, K))
    )
    y_train_mean = np.mean(train_mc_preds, axis=0) # (n_train,K)
    tau_sq_hat = np.mean((y_train_2d - y_train_mean)**2, axis=0) # (K,)
    tau_sq_hat = np.clip(tau_sq_hat, 1e-8, None) # Clip

    # 2. Monte Carlo Inference Loop
    mc_predictions = sample_mc_dropout(
        model, inputs_test, num_passes, out=np.zeros((num_passes, n_test, K))
    )
    y_pred_mean = np.mean(mc_predictions, axis=0)
    mc_variance = np.var(mc_predictions, axis=0)

    if band_type == "normal":
        total_variance = mc_variance + tau_sq_hat
        total_predictions = np.random.normal(loc=y_pred_mean, scale=np.sqrt(total_variance), size=mc_predictions.shape)

        y_pred_lower = y_pred_mean - 1.96 * np.sqrt(total_variance)
        y_pred_upper = y_pred_mean + 1.96 * np.sqrt(total_variance)

    elif band_type == "quantile":
        # Generate exact noise mapping to the specific tau^2 of that MC pass
        noise = np.random.normal(
            loc=0.0,
            scale=np.sqrt(tau_sq_hat),
            size=mc_predictions.shape
        )
        # Add matched noise to MC predictions to simulate total posterior distribution
        total_predictions = mc_predictions + noise

        y_pred_lower = np.percentile(total_predictions, 2.5, axis=0)
        y_pred_upper = np.percentile(total_predictions, 97.5, axis=0)

    return y_pred_mean, y_pred_lower, y_pred_upper, mc_predictions, total_predictions


def get_uq_for_alphas(alpha_extractor, K, M, dummy_pk=None, num_passes=100, type='quantile'):
    """
    Runs MC Dropout to get the posterior mean and 95% credible intervals for alphas.

    Parameters:
    - type: 'normal' (mean +/- 1.96 * std) or 'quantile' (2.5th and 97.5th percentiles)
    """
    print(f"Running {num_passes} MC passes to estimate Alpha uncertainty (type='{type}')...")

    # Create a single "dummy" input
    if dummy_pk is None:
        dummy_pk = np.linspace(0.001, 0.999, K).reshape(1, K, 1)
    dummy_covs = [np.zeros((1, K, 1)) for _ in range(M)]
    dummy_inputs = [dummy_pk] + dummy_covs

    # Generate the MC Samples
    mc_alpha_samples = {m: np.zeros((num_passes, K)) for m in range(M)}
    for i in range(num_passes):
        # Force dropout ON during inference
        sampled_alphas = alpha_extractor(dummy_inputs, training=True)

        # Handle Keras quirk: if M=1, it returns a tensor, not a list
        if M == 1:
            sampled_alphas = [sampled_alphas]

        # Extract the numpy arrays and flatten them to shape (K,)
        for m in range(M):
            mc_alpha_samples[m][i, :] = sampled_alphas[m].numpy().flatten()

    # Calculate Mean, Credible Intervals, and Significance
    alpha_uq_results = {}
    for m in range(M):
        samples_m = mc_alpha_samples[m] # Shape: (num_passes, K)

        mean_alpha = np.mean(samples_m, axis=0)

        if type == 'normal':
            std_alpha = np.std(samples_m, axis=0)
            lower_95 = mean_alpha - (1.96 * std_alpha)
            upper_95 = mean_alpha + (1.96 * std_alpha)
        elif type == 'quantile':
            lower_95 = np.percentile(samples_m, 2.5, axis=0)
            upper_95 = np.percentile(samples_m, 97.5, axis=0)
        else:
            raise ValueError(f"Unsupported type '{type}'. Choose 'normal' or 'quantile'.")

        is_significant = (lower_95 > 0) | (upper_95 < 0)

        alpha_uq_results[f"covariate_{m+1}"] = {
            'mean': mean_alpha,
            'lower': lower_95,
            'upper': upper_95,
            'significant': is_significant
        }

    return dummy_pk.flatten(), alpha_uq_results
