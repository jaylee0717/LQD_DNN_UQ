import tensorflow as tf
from keras import Input, Model
from keras.layers import Dense, Dropout, Multiply, Add, Lambda
from keras.regularizers import l2

def get_dropout(x, p=0.5, mc=False):
    training_flag = True if mc else None
    return Dropout(p)(x, training=training_flag)


def shift_grid(x, shift):
    """Shift a (batch, n_grid, 1) tensor along the grid axis with zero padding.

    shift > 0  brings p_{k+shift} to position k (right neighbor).
    shift < 0  brings p_{k+shift} to position k (left neighbor).
    """
    if shift == 0:
        return x
    if shift > 0:
        padded = tf.pad(x, [[0, 0], [0, shift], [0, 0]])
        return padded[:, shift:, :]
    else:
        s = -shift
        padded = tf.pad(x, [[0, 0], [s, 0], [0, 0]])
        return padded[:, :-s, :]


def get_model_windowedQQ(
        n_grid,        # K
        n_covariates,  # M
        hidden_dim,
        dropout_p,
        l2_reg,
        activation,
        depth,
        mc,
        w=1,
        loss='mse'):
    """
    Windowed varying-coefficient quantile regression (nearest-neighbor effects):

        psi_Y(p_k) = sum_m sum_{o=-w}^{w} alpha_{m,o}(p_k) * psi_{X,m}(p_{k+o}) + eps_k

    Each (covariate m, offset o) pair gets its OWN independent alpha MLP
    (3 MLPs per covariate when w=1). Each alpha block is conditioned on p_k only,
    matching the base alpha_block in models.py so the loss stays in the pure
    L2-regularized weight-norm form required for the MC Dropout <-> deep-GP
    equivalence to hold.
    """
    # Instantiate activations per layer
    if isinstance(activation, str):
        activation = [activation] * depth
    elif len(activation) < depth:
        activation = (activation * (depth // len(activation) + 1))[:depth]

    # Quantile grid input
    p_k = Input(shape=(n_grid, 1), name="quartile_values")

    # Covariate inputs (psi_x)
    covariates = []
    for i in range(n_covariates):
        cov = Input(shape=(n_grid, 1), name=f"cov_{i+1}")
        covariates.append(cov)

    def alpha_block(x, block_name):
        for i in range(depth):
            x = Dense(hidden_dim,
                      activation=activation[i % len(activation)],
                      kernel_regularizer=l2(l2_reg),
                      bias_regularizer=l2(l2_reg),
                      name=f'{block_name}_dense{i+1}')(x)
            x = get_dropout(x, dropout_p, mc)
        x = Dense(1, activation='linear',
                  kernel_regularizer=l2(l2_reg),
                  bias_regularizer=l2(l2_reg),
                  name=f'{block_name}_out')(x)
        return x

    offsets = list(range(-w, w + 1))   # w=1 -> [-1, 0, 1]

    contributions = []
    for m, cov in enumerate(covariates):
        for o in offsets:
            tag = 'diag' if o == 0 else (f'left{-o}' if o < 0 else f'right{o}')
            # alpha_{m,o}(p_k): independent MLP per (covariate, offset)
            alpha = alpha_block(p_k, block_name=f'alpha_{m}_{tag}')
            # psi_{X,m}(p_{k+o}): shifted covariate (deterministic, weight-free)
            cov_shift = Lambda(lambda t, s=o: shift_grid(t, s),
                               name=f'cov_shift_{m}_{tag}')(cov)
            contributions.append(
                Multiply(name=f'prod_{m}_{tag}')([alpha, cov_shift]))

    psi_y_pk = Add(name='psi_y')(contributions)

    inputs = [p_k] + covariates
    model = Model(inputs=inputs, outputs=psi_y_pk)
    model.compile(optimizer='adam', loss=loss, metrics=['mse'])
    return model


def get_model_simpleQQ(
    n_grid,       # 1, ..., K
    n_covariates,  # 1, ..., M 
    hidden_dim,
    dropout_p,
    l2_reg,
    activation,
    depth, 
    mc, 
    loss='mse'):
    """
    Build a simple quantile regression model with separate alpha blocks for each covariate.
    
    Parameters:
    - n_grid: int, Number of quantile values (K)
    - n_covariates: int, Number of covariates (M)
    - hidden_dim: int, Number of neurons in each hidden layer
    - dropout_p: float, Dropout probability
    - l2_reg: float, L2 regularization strength
    - activation: str or list of str, Activation function(s) for the hidden layers.
    - depth: int, Number of hidden layers in each alpha block
    - mc: bool, Boolean indicating whether to use Monte Carlo dropout (True) or standard dropout (False)
    - loss: str or callable, Loss function for training
    """

    # Quantile values input 
    p_k = Input(shape=(n_grid, 1), name="quartile_values")

    # Covariates psi_x
    covariates = []
    for i in range(n_covariates):
        cov = Input(shape=(n_grid, 1), name=f"cov_{i+1}")
        covariates.append(cov)

    # Alpha blocks (Separate networks for each covariate)
    # Instantiate activations for each layer in the block
    if isinstance(activation, str):
        activation = [activation] * depth
    elif len(activation) < depth:
        activation = (activation * (depth // len(activation) + 1))[:depth]
        
    def alpha_block(x, block_idx):
        for i in range(0, depth):
            x = Dense(hidden_dim, activation=activation[i % len(activation)], kernel_regularizer=l2(l2_reg), bias_regularizer=l2(l2_reg), name=f'alpha_{block_idx}_dense{i+1}')(x)
            x = get_dropout(x, dropout_p, mc)
        # Output Layer
        x = Dense(1, activation='linear', kernel_regularizer=l2(l2_reg), bias_regularizer=l2(l2_reg), name=f'alpha_{block_idx}_out')(x)
        return x

    alphas = []
    for i in range(n_covariates):
        alphas.append(alpha_block(p_k, i))

    # psi_y_pk = sum(covariate * alpha)
    multiplied_terms = [Multiply()([cov, alpha]) for cov, alpha in zip(covariates, alphas)]
    psi_y_pk = Add()(multiplied_terms)

    # Define and compile Model
    inputs = [p_k] + covariates
    model = Model(inputs=inputs, outputs=psi_y_pk)

    model.compile(optimizer='adam', loss=loss, metrics=['mse'])
    return model
