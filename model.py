"""
Adam Optimizer from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - moment_estimates
import torch

def moment_estimates(grads, beta1=0.9, beta2=0.999):
    """Compute Adam's first and second moments, with and without bias correction.

    Args:
        grads: Gradient tensor of shape (T, ...), where grads[t - 1]
            is the gradient at timestep t.
        beta1: Exponential decay rate for the first moment.
        beta2: Exponential decay rate for the second moment.

    Returns:
        A tuple (m, v, m_hat, v_hat). Each tensor has the same shape
        as grads, and row t - 1 contains the corresponding estimate
        at timestep t.
    """
    num_steps = grads.shape[0]

    # Handle an empty sequence of gradients.
    if num_steps == 0:
        empty = torch.empty_like(grads)
        return empty, empty.clone(), empty.clone(), empty.clone()

    # Initialize the first and second moments with zero tensors.
    m_t = torch.zeros_like(grads[0])
    v_t = torch.zeros_like(grads[0])

    m_values = []
    v_values = []
    m_hat_values = []
    v_hat_values = []

    for t in range(1, num_steps + 1):
        grad_t = grads[t - 1]

        # Update the exponential moving average of gradients.
        m_t = beta1 * m_t + (1.0 - beta1) * grad_t

        # Update the exponential moving average of squared gradients.
        v_t = beta2 * v_t + (1.0 - beta2) * grad_t.square()

        # Apply bias correction to both moving averages.
        m_hat_t = m_t / (1.0 - beta1**t)
        v_hat_t = v_t / (1.0 - beta2**t)

        # Store the estimates for the current timestep.
        m_values.append(m_t)
        v_values.append(v_t)
        m_hat_values.append(m_hat_t)
        v_hat_values.append(v_hat_t)

    # Stack the results along the timestep dimension.
    return (
        torch.stack(m_values),
        torch.stack(v_values),
        torch.stack(m_hat_values),
        torch.stack(v_hat_values)
    )

# Step 2 - adam_step
def adam_step(theta, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """Perform one Adam optimization step at timestep t.

    Args:
        theta: Current parameter tensor.
        grad: Gradient tensor at the current parameters.
        m: Previous first-moment estimate.
        v: Previous second-moment estimate.
        t: Current timestep, starting at 1.
        lr: Learning rate.
        beta1: Exponential decay rate for the first moment.
        beta2: Exponential decay rate for the second moment.
        eps: Small constant for numerical stability.

    Returns:
        A tuple (theta_new, m_new, v_new) containing the updated
        parameters and the new first and second moment estimates.
    """

    # Update the first moment (exponential moving average of gradients).
    m_new = beta1 * m + (1.0 - beta1) * grad

    # Update the second moment (exponential moving average of squared gradients).
    v_new = beta2 * v + (1.0 - beta2) * grad.square()

    # Correct the bias introduced by initializing the moments at zero.
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)

    # Update parameters using the bias-corrected moment estimates.
    theta_new = theta - lr * m_hat / (torch.sqrt(v_hat) + eps)

    return theta_new, m_new, v_new

# Step 3 - effective_steps
import math


def effective_steps(grads, lr=1e-3, beta1=0.9, beta2=0.999):
    """Calculate the absolute elementwise size of Adam's update at each timestep.

    The calculation uses bias-corrected moment estimates and epsilon = 0.
    Elements with zero second-moment estimates are assigned a step size of 0.

    Args:
        grads: Gradient tensor of shape (T, ...).
        lr: Learning rate.
        beta1: Exponential decay rate for the first moment.
        beta2: Exponential decay rate for the second moment.

    Returns:
        A tensor with the same shape as grads containing the
        absolute parameter update sizes at every timestep.
    """

    # Obtain the biased and bias-corrected moment estimates.
    _, _, m_hat, v_hat = moment_estimates(grads, beta1, beta2)

    # Identify elements with nonzero second-moment estimates.
    nonzero_mask = v_hat > 0

    # Replace zero denominators temporarily to avoid division by zero.
    safe_v_hat = torch.where(
        nonzero_mask,
        v_hat,
        torch.ones_like(v_hat)
    )

    # Calculate the absolute Adam update size (epsilon = 0).
    steps = lr * torch.abs(m_hat) / torch.sqrt(safe_v_hat)

    # Assign zero step size wherever the second moment is zero.
    return torch.where(
        nonzero_mask,
        steps,
        torch.zeros_like(steps)
    )


def step_bound(lr, beta1, beta2):
    """Calculate the theoretical upper bound on Adam's step size.

    Args:
        lr: Learning rate.
        beta1: Exponential decay rate for the first moment.
        beta2: Exponential decay rate for the second moment.

    Returns:
        The theoretical upper bound as a float.
    """

    # Calculate the terms used in the theoretical bound.
    numerator = 1.0 - beta1
    denominator = math.sqrt(1.0 - beta2)

    # Apply the paper's piecewise upper-bound formula.
    if numerator > denominator:
        return float(lr * numerator / denominator)

    return float(lr)

# Step 4 - Adam
class Adam(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        bias_correction=True
    ):
        """Initialize the Adam optimizer with the specified hyperparameters."""

        # Validate the hyperparameters.
        if lr < 0.0:
            raise ValueError("Learning rate must be non-negative.")

        if eps < 0.0:
            raise ValueError("Epsilon must be non-negative.")

        beta1, beta2 = betas

        if not 0.0 <= beta1 < 1.0:
            raise ValueError("beta1 must be in the range [0, 1).")

        if not 0.0 <= beta2 < 1.0:
            raise ValueError("beta2 must be in the range [0, 1).")

        # Store hyperparameters as parameter-group defaults.
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            bias_correction=bias_correction
        )

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one Adam optimization step for all parameters with gradients.

        Uses the paper's faster computation order, combining bias
        correction into a single scalar learning-rate adjustment.

        Args:
            closure: Optional closure that reevaluates the model and
                returns the loss.

        Returns:
            The loss returned by the closure, or None if no closure
            was provided.
        """

        # Evaluate the closure with gradients enabled, if provided.
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Iterate through all parameter groups.
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            bias_correction = group["bias_correction"]

            # Process each parameter in the current group.
            for p in group["params"]:

                # Skip parameters without gradients.
                if p.grad is None:
                    continue

                grad = p.grad

                if grad.is_sparse:
                    raise RuntimeError(
                        "Adam does not support sparse gradients."
                    )

                # Retrieve the optimizer state for this parameter.
                state = self.state[p]

                # Initialize state on the first optimization step.
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                # Retrieve the first and second moment estimates.
                m = state["m"]
                v = state["v"]

                # Increment the timestep.
                state["step"] += 1
                t = state["step"]

                # Update the first moment (gradient moving average).
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # Update the second moment (squared-gradient moving average).
                v.mul_(beta2).addcmul_(
                    grad, grad, value=1.0 - beta2
                )

                # Calculate the effective learning rate.
                if bias_correction:
                    alpha_t = (
                        lr
                        * math.sqrt(1.0 - beta2 ** t)
                        / (1.0 - beta1 ** t)
                    )
                else:
                    alpha_t = lr

                # Apply the Adam parameter update.
                denom = v.sqrt().add_(eps)

                p.addcdiv_(
                    m,
                    denom,
                    value=-alpha_t
                )

        return loss

# Step 5 - AdaGrad
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-2, eps=1e-10):
        """Initialize AdaGrad with the specified hyperparameters.

        Args:
            params: Iterable of parameters to optimize.
            lr: Learning rate.
            eps: Small constant for numerical stability.
        """

        if lr < 0.0:
            raise ValueError("Learning rate must be non-negative.")

        if eps < 0.0:
            raise ValueError("Epsilon must be non-negative.")

        # Store hyperparameters as parameter-group defaults.
        defaults = dict(
            lr=lr,
            eps=eps
        )

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one AdaGrad optimization step.

        Accumulates squared gradients and updates each parameter using
        the square root of its accumulated squared-gradient sum.

        Args:
            closure: Optional closure that reevaluates the model
                and returns the loss.

        Returns:
            The loss returned by the closure, or None if no closure
            was provided.
        """

        # Evaluate the closure with gradients enabled, if provided.
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Iterate through all parameter groups.
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]

            # Process each parameter in the current group.
            for p in group["params"]:

                # Skip parameters without gradients.
                if p.grad is None:
                    continue

                grad = p.grad

                if grad.is_sparse:
                    raise RuntimeError(
                        "AdaGrad does not support sparse gradients."
                    )

                # Retrieve the optimizer state for this parameter.
                state = self.state[p]

                # Initialize the accumulated squared-gradient sum.
                if len(state) == 0:
                    state["sum"] = torch.zeros_like(p)

                # Accumulate the squared gradients.
                state["sum"].addcmul_(
                    grad,
                    grad,
                    value=1.0
                )

                # Compute the denominator.
                std = state["sum"].sqrt().add_(eps)

                # Update the parameters.
                p.addcdiv_(
                    grad,
                    std,
                    value=-lr
                )

        return loss

# Step 6 - AdaMax
class AdaMax(torch.optim.Optimizer):
    def __init__(self, params, lr=2e-3, betas=(0.9, 0.999), eps=1e-8):
        """Initialize AdaMax with the specified hyperparameters.

        Args:
            params: Iterable of parameters to optimize.
            lr: Learning rate.
            betas: Coefficients for the first moment and infinity norm.
            eps: Small constant for numerical stability.
        """

        # Validate the hyperparameters.
        if lr < 0.0:
            raise ValueError("Learning rate must be non-negative.")

        if eps < 0.0:
            raise ValueError("Epsilon must be non-negative.")

        beta1, beta2 = betas

        if not 0.0 <= beta1 < 1.0:
            raise ValueError("beta1 must be in the range [0, 1).")

        if not 0.0 <= beta2 < 1.0:
            raise ValueError("beta2 must be in the range [0, 1).")

        # Store hyperparameters as parameter-group defaults.
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps
        )

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform one AdaMax optimization step.

        Updates the first moment and the exponentially weighted
        infinity norm before updating the model parameters.

        Args:
            closure: Optional closure that reevaluates the model
                and returns the loss.

        Returns:
            The loss returned by the closure, or None if no closure
            was provided.
        """

        # Evaluate the closure with gradients enabled, if provided.
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Iterate through all parameter groups.
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            # Process each parameter in the current group.
            for p in group["params"]:

                # Skip parameters without gradients.
                if p.grad is None:
                    continue

                grad = p.grad

                if grad.is_sparse:
                    raise RuntimeError(
                        "AdaMax does not support sparse gradients."
                    )

                # Retrieve the optimizer state for this parameter.
                state = self.state[p]

                # Initialize the state on the first update.
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["u"] = torch.zeros_like(p)

                # Retrieve the first moment and infinity norm.
                m = state["m"]
                u = state["u"]

                # Increment the timestep.
                state["step"] += 1
                t = state["step"]

                # Update the first moment (exponential moving average).
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # Update the exponentially weighted infinity norm.
                u.mul_(beta2)
                u.copy_(torch.maximum(u, grad.abs()))

                # Calculate the bias-corrected learning rate.
                alpha_t = lr / (1.0 - beta1 ** t)

                # Add epsilon for numerical stability.
                denom = u + eps

                # Update the model parameters.
                p.addcdiv_(
                    m,
                    denom,
                    value=-alpha_t
                )

        return loss

# Step 7 - ParameterAverage
class ParameterAverage:
    def __init__(self, params, beta=0.999):
        """Initialize an exponential moving average of model parameters.

        Args:
            params: Iterable of model parameters.
            beta: Exponential decay rate for the moving average.
        """

        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in the range [0, 1).")

        # Store the parameters as a list.
        self.params = list(params)

        # Store the decay rate and initialize the timestep.
        self.beta = beta
        self.t = 0

        # Maintain one zero-initialized moving average per parameter.
        # This public attribute is also accessed by Deep-ML's tests.
        self.avg = [
            torch.zeros_like(p) for p in self.params
        ]

    @torch.no_grad()
    def update(self):
        """Update the exponential moving average of each parameter."""

        # Increment the timestep.
        self.t += 1

        # Update the moving average of every parameter.
        for avg, param in zip(self.avg, self.params):
            avg.mul_(self.beta).add_(
                param,
                alpha=1.0 - self.beta
            )

    @torch.no_grad()
    def averaged(self):
        """Return bias-corrected parameter averages as new tensors."""

        # Return copies of the averages before any updates.
        if self.t == 0:
            return [avg.clone() for avg in self.avg]

        # Calculate the bias-correction factor.
        correction = 1.0 - self.beta ** self.t

        # Return bias-corrected copies without modifying stored averages.
        return [
            avg / correction for avg in self.avg
        ]

# Step 8 - make_sparse_bow
def make_sparse_bow(n, d=2000, words=30, seed=0):
    """Generate synthetic binary bag-of-words data with Zipf word frequencies.

    Features are generated by sampling word IDs with replacement.
    Labels are generated using a logistic model with randomly sampled
    word weights.

    Args:
        n: Number of documents.
        d: Vocabulary size (number of features).
        words: Number of word draws per document.
        seed: Random seed for reproducibility.

    Returns:
        A tuple (X, y), where:
            X: Float32 binary feature tensor of shape (n, d).
            y: Float32 binary label tensor of shape (n,).
    """

    # Create a dedicated random generator for reproducibility.
    g = torch.Generator().manual_seed(seed)

    # Step 1: Generate normalized Zipf's law word probabilities.
    word_ids = torch.arange(d, dtype=torch.float32)

    probs = 1.0 / (word_ids + 1.0).pow(1.1)
    probs = probs / probs.sum()

    # Step 2: Sample word IDs for every document with replacement.
    # Each row contains 'words' sampled word IDs.
    sampled_words = torch.multinomial(
        probs.expand(n, -1),
        num_samples=words,
        replacement=True,
        generator=g
    )

    # Construct binary bag-of-words features.
    # Repeated occurrences of a word are represented by 1, not counts.
    X = torch.zeros((n, d), dtype=torch.float32)
    X.scatter_(1, sampled_words, 1.0)

    # Step 3: Generate true word weights and calculate centered logits.
    w = 2.0 * torch.randn(d, generator=g)

    logits = X @ w
    logits = logits - logits.mean()

    # Step 4: Generate binary labels using sigmoid probabilities.
    probabilities = torch.sigmoid(logits)

    y = (
        torch.rand(n, generator=g) < probabilities
    ).float()

    return X, y

# Step 9 - train_curve
def train_curve(
    model_fn,
    make_opt,
    X,
    y,
    loss_fn,
    steps,
    batch_size=128,
    seed=0,
    lr_decay=False
):
    """Train a model using seeded initialization and reproducible minibatches.

    Args:
        model_fn: Function that creates and returns a new model.
        make_opt: Function that creates an optimizer from model parameters.
        X: Input feature tensor.
        y: Target label tensor.
        loss_fn: Loss function used for training.
        steps: Number of training iterations.
        batch_size: Number of samples per minibatch.
        seed: Random seed for reproducibility.
        lr_decay: Whether to decay the learning rate by 1/sqrt(t).

    Returns:
        A tuple (model, losses), containing the trained model and
        a list of scalar loss values recorded at every training step.
    """

    # Set the global random seed before model initialization.
    # This ensures every optimizer starts with identical model weights.
    torch.manual_seed(seed)

    # Initialize the model and optimizer.
    model = model_fn()
    opt = make_opt(model.parameters())

    # Keep the model in training mode (important for dropout).
    model.train()

    # Save the initial learning rate of every parameter group.
    initial_lrs = [
        group["lr"] for group in opt.param_groups
    ]

    # Create a separate generator for reproducible minibatch sampling.
    g = torch.Generator().manual_seed(seed)

    # Store the training loss at every iteration.
    losses = []

    # Perform the requested number of training steps.
    for t in range(1, steps + 1):

        # Apply optional learning-rate decay.
        if lr_decay:
            for group, initial_lr in zip(opt.param_groups, initial_lrs):
                group["lr"] = initial_lr / math.sqrt(t)

        # Sample minibatch indices with replacement.
        # Every optimizer using the same seed receives identical minibatches.
        idx = torch.randint(
            0,
            len(X),
            (batch_size,),
            generator=g
        )

        # Compute predictions and the minibatch loss.
        predictions = model(X[idx])
        loss = loss_fn(predictions, y[idx])

        # Record the loss as a Python float.
        losses.append(loss.item())

        # Clear previously accumulated gradients.
        opt.zero_grad()

        # Compute gradients through backpropagation.
        loss.backward()

        # Update model parameters.
        opt.step()

    return model, losses

# Step 10 - best_of_grid
def full_loss(model, X, y, loss_fn):
    """Evaluate the loss over the entire dataset without computing gradients.

    The model is temporarily switched to evaluation mode, disabling
    dropout and other training-specific behavior. Its original mode
    is restored after evaluation.

    Args:
        model: PyTorch model to evaluate.
        X: Complete input feature tensor.
        y: Complete target tensor.
        loss_fn: Loss function used for evaluation.

    Returns:
        The full-dataset loss as a Python float.
    """

    # Remember the model's original training/evaluation mode.
    was_training = model.training

    try:
        # Disable training-specific behavior such as dropout.
        model.eval()

        # Evaluate without constructing an autograd computation graph.
        with torch.no_grad():
            loss = loss_fn(model(X), y)

        # Convert the loss to a Python float.
        return float(loss.item()) if isinstance(loss, torch.Tensor) else float(loss)

    finally:
        # Restore the model's original mode, even if evaluation fails.
        model.train(was_training)


def best_of_grid(
    model_fn,
    make_opt,
    lrs,
    X,
    y,
    loss_fn,
    steps,
    batch_size=128,
    seed=0,
    lr_decay=False
):
    """Find the best learning rate for an optimizer using a learning-rate grid.

    Each learning rate is evaluated using the same initial model weights
    and the same sequence of minibatches.

    Args:
        model_fn: Function that creates a new model.
        make_opt: Function that creates an optimizer using
            make_opt(params, lr).
        lrs: Iterable of candidate learning rates.
        X: Input feature tensor.
        y: Target tensor.
        loss_fn: Loss function used for training and evaluation.
        steps: Number of training iterations.
        batch_size: Number of samples per minibatch.
        seed: Random seed for reproducibility.
        lr_decay: Whether to apply learning-rate decay.

    Returns:
        A tuple (best_lr, best_score, scores), where:
            best_lr: Learning rate with the lowest evaluation loss.
            best_score: Lowest evaluation loss.
            scores: Dictionary mapping each learning rate to its score.
                    Non-finite scores are treated as infinity.
    """

    # Store the evaluation score for each learning rate.
    scores = {}

    # Initialize the best result.
    best_lr = None
    best_score = math.inf

    # Evaluate every candidate learning rate.
    for lr in lrs:

        # Train a fresh model with the current learning rate.
        # train_curve resets the random seed, ensuring identical
        # initialization and minibatch sequences across experiments.
        model, _ = train_curve(
            model_fn,
            lambda params, lr=lr: make_opt(params, lr),
            X,
            y,
            loss_fn,
            steps,
            batch_size=batch_size,
            seed=seed,
            lr_decay=lr_decay
        )

        # Evaluate the trained model on the complete dataset.
        score = full_loss(model, X, y, loss_fn)

        # Treat NaN and infinite scores as infinitely bad.
        if not math.isfinite(score):
            score = math.inf

        # Record the score for this learning rate.
        scores[lr] = score

        # Update the best result.
        # Using strict comparison preserves the first learning rate
        # when multiple learning rates produce identical scores.
        if best_lr is None or score < best_score:
            best_lr = lr
            best_score = score

    return best_lr, best_score, scores

# Step 11 - compare_optimizers
# Map optimizer names to their corresponding constructors.
# The order of this dictionary determines the default comparison order.

OPTIMIZERS = {
    "Adam": lambda params, lr: Adam(params, lr=lr),

    "AdaGrad": lambda params, lr: AdaGrad(params, lr=lr),

    "RMSProp": lambda params, lr: torch.optim.RMSprop(
        params,
        lr=lr,
        alpha=0.99
    ),

    "SGD Nesterov": lambda params, lr: torch.optim.SGD(
        params,
        lr=lr,
        momentum=0.9,
        nesterov=True
    )
}


def compare_optimizers(
    model_fn,
    X,
    y,
    loss_fn,
    lrs,
    steps,
    names=None,
    adam_decay=False,
    batch_size=128,
    seed=0
):
    """Compare optimizers using independently tuned learning rates.

    Each optimizer is evaluated using the same model initialization,
    training data, learning-rate grid, and minibatch sequence.

    Args:
        model_fn: Function that creates a new model.
        X: Input feature tensor.
        y: Target label tensor.
        loss_fn: Loss function used during training and evaluation.
        lrs: Candidate learning rates to evaluate.
        steps: Number of training iterations.
        names: Names of optimizers to compare. Uses all available
            optimizers in dictionary order if None.
        adam_decay: Whether to apply 1/sqrt(t) learning-rate decay
            to Adam only.
        batch_size: Number of samples per minibatch.
        seed: Random seed for reproducibility.

    Returns:
        A dictionary mapping each optimizer name to its
        (best_learning_rate, best_score) tuple.
    """

    # Use all optimizers in their predefined order if names is None.
    if names is None:
        names = list(OPTIMIZERS.keys())

    # Store the best result for each optimizer.
    results = {}

    # Compare each requested optimizer.
    for name in names:

        # Retrieve the optimizer constructor.
        if name not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer: {name}")

        make_opt = OPTIMIZERS[name]

        # Apply learning-rate decay only to Adam when requested.
        use_decay = (name == "Adam" and adam_decay)

        # Find the best learning rate using the existing grid-search function.
        best_lr, best_score, _ = best_of_grid(
            model_fn,
            make_opt,
            lrs,
            X,
            y,
            loss_fn,
            steps,
            batch_size=batch_size,
            seed=seed,
            lr_decay=use_decay
        )

        # Store the best learning rate and corresponding evaluation score.
        results[name] = (best_lr, best_score)

    return results

# Step 12 - bias_correction_sweep
def bias_correction_sweep(
    model_fn,
    X,
    y,
    loss_fn,
    beta2s,
    lrs,
    steps,
    beta1=0.9,
    batch_size=128,
    seed=0
):
    """Compare Adam with and without bias correction.

    Evaluates every combination of beta2, learning rate, and
    bias-correction setting.

    Args:
        model_fn: Function that creates a new model.
        X: Input feature tensor.
        y: Target tensor.
        loss_fn: Loss function used for training and evaluation.
        beta2s: Iterable of beta2 values to evaluate.
        lrs: Iterable of learning rates to evaluate.
        steps: Number of training iterations per experiment.
        beta1: Exponential decay rate for the first moment.
        batch_size: Number of samples per minibatch.
        seed: Random seed for reproducibility.

    Returns:
        A dictionary mapping (beta2, lr, corrected) to
        (worst, final), where:

            worst: Largest minibatch loss, or math.inf if any
                   training loss is non-finite.

            final: Full-dataset evaluation loss after training.
    """

    # Store the results of every experiment.
    results = {}

    # Iterate through beta2 values.
    for beta2 in beta2s:

        # Iterate through candidate learning rates.
        for lr in lrs:

            # Compare Adam with and without bias correction.
            for corrected in (True, False):

                # Construct the Adam optimizer with the current settings.
                make_opt = lambda params: Adam(
                    params,
                    lr=lr,
                    betas=(beta1, beta2),
                    bias_correction=corrected
                )

                # Train the model using the reproducible training loop.
                model, losses = train_curve(
                    model_fn,
                    make_opt,
                    X,
                    y,
                    loss_fn,
                    steps,
                    batch_size=batch_size,
                    seed=seed
                )

                # Determine the worst minibatch loss.
                # Any non-finite loss makes the worst score infinite.
                if losses and all(math.isfinite(loss) for loss in losses):
                    worst = max(losses)
                else:
                    worst = math.inf

                # Evaluate the trained model on the complete dataset.
                final = full_loss(
                    model,
                    X,
                    y,
                    loss_fn
                )

                # Store results using the required tuple as the key.
                results[(beta2, lr, corrected)] = (worst, final)

    return results

