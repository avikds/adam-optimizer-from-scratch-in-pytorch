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

