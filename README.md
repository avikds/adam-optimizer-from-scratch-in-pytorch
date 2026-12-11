# Adam Optimizer from Scratch in PyTorch

Adam: A Method for Stochastic Optimization (Kingma and Ba, 2014), rebuilt in PyTorch. Write the paper's update rule one line at a time: moving averages of the gradient and of its square, the bias correction that undoes their start at zero, and the step that divides one by the square root of the other. Measure the step-size properties the paper proves: steps bounded by the learning rate, the same steps when every gradient is rescaled, and smaller steps when the gradient is mostly noise. Turn the rule into a torch.optim.Optimizer that matches torch.optim.Adam, then build the algorithms the paper relates it to: AdaGrad, which you recover as a limit of Adam, AdaMax, the infinity-norm variant, and an average of the parameters over time. Last, run small versions of the paper's experiments on a CPU, with the same initial weights for every optimizer and the best learning rate of a grid for each: logistic regression on sparse bag-of-words features, where Adam and AdaGrad beat SGD with Nesterov momentum, a dropout network on MNIST, and the bias-correction sweep, where removing the correction makes training blow up when beta2 is close to 1.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** moment_estimates
- [x] **2.** adam_step
- [x] **3.** effective_steps
- [x] **4.** Adam
- [x] **5.** AdaGrad
- [x] **6.** AdaMax
- [x] **7.** ParameterAverage
- [x] **8.** make_sparse_bow
- [x] **9.** train_curve
- [x] **10.** best_of_grid
- [x] **11.** compare_optimizers
- [x] **12.** bias_correction_sweep

---

Built on Deep-ML.
