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

## Results

```
[1] size of Adam's steps with lr = 1 (median over the last 1000 steps)
    constant gradient 3.0            1.000
    gradient 1 + 0.1 * noise         0.995
    the same gradients times 1000    0.995
    pure noise, mean 0               0.154
    zero for 29999 steps, then 1.0   3.162   (bound (1 - beta1) / sqrt(1 - beta2) = 3.162)

[2] your Adam vs torch.optim.Adam, 200 steps on a small network in float64
    eps = 1e-12: final loss yours 0.000313, torch 0.000313, largest parameter difference 4.7e-06
    eps = 1e-08: final loss yours 0.000310, torch 0.000313, largest parameter difference 2.6e-02
    (the faster order of computation puts eps in a different place, which shows once the gradients are tiny)
    AdaGrad vs Adam with beta1 = 0, beta2 = 1 - 1e-8, lr / sqrt(t): largest relative difference 3.1e-07
    largest step / lr on gradients that switch on after 200 zero steps: Adam 2.16, AdaMax 1.00
    noisy quadratic, distance to the optimum: last iterate 1.995, averaged parameters 0.945

[3] logistic regression on 2000 sparse word features, 6000 documents, 1707 words in fewer than 1% of them; 300 steps of batch 128, best lr of a grid
    Adam (lr / sqrt(t))    best lr 3     training loss 0.0622
    AdaGrad                best lr 3     training loss 0.0410
    SGD Nesterov           best lr 3     training loss 0.1162

[4] MNIST, 784-128-128-10 ReLU network with dropout; 300 steps of batch 128, best lr of a grid
    Adam                   best lr 0.003  training loss 0.1695
    AdaGrad                best lr 0.03   training loss 0.2029
    RMSProp                best lr 0.003  training loss 0.1993
    SGD Nesterov           best lr 0.1    training loss 0.1959

[5] bias correction on the same network, 100 steps (worst minibatch loss / final training loss)
    beta2 0.99   corrected           2.3 / 0.485       2.3 / 0.301       2.3 / 0.308       2.9 / 0.514
    beta2 0.99   no correction       2.3 / 0.392       2.3 / 0.270       2.3 / 0.299       2.9 / 1.073
    beta2 0.999  corrected           2.3 / 0.476       2.3 / 0.295       2.3 / 0.311       2.9 / 0.471
    beta2 0.999  no correction       2.3 / 0.265       2.3 / 0.291       3.0 / 1.246      27.0 / 2.303
    beta2 0.9999 corrected           2.3 / 0.474       2.3 / 0.298       2.3 / 0.289       2.9 / 0.579
    beta2 0.9999 no correction       2.3 / 0.315       2.9 / 0.884      30.2 / 2.317     569.3 / 2.315
    (columns: lr = 0.001, 0.003, 0.01, 0.03)
    beta2 0.99   worst loss over the grid: corrected 2.9, no correction 2.9;  best final loss: corrected 0.301, no correction 0.270
    beta2 0.999  worst loss over the grid: corrected 2.9, no correction 27.0;  best final loss: corrected 0.295, no correction 0.265
    beta2 0.9999 worst loss over the grid: corrected 2.9, no correction 569.3;  best final loss: corrected 0.289, no correction 0.315
```
