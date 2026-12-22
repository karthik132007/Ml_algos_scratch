# Batch Normalization

Paper: [Batch Normalization (Ioffe & Szegedy, 2015)](https://arxiv.org/pdf/1502.03167)  
Code: [mlp_batchnorm.ipynb](../../NLP/mlp_batchnorm.ipynb)

## Why we need a controlled distribution

Remember [Kaiming initialization](Kaiming_Intlization.md)? There we made weights
follow a roughly Gaussian distribution — but that is only at initialization.
After a few training runs the model learns, weights change, and the
distribution is no longer uniform.

Why do we need a controlled distribution in the first place?

Consider the outputs coming out of a linear layer. The values are so spread out
that they may span many different ranges. When they pass through activation
functions like `Tanh`, they get squeezed into a fixed range — `[-1, +1]` for
`Tanh`.

We can see this in the graph below:

![Tanh saturation](../../docs/tanh_saturation.png)

Most values are saturated near the corners, i.e. many of them are `-1` or `+1`.

**Is that a problem?** Yes. The derivative of `Tanh` is:

$$
\frac{d}{dx}\tanh(x) = 1 - \tanh^2(x)
$$

When $\tanh(x) = \pm 1$, this derivative is $1 - 1 = 0$. So gradients remain `0`
and those neurons stop activating.

This is much worse for `ReLU`. Its derivative is:

$$
\frac{d}{dx}\text{ReLU}(x) =
\begin{cases}
1 & x > 0 \\
0 & x \le 0
\end{cases}
$$

So any pre-activation that drifts below zero receives exactly `0` gradient and
the neuron "dies" — it never updates again and stays inactive forever (the
dead-ReLU problem). Unlike `Tanh`, `ReLU` is also unbounded on the positive
side, so if weights drift the activations can grow layer after layer
(exploding activations), shifting even more pre-activations and destabilizing
training.

Batch normalization keeps the pre-activations centered around `0` with roughly
unit variance, so about half of them stay positive and active, and the scale
stays stable across layers.

## The fix: force a Gaussian distribution

To counter this, ask a simple question: if we want the distribution to be
Gaussian, why not just make it Gaussian? That is the whole idea of Batch
Normalization.

During training, before `Tanh`, take the mean and standard deviation of the
pre-activation values, subtract the mean, and divide by the std:

![Batch norm formula](../../docs/batch_norm_form.png)

$$
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}
$$

where, for a mini-batch $B = \{x_1, \dots, x_m\}$:

$$
\mu_B = \frac{1}{m}\sum_{i=1}^{m} x_i,
\qquad
\sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i - \mu_B)^2
$$

That's it — the weights/outputs become roughly Gaussian, so they saturate less
at the boundaries and more neurons get activated.

## Learnable scale and shift

Forcing the outputs into a strict Gaussian would limit the model's ability to
learn. So we add two learnable parameters, $\gamma$ (scale) and $\beta$ (shift):

$$
y_i = \gamma\,\hat{x}_i + \beta
$$

```python
pre_activation = emb_cat @ W1  # no b1: bias gets subtracted by batch norm, which has its own bias
# batch norm
b_meani = pre_activation.mean(0, keepdim=True)
b_stdi = pre_activation.std(0, keepdim=True)
pre_activation = b_gain * (pre_activation - b_meani) / b_stdi + b_bias
```

## Running statistics for eval/inference

But batch mean/std are high-dimensional vectors computed from the current batch —
how can we do inference one sample at a time?

To handle this we maintain running statistics. During training, every iteration
we update the running mean/std with momentum:

```python
with torch.no_grad():
    b_mean_running = 0.999 * b_mean_running + b_meani * 0.001
    b_std_running = 0.999 * b_std_running + b_stdi * 0.001
```

This gives 99% weight to the previous running value and 1% to the new batch
value in that iteration (momentum $\alpha = 0.001$):

$$
\mu_{\text{running}} = (1 - \alpha)\,\mu_{\text{running}} + \alpha\,\mu_B
$$

At eval / inference time we simply use the running statistics instead of batch
statistics.

## Why production models avoid Batch Norm

In practice people usually avoid Batch Normalization in production and use
similar alternatives such as Layer Normalization or Group Normalization,
because:

- Batch norm makes one sample's output depend on its neighbours in the batch,
  which is not ideal in deep learning (e.g. batch size = 1, variable sequence
  lengths, distributed training).
- It is computationally expensive (extra mean/std computation and sync across
  devices).
