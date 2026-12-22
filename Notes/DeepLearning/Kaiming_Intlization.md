# Kaiming Initialization

Paper: [Delving Deep into Rectifiers (He et al., 2015)](https://arxiv.org/pdf/1502.01852)

## Why initializing weights matters

When we create weight tensors, we fill them with random numbers that can take on
large values. Because of this, during the first training loop the loss is much
higher, and the optimizer spends its initial iterations squeezing those random
weights down toward a minimum — which is a waste of runs.

Example without Kaiming initialization:

| Epoch   | Loss |
| ------- | ---- |
| 1/100   | 30   |
| 10/100  | 20   |
| 15/100  | 10   |
| 20/100  | 5    |
| 25/100  | 5.4  |
| 23/100  | 4.5  |

The first ~15 runs are just wasted resources.

## The Kaiming idea

Multiply the random weights by a scaling factor so they all become smaller:

```python
W = torch.randn((n1, n2)) * 0.01
```

But how did we come up with a number like `0.01`?

The paper says we need a standard deviation based on the input size — roughly
`sqrt(fan_in)`. What if the activation is non-linear? We also account for
non-linearity through a `gain` factor.

## Formulas

For a layer with `fan_in` inputs and a non-linearity `f`, the weights are drawn
from a normal distribution with:

$$
\text{std} = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}
$$

i.e.

$$
W \sim \mathcal{N}\!\left(0,\ \text{std}^2\right),
\qquad
\text{std} = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}
$$

where `fan_in` is the number of inputs to the layer:

- For `Linear` layers, `fan_in = in_features`.
- For `Conv` layers, `fan_in = in_channels * kernel_height * kernel_width`
  (i.e. `in_channels * fan(kernel_size)`).

Variance form:

$$
\text{Var}(W) = \frac{\text{gain}^2}{\text{fan\_in}}
$$

For `a = negative_slope` and ReLU-like activations:

$$
\text{gain} = \sqrt{\frac{2}{1 + a^2}}
$$

In PyTorch:

```python
nn.init.kaiming_normal_(weight, mode="fan_in", nonlinearity="relu")
nn.init.kaiming_uniform_(weight, mode="fan_in", nonlinearity="relu")

# or manually:
gain = nn.init.calculate_gain(nonlinearity="tanh", param=None)
std = gain / math.sqrt(fan_in)
W = torch.randn((n1, n2)) * std
```

## Gain by activation (from the PyTorch docs)

| Non-linearity     | Gain                                            |
| ----------------- | ----------------------------------------------- |
| Linear / Identity | $1$                                             |
| Conv{1,2,3}D      | $1$                                             |
| Sigmoid           | $1$                                             |
| Tanh              | $\frac{5}{3}$                                   |
| ReLU              | $\sqrt{2}$                                      |
| Leaky ReLU        | $\sqrt{\frac{2}{1 + \text{negative\_slope}^2}}$ |
| SELU              | $\frac{3}{4}$                                   |

## Example: a `Tanh` activation

If weights `W` go through `Tanh`, the gain is `5/3`, so we initialize them as:

```python
W1 = torch.randn((n1, n2)) * ((5 / 3) / (n1) ** 0.5)
```

which is exactly:

$$
\text{std} = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}
= \frac{5/3}{\sqrt{n_1}}
$$
