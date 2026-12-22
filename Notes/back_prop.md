
# Backpropagation
**A gradient answers a local question.** If I nudge this number up by a tiny $\delta$, how much will the final scalar $L$ change? Approximately $\delta \, \partial L/\partial x$. A negative gradient means increasing $x$ locally decreases $L$.

## Read the forward expression
**backprop · cell 3**

```python
e = a*b
d = e+c
f = Value(-2.0)
L = d*f
```


## Trace the first graph
![alt text](../docs/back_prop_graph.png)
Work left to right for values. Cover the gradient column and work from the bottom up for derivatives. Write $\bar x=\partial L/\partial x$.

| Node | Value | Gradient | Reason |
|---|---:|---:|---|
| $a$ | 2 | 6 | $b\bar e$ |
| $b$ | −3 | −4 | $a\bar e$ |
| $c$ | 10 | −2 | $\bar d$ |
| $e=ab$ | −6 | −2 | $\bar d$ |
| $d=e+c$ | 4 | −2 | $f\bar L$ |
| $f$ | −2 | 4 | $d\bar L$ |
| $L=df$ | −8 | 1 | A scalar changes one for one with itself |

Check it mentally. Increase $a$ to 2.01. Then $d=3.97$ and $L=-7.94$. The change is +0.06, exactly $6(0.01)$ here because this expression is linear in $a$ with the others fixed.

## Local rules
For $z=f(x,y)$ the upstream gradient $g=\partial L/\partial z$ already includes everything after $z$. Each input receives its local derivative times $g$.

| Forward | Add to $\bar x$ | Add to $\bar y$ |
|---|---|---|
| $x+y$ | $g$ | $g$ |
| $xy$ | $yg$ | $xg$ |
| $x/y$ | $g/y$ | $-gx/y^2$ |
| $x^k$ (fixed $k$) | $gkx^{k-1}$ | — |
| $e^x$ | $gz$ | — |
| $\log x$ | $g/x$ | — |
| $\tanh x$ | $g(1-z^2)$ | — |

**Multiply along a path, add across paths.** For $L=x^2+x$, the square sends $2x$ and the direct path sends 1. At $x=3$, overwriting either contribution loses part of the correct gradient 7. This explains both `+=` in [[Scalar Autograd]] and repeated letters in [[Manual MLP Backprop]].

## The neuron in backprop_with_neuron
$$n=x_1w_1+x_2w_2+b=2(-3)+0(1)+6.881373587\approx0.88137$$
$$o=\tanh(n)\approx0.7071,\qquad \frac{do}{dn}=1-o^2\approx0.5$$

With $o$ as the objective the weight gradients are $(1,0)$, the input gradients are $(-1.5,0.5)$ and the bias gradient is $0.5$. A zero input switches off learning for its weight **on this example**. The input itself can still receive a gradient.


