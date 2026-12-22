# Bigram Language Model

Code: [bigram.ipynb](../../NLP/bigram.ipynb)

A bigram is a type of language model that uses one previous character (or
token) as context to predict the next one. The context need not be a character —
it can be a word or a token.

Bigram models come in two flavours:

1. **Count-based bigram**
2. **Embedding-based bigram**

## Count-based bigram

Take some text data — for example, a dataset of names such as `emma`, `olivia`,
`david`, ...

Maintain a 2D array of counts for every pair: `array[i][j]` = number of times
character `j` appeared next to (immediately after) character `i` in a word.

From these counts we build the model by converting them into probabilities:
what is the probability of `j` given `i`, i.e. if the current letter is `i`,
what is the probability that the next letter is `j`?

$$
P(j \mid i) = \frac{N_{ij}}{\sum_k N_{ik}}
$$

for an example word 'emma'

| Pair  | Count | Total out of row | Smoothed probability |
| ----- | ----: | ---------------: | -------------------: |
| . → e | 1,531 |           32,033 |              0.04779 |
| e → m |   769 |           20,423 |              0.03765 |
| m → m |   168 |            6,642 |              0.02534 |
| m → a | 2,590 |            6,642 |              0.38851 |
| a → . | 6,640 |           33,885 |              0.19583 |


That is what we did in [bigram.ipynb](../../NLP/bigram.ipynb).

### Boundary / special characters

What is the previous character for the first letter of a word, or the next
character for the last letter? For this we maintain special characters, e.g.
`<>`, `<.>`, etc. (start/end tokens).

We also maintain a map from character to number (`stoi`), because math can only
be done on numbers.

### Smoothing

```python
P = (N + 1).float()
P /= P.sum(1, keepdim=True)
```

The `+1` is called **model smoothing** (Laplace/add-one smoothing). It prevents
zero probabilities, which cause `inf` / `NaN` problems when taking `log` or
`exp` (e.g. in negative log-likelihood).

```python
for ch1, ch2 in zip(chars, chars[1:]):
    idx1 = stoi[ch1]
    idx2 = stoi[ch2]
    prob = P[idx1, idx2]
```

A neural-network version of the count-based bigram (i.e. one-hot lookup) is in
[bigram_nn.ipynb](../../NLP/bigram_nn.ipynb).

## Embeddings-based bigram

> About embeddings here: [Word_Embeddings.md](Word_Embeddings.md)

Code: [bengio_mlp.ipynb](../../NLP/bengio_mlp.ipynb)  
Paper: [Bengio et al., 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)

![Bengio architecture](../../docs/bengio_arch.png)

Here, instead of fixed probabilities we maintain learnable vectors called
**embeddings**. Instead of the fixed 2-character constraint we keep a variable
context window — it can be 2, 3, 4, ... characters.

### How it works

- Each token in the vocabulary has an embedding vector. The embeddings form a
  learnable lookup table $C$ of shape `(vocab_size, embedding_dim)`.
- Given a context window of $n$ previous tokens, we look up their embedding
  vectors and concatenate them into a single vector of size
  `n * embedding_dim`.
- This concatenated vector is passed through an MLP (a hidden layer with a
  non-linearity such as `Tanh`, followed by a linear layer) to produce logits
  over the vocabulary.
- A softmax turns the logits into a probability distribution over the next
  token, and cross-entropy / negative log-likelihood is used as the loss:

$$
P(\text{next} \mid \text{context}) = \text{softmax}(W_2\,\tanh(W_1\,x_{\text{ctx}} + b_1) + b_2)
$$

### Why embeddings are useful

- **Generalization:** similar contexts produce similar embedding vectors, so the
  model can generalize to unseen combinations instead of being limited to exact
  count matches.
- **Dense representation:** a count table is sparse and huge
  (`vocab_size × vocab_size`), whereas embeddings are compact and learned
  end-to-end by backpropagation.
- **Variable context:** increasing the context window is straightforward —
  just concatenate more embedding vectors.
- **Interpretability:** the learned embedding space often groups similar
  characters/tokens together (e.g. vowels cluster together when embedding
  dimension is 2).
