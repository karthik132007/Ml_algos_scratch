# Word Embeddings

Let's say we are processing some text, like predicting the next token. But it's
all text — a computer can only understand numbers. We need a way to convert
text to numbers.

## Why not just index tokens?

One way is to map tokens by their numeric position, e.g. `a -> 1`, `b -> 2`,
...

But this is very inefficient:

- The numbers are arbitrary — `2` is not "more" than `1` in any meaningful way.
- It gives no sense of similarity: `cat` and `dog` are not close just because
  their indices happen to be near each other.
- The model cannot generalize from one token to a similar one.

So we use **embeddings** instead.

## What is an embedding?

An embedding is a dense tensor that represents a word/token in a
high-dimensional space. Each word points in a direction, for example:

```python
king = [0.323, 0.0, 0.911, 0.303, ...]
```

Like this:

![Embedding example](../../docs/embeddings_ex.png)

> more about Embeddings : https://en.wikipedia.org/wiki/Embedding

Now we have a way to represent text, and we can perform operations on it
(vector additions, dot products, distances, etc.).

## The embedding matrix

The embeddings for all tokens live in a learnable lookup table — the embedding
matrix $C$ of shape `(vocab_size, embedding_dim)`. For a token index $i$:

$$
e_i = C[i] \in \mathbb{R}^{d}
$$

Equivalently, an embedding lookup is a one-hot vector $q_i$ multiplied by the
embedding matrix:

$$
e_i = q_i^\top C
$$

In PyTorch:

```python
emb = torch.nn.Embedding(vocab_size, embedding_dim)
e = emb(index)  # shape: (embedding_dim,)
```

The embedding matrix starts random and is learned end-to-end by
backpropagation from the task loss (e.g. predicting the next token).

## Similarity and geometry

Because embeddings are vectors, similarity can be measured by cosine similarity
or dot product:

$$
\text{cosine}(u, v) = \frac{u \cdot v}{\lVert u \rVert \, \lVert v \rVert}
$$

Tokens used in similar contexts end up with similar vectors, so the space
captures semantic and syntactic regularities. For example, in the
character-level model of [bengio_mlp.ipynb](../../NLP/bengio_mlp.ipynb) with
embedding dimension `2`, vowels cluster together and `.` ends up far away:

![Character embeddings in 2D](../../docs/output_embs2d.png)

Word embeddings can also capture relations, e.g.:

$$
\text{king} - \text{man} + \text{woman} \approx \text{queen}
$$

## Why embeddings help

- **Dense, compact representation:** much smaller than a sparse one-hot vector
  of size `vocab_size`.
- **Generalization:** similar tokens get similar vectors, so the model shares
  statistical strength across them.
- **Learned, not hand-crafted:** the direction of each token is learned from
  data by the task itself.
- **Composable:** a context window can be represented by concatenating the
  embeddings of its tokens — see [Bigram.md](Bigram.md) for the
  embeddings-based bigram example.
