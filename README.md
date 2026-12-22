# ML_algos_scratch

Machine learning, deep learning, NLP, and optimization algorithms implemented from scratch.

Created by [Karthik](https://github.com/karthik132007).

## Repository layout

| Path | What it contains |
|---|---|
| [Ml/](Ml/) | Machine learning algorithm implementations |
| [Optimizers/](Optimizers/) | Optimization algorithm implementations |
| [DeepLearning/](DeepLearning/) | Neural-network and backpropagation examples |
| [NLP/](NLP/) | Natural language processing examples |
| [datasets/](datasets/) | Local datasets used by the examples |
| [docs/](docs/) | Reference images and diagrams |
| [Notes/](Notes/) | Study notes, derivations, and formulas |


## Notes

| File | Description |
|---|---|
| [Notes/DeepLearning/back_prop.md](Notes/DeepLearning/back_prop.md) | Backpropagation walkthrough with forward values, gradients, and local derivative rules |
| [Notes/DeepLearning/Kaiming_Intlization.md](Notes/DeepLearning/Kaiming_Intlization.md) | Kaiming initialization notes and formulas (He et al., 2015) |
| [Notes/DeepLearning/Batch_Normalization.md](Notes/DeepLearning/Batch_Normalization.md) | Batch normalization notes and formulas (Ioffe & Szegedy, 2015) |
| [Notes/NLP/Bigram.md](Notes/NLP/Bigram.md) | Bigram language models: count-based probabilities and embedding-based neural bigrams (Bengio et al., 2003) |
| [Notes/NLP/Word_Embeddings.md](Notes/NLP/Word_Embeddings.md) | Word embeddings: lookup matrix, similarity, geometry, and why embeddings help |


## Machine Learning

| File | Description |
|---|---|
| [Ml/Dtrees.ipynb](Ml/Dtrees.ipynb) | Decision tree implementation using entropy and information gain |
| [Ml/K-Means.py](Ml/K-Means.py) | K-Means clustering implementation |
| [Ml/KNN.py](Ml/KNN.py) | K-Nearest Neighbours implementation |
| [Ml/linear_reg.ipynb](Ml/linear_reg.ipynb) | Linear regression implementation |
| [Ml/logreg_practice.ipynb](Ml/logreg_practice.ipynb) | Logistic regression implementation |
| [Ml/Naive_Bayes.ipynb](Ml/Naive_Bayes.ipynb) | Naive Bayes text classifier |
| [Ml/SVM_linear.ipynb](Ml/SVM_linear.ipynb) | Linear support vector machine |
| [Ml/SVM_poly_kernel.ipynb](Ml/SVM_poly_kernel.ipynb) | Polynomial-kernel support vector machine |

## Deep Learning

| File | Description |
|---|---|
| [DeepLearning/building_autograd.ipynb](DeepLearning/building_autograd.ipynb) | Build a mini automatic-differentiation engine and neural network |
| [DeepLearning/autograd.py](DeepLearning/autograd.py) | Mini automatic-differentiation engine implementation (MLP from scratch)|
| [DeepLearning/backprop.ipynb](DeepLearning/backprop.ipynb) | Backpropagation example from scratch |
| [DeepLearning/backprop_with_neuron.ipynb](DeepLearning/backprop_with_neuron.ipynb) | Backpropagation example with a neuron |
| [DeepLearning/helpers.py](DeepLearning/helpers.py) | Helper functions used by the backpropagation example |

## Natural Language Processing

| File | Description |
|---|---|
| [NLP/bigram.ipynb](NLP/bigram.ipynb) | Character-level bigram language model with likelihood and negative log-likelihood |
| [NLP/bigram_nn.ipynb](NLP/bigram_nn.ipynb) | Neural-network-based character-level bigram language model |
| [NLP/bengio_mlp.ipynb](NLP/bengio_mlp.ipynb) | Character-level neural probabilistic language model with learned embeddings and an MLP (Bengio et al., 2003) |
| [NLP/mlp_batchnorm.ipynb](NLP/mlp_batchnorm.ipynb) | Character-level MLP language model with batch normalization on hidden pre-activations (Ioffe & Szegedy, 2015) |
| [NLP/mlp_batchnorm_cleaned_observations.ipynb](NLP/mlp_batchnorm_cleaned_observations.ipynb) | Batch-normalized character-level MLP language model with activation/gradient diagnostics and a batch-norm ablation (with vs. without batch norm, bias on vs. off) |

## Optimization

| File | Description |
|---|---|
| [Optimizers/Gradient_Descent.ipynb](Optimizers/Gradient_Descent.ipynb) | Gradient descent implementation and visualization |

