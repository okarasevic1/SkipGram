# Skip-Gram Model from scratch (Numpy) with custom methods

Word embeddings built with Skip-Gram + negative sampling, written in pure NumPy —
no PyTorch or TensorFlow. The model learns a vector for every word by trying to
predict the words around it. Based on the two original papers by Tomas Mikolov.  But it is a **static, word-level** model, and the field moved past it.

## Pipeline
1. **Preprocessing** — read a text file, clean and tokenize each word.
2. **Vocabulary** — count words and drop the rare ones (they add noise and many
   useless pairs).
3. **Frequencies & probabilities** — tables used for subsampling and negative sampling.
4. **Subsampling** — randomly drop very frequent words.
5. **Training pairs** — (center word, context word) from a sliding window.
6. **Negative samples** — a few random "wrong" words per pair.
7. **Training** — forward pass, loss, gradients, weight update.
8. **Visualization** — PCA and t-SNE down to 2D, plotted as a scatter of words.

## Why subsampling

Words like *the, a, on, in* appear next to almost everything, so they teach the
model very little and drown out the meaningful pairs. Each word is dropped with
probability

$$P(\text{drop } w) = 1 - \sqrt{\frac{t}{f(w)}}$$

where `f(w)` is the word's frequency and `t` is a threshold (typically in the range from 1e-3 to  1e-5 if the vocabulary size is big).

Subsampling is applied at **three** points:
- before building the training pairs,
- before picking a batch for the current epoch,
- before drawing negative samples, so frequent words don't show up in almost every pair.

## Negative sampling

Instead of a full softmax over the whole vocabulary, each pair is trained against
its true context word plus `K` random words, drawn from

$$P(w) = \frac{f(w)^{3/4}}{\sum_j f(w_j)^{3/4}}$$

Loss for one pair:

$$L = -\log \sigma(v_{c} \cdot v_{w}) - \sum_{k=1}^{K} \log \sigma(-v_{n_k} \cdot v_{w})$$

`σ` is the sigmoid, `v_w` the center word vector, `v_c` the context vector and
`v_n` a negative sample.

## Visualization

The learned vectors are reduced to 2D with PCA and t-SNE and scattered on a plot,
so nearby words can be inspected by eye. *The result can be scewed due projection from Higher Dimensional Space into 2D*

Principal Component Analysis before training:

PCA after training:

T-distributed Stochastic Neighbor Embedding before training:

T-distributed Stochastic Neighbor Embedding after training:

## Status

**v1 (current)**
- single-file preprocessing
- gradients computed with native Python loops

**v2 (planned)**
- batched (vectorized) gradient computation
- multi-file preprocessing

### Time and Efficiency

| Model Vesrion | Vocabulary Size | Training Pairs | Time | Result |
| ---- | ---- | ---- | ---- | ---- |      
| SkipGram | v1 | None | None | None | 
| SkipGram | v2 | None | None | None | 

## Limitations & future improvements

Skip-Gram (2013) was a big step over one-hot vectors: small dense vectors where
similar words sit close together. But it is static and word-level, and the field moved on.

**Weak points**
- **Unknown words** — no vector for anything it wasn't trained on.
- **One vector per word** — *bank* (river) and *bank* (money) are the same point.
- **Cost grows with vocabulary** — two `V × d` matrices to store and update.
- **Morphology** — *run / runs / running* learn three unrelated vectors.

**What came later**
- fastText (2016) — builds words from character n-grams → handles unseen words.
- BPE / SentencePiece (2016–2018) — subword vocabulary, no unknown tokens.
  (These are tokenizers, not embedding models.)
- ELMo / BERT (2018+) — vectors depend on the sentence, not just the word.

**Planned for v2**
- vectorized batch gradients instead of Python loops
- multi-file preprocessing

## References

1. Mikolov et al., *Efficient Estimation of Word Representations in Vector Space*, 2013. <https://arxiv.org/abs/1301.3781>
2. Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality*, 2013. <https://arxiv.org/abs/1310.4546>