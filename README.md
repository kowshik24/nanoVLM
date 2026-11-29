# NanoVLM

A compact, CLIP-style vision-language model built from scratch in PyTorch. Two small encoders are trained with a contrastive objective to place images of geometric shapes and their text captions in a shared 64-dimensional embedding space, enabling retrieval in both directions: image to text and text to image.

The project is designed for study. The full pipeline (data generation, encoders, loss, training, and evaluation) fits in one notebook, and both encoders together have about 428,000 parameters.

## Key Results

Measured on 49 validation pairs whose color, shape, and position combinations were not seen during training. These figures come from a single 100-epoch run.

| Metric | Before training | After training |
|---|---:|---:|
| Mean cosine similarity, matching pairs | -0.186 | **0.885** |
| Mean cosine similarity, non-matching pairs | -0.185 | 0.026 |
| Separation (matching minus non-matching) | 0.000 | **0.859** |

| Retrieval over 49 candidates | Recall@1 | Recall@5 |
|---|---:|---:|
| Image to text | 95.9% | 100% |
| Text to image | 100% | 100% |
| Chance level | 2.0% | 10.2% |

## Contents

- [Dataset](#dataset)
- [Model](#model)
- [Training](#training)
- [Results](#results)
- [Findings](#findings)
- [Getting Started](#getting-started)
- [Retrieval API](#retrieval-api)
- [Limitations](#limitations)
- [Future Work](#future-work)

## Dataset

The dataset is synthetic and generated in memory. Each sample is a 32 x 32 RGB image of one shape on a white background, paired with a caption of the form `"<color> <shape> <position>"`, for example `"green triangle top-left"`.

| Attribute | Count | Values |
|---|---:|---|
| Color | 9 | red, green, blue, yellow, purple, orange, pink, brown, gray |
| Shape | 3 | square, circle, triangle |
| Position | 9 | left, center, right, top, bottom, top-left, top-right, bottom-left, bottom-right |

Every combination appears exactly once, giving 9 x 3 x 9 = **243** samples. They are split into **194** training and **49** validation samples with a fixed seed (42). No combination appears in both splits, so validation measures compositional generalization: familiar attributes in unseen combinations.

The vocabulary contains 22 tokens: 21 attribute words and a `[CLS]` token. Each caption is encoded as four tokens.

## Model

| Component | Architecture | Parameters |
|---|---|---:|
| Image encoder | Four 3 x 3 convolutions with stride 2 (32, 64, 128, 256 channels) and ReLU, global average pooling, linear projection, LayerNorm | 404,992 |
| Text encoder | Token and positional embeddings, one multi-head self-attention layer (4 heads), `[CLS]` output, linear projection, LayerNorm | 22,592 |
| **Total** | | **427,584** |

Both encoders produce L2-normalized 64-dimensional vectors, so the dot product of two embeddings is their cosine similarity.

### Objective

Training uses the symmetric CLIP loss. For a batch of image embeddings $I$ and text embeddings $T$ with temperature $\tau = 0.07$:

$$
S = \frac{I T^{\top}}{\tau}, \qquad
\mathcal{L} = \frac{1}{2}\left[\mathrm{CE}(S, y) + \mathrm{CE}(S^{\top}, y)\right]
$$

where $y_i = i$, so the matching pairs lie on the diagonal of $S$.

## Training

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Batch size | 12 (training), 49 (validation, full set) |
| Epochs | 100 |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Temperature | 0.07 (fixed) |
| Seed | 42 (data split and model initialization) |

## Results

### Loss

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 2.5247 | 3.8751 |
| 10 | 0.1771 | 0.8835 |
| 20 | 0.0878 | 0.4197 |
| 50 | 0.0241 | 0.1899 |
| 80 | 0.0099 | 0.1646 |
| 100 | 0.0178 | 0.2046 |

![Training and validation loss](assets/loss_curve.png)

Training and validation losses use different batch sizes, which changes the number of negatives. Their absolute values are therefore not directly comparable.

### Embeddings

For the validation sample `"gray circle center"`, the image and text embeddings are unrelated before training and closely aligned afterward. Their cosine similarity rises from -0.205 to 0.901.

![Embeddings before and after training](assets/embeddings_before_after.png)

### Cosine similarity

Before training, each text has nearly the same similarity to every image. After training, a clear diagonal shows that matching pairs score highest.

![Validation cosine similarity before and after training](assets/cosine_similarity.png)

### Retrieval

Example text-to-image query. The correct image ranks first, and its title is shown in green.

![Text-to-image retrieval example](assets/text_to_image_retrieval.png)

Example image-to-text query for an image of a green triangle on the right:

| Rank | Caption | Cosine similarity |
|---:|---|---:|
| 1 | **green triangle right** (correct) | 0.889 |
| 2 | green triangle top-right | 0.632 |
| 3 | green circle bottom-right | 0.462 |
| 4 | green square right | 0.428 |
| 5 | green triangle top-left | 0.407 |

## Findings

### 1. The attention layout determines whether the model can learn

`nn.MultiheadAttention` expects `(sequence, batch, dim)` input by default, while this project uses `(batch, sequence, dim)`. Without `batch_first=True`, attention mixes captions across the batch instead of words within a caption. Because only the `[CLS]` output is kept and that token is identical in every caption, all captions receive the same embedding. In a check on 12 captions, the largest difference between outputs was exactly 0.0. No error is raised.

The effect was measured in a separate ablation, averaged over three seeds with different random splits. The score is image-to-text top-1 accuracy for validation images against **all 243 captions**.

| Text encoder | Epochs | Validation top-1 |
|---|---:|---:|
| Default layout | 10 | 0.7% |
| Default layout | 50 | 1.4% |
| `batch_first=True` | 10 | 11.6% |
| `batch_first=True` | 50 | 67.3% |
| `batch_first=True` | 100 | **89.8%** |

These values use a larger candidate pool than the Recall@1 figures above, so the two sets should not be compared directly. Validation accuracy at 100 epochs ranged from 84% to 96% across seeds.

### 2. Color is the last attribute to be learned

Validation accuracy of each attribute in the top-ranked caption, from the same ablation with `batch_first=True`:

| Epochs | Color | Shape | Position |
|---:|---:|---:|---:|
| 10 | 17.0% | 77.6% | 100% |
| 50 | 69.4% | 97.3% | 100% |
| 100 | 90.5% | 98.6% | 100% |

Position is learned first and shape second. Color accounts for most of the remaining errors.

### 3. Ten epochs are insufficient

Training loss falls quickly, but validation retrieval continues to improve well beyond epoch 10. Training loss alone is a poor indicator of retrieval quality here.

### 4. Validation loss plateaus late in training

Of the epochs logged every ten, validation loss was lowest at epoch 80 (0.1646) and was higher at epoch 100 (0.2046). The notebook does not use early stopping or checkpoint selection.

### 5. Correct data rendering matters

An early version drew triangles with incorrect vertices, producing skewed slivers instead of triangles. The corrected renderer uses the top center, bottom left, and bottom right of each bounding box, and raises an error for unknown shapes.

## Getting Started

### Requirements

The notebook was run with the following versions. A GPU is optional; the code falls back to CPU.

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.7.1 (CUDA 11.8) |
| NumPy | 1.26.4 |
| Pillow | 12.2.0 |
| Matplotlib | 3.7.1 |

### Installation

From the project root:

```bash
pip install torch numpy pillow matplotlib jupyter
```

### Usage

```bash
jupyter notebook notebook/NanoVLM_full.ipynb
```

Run all cells in order. The dataset is generated automatically, so no download is needed.

### Project structure

```text
nanoVLM/
├── README.md
├── assets/                    # Figures used in this README
└── notebook/
    └── NanoVLM_full.ipynb     # Data, models, training, and evaluation
```

## Retrieval API

After training, the notebook provides two functions. Both search the validation set.

```python
# Image to text: list of (caption, score) for each image
topk_text_for_images(val_images[0], k=5)

# Text to image: list of (validation index, score) for each text
topk_image_for_texts("green triangle right", k=5)
```

Text queries may use only vocabulary words, in the order color, shape, position. An unknown word raises a `KeyError`. If no validation image matches the query exactly, the nearest available images are returned. After further training, rerun the post-training cells to refresh both retrieval banks.

## Limitations

- **Synthetic data.** Images have one shape, a fixed size, and a plain background. Results do not indicate performance on natural images.
- **Small evaluation set.** With 49 validation samples, one error changes Recall@1 by about two percentage points.
- **Validation only.** There is no separate test set, and the epoch count was chosen using validation results.
- **Single headline run.** The Key Results come from one seed. The seed does not control every source of randomness, so results may vary between runs.
- **Fixed caption format.** The text encoder supports four tokens and a 22-word vocabulary.
- **Ablation script not included.** The ablation in Findings 1 and 2 was run outside the notebook.

## Future Work

- Add a held-out test set and report results across several seeds.
- Add checkpoint selection based on validation loss.
- Vary shape size, placement, and background.
- Compare a learnable temperature with the fixed value.
- Support multiple shapes per image and free-form captions.
