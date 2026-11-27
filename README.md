# Image Caption Generator

A CNN–LSTM image captioning project that combines computer vision and natural language processing to generate textual descriptions of images. The notebook explores transfer learning with InceptionV3, sequence modelling with LSTM, and greedy versus beam-search decoding.

## Dataset

The project uses the **Flickr8k** dataset.

| Dataset characteristic | Value |
| --- | ---: |
| Images | 8,091 |
| Reference captions | 40,455 |
| Captions per image | 5 |
| Training images | 6,877 |
| Validation images | 1,092 |
| Test images | 122 |
| Vocabulary size (including padding) | 8,586 |
| Padded sequence length | 34 |

Images are split by image ID to keep captions belonging to the same image in the same subset.

## Model Architecture

```text
Image (299 x 299 x 3)          Partial caption (34 tokens)
          |                                |
Pretrained InceptionV3             Embedding (256)
          |                                |
2048-D feature vector                 LSTM (256)
          |                                |
BatchNorm -> Dense (256)                   |
          |                                |
      BatchNorm                            |
          +---------- Element-wise Add ----+
                           |
                    Dense (256, ReLU)
                           |
                 Softmax (8,586 words)
                           |
                     Next-word prediction
```

- **Visual encoder:** ImageNet-pretrained InceptionV3 extracts 2,048-dimensional image features, which are projected to 256 dimensions.
- **Language decoder:** A trainable word embedding and a 256-unit LSTM encode the partial caption.
- **Fusion and prediction:** The visual and language representations are added and passed through dense layers to predict the next word.
- **Training pipeline:** Custom generators construct image–caption-prefix–next-word examples in batches, avoiding materializing the full expanded training dataset at once.

## Training and Results

| Configuration | Value |
| --- | --- |
| Optimizer | Adam |
| Initial learning rate | 0.01 (exponential decay) |
| Gradient clipping | clipnorm = 1.0 |
| Loss function | Categorical cross-entropy |
| Maximum epochs | 15 |
| Early stopping patience | 3 epochs (validation loss) |
| Total caption-model parameters | 5,529,482 |

The saved notebook run stopped after 8 epochs, with best validation loss at epoch 5. Early stopping was configured to restore the best weights.

| Metric | Saved result |
| --- | ---: |
| Training loss, epoch 1 | 4.5193 |
| Training loss, epoch 8 | 2.3697 |
| Relative training loss reduction | 47.6% |
| Best validation loss | 3.2102 |

These are training logs from the existing notebook, not a new benchmark or a measure of caption accuracy.

## Caption Generation and Evaluation

The notebook explores two decoding approaches:

- **Greedy decoding:** Select the highest-probability next token at each step.
- **Beam search:** Maintain multiple candidate sequences (default beam width of 3) and select candidates using accumulated scores.

Sample test images are visualized alongside generated captions. The notebook also experiments with NLTK BLEU-based evaluation against reference captions.

## Tech Stack

Python, TensorFlow/Keras, NumPy, Pandas, scikit-learn, NLTK, Matplotlib, Seaborn, Plotly and Jupyter Notebook.

## Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/SreelathaVS/image-caption-generator.git
   cd image-caption-generator
   ```

2. Install the main dependencies in a compatible Python environment:

   ```bash
   pip install tensorflow numpy pandas scikit-learn nltk matplotlib seaborn plotly pillow tqdm notebook
   ```

3. Obtain the Flickr8k dataset and set `images_directory` and `captions_path` in the notebook to point to its `Images/` directory and `captions.txt` file. The original notebook uses Kaggle input paths.
4. Open [`image-caption-generator.ipynb`](image-caption-generator.ipynb) in Jupyter or Kaggle and run the cells in order after addressing the reproducibility notes below. A GPU is recommended for training.

The dataset and trained model weights are not included in this repository. Graphviz and pydot may also be needed for model-architecture plotting.

## Reproducibility Notes and Future Improvements

- Fit the tokenizer on training captions including the `start` and `end` tokens, and handle unseen words explicitly. The current notebook fits it on cleaned captions before the split and without the boundary tokens.
- Improve beam search by using cumulative log-probabilities, preserving completed sequences and considering length normalization.
- Correct the BLEU evaluation by passing tokenized hypotheses and references in the required format, using standard BLEU-1/BLEU-2 weights and consistent decoder labels. The existing notebook's BLEU implementation does not provide a reliable benchmark comparison.
- Save model weights, tokenizer and dependency versions for reproducible inference; evaluate on a larger held-out test set.

## Acknowledgements

Flickr8k dataset, ImageNet-pretrained InceptionV3, and the Kaggle notebook-based image captioning tutorial on which this implementation is based.
