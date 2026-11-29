# 🎨 Pixel Art Generator

A deep learning project focused on generating pixel art images from text prompts using PyTorch.

The project explores a text-to-image generation approach combining Transformer-based text encoding, a Variational Autoencoder (VAE), and convolutional neural networks. The goal is to generate pixel art images based on short natural language descriptions.

## 🚀 Project Overview

The model takes a text prompt as input and transforms it into a generated pixel art image.

The architecture consists of three main components:

- **Text Encoder** – converts text prompts into numerical representations using token embeddings and a Transformer Encoder.
- **VAE (Variational Autoencoder)** – learns a compressed representation of images and provides a decoder for image reconstruction.
- **Image Generator** – combines text representations with a learned image representation to generate images.

The project also explores adversarial training with a discriminator based on ResNet34.

## 🧠 Model Architecture

### 1. Text Processing

Text prompts are processed using the following pipeline:

- Removing the redundant `, pixel art` phrase.
- Tokenizing text using NLTK.
- Creating a vocabulary using `OrdinalEncoder`.
- Converting tokens into embeddings.
- Processing embeddings with a Transformer Encoder.
- Aggregating sequential information using a GRU layer.

### 2. Variational Autoencoder (VAE)

The VAE consists of:

- A convolutional encoder.
- Batch normalization layers.
- ELU activation functions.
- A convolutional transpose decoder.
- Sigmoid output activation.

The VAE is trained to reconstruct input images using Mean Squared Error (MSE) loss.

### 3. Text-to-Image Generator

The generator uses:

- Token embeddings with an embedding dimension of 256.
- A 5-layer Transformer Encoder.
- A GRU layer for sequence aggregation.
- Fully connected layers for generating a latent image representation.
- The pretrained VAE decoder for image generation.

### 4. Discriminator

A ResNet34-based discriminator is used in the adversarial training experiment to distinguish between real and generated images.

## 📊 Dataset

This project uses the **PixelArt-308K** dataset created by **Chan-Y**.

- Dataset size: 308,765 image-text pairs.
- Image resolution: 256 × 256 pixels.
- Image format: RGB.
- Data type: Synthetic pixel art images.
- Text descriptions: English prompts.

For the experiments in this repository, only the first 1,000 samples from the training split are used.

**Original dataset:**

https://huggingface.co/datasets/Chan-Y/pixelart-308k

Dataset loading:

```python
from datasets import load_dataset

dataset = load_dataset(
    "Chan-Y/pixelart-308k",
    split="train"
).select(range(1000))
```

## ⚙️ Technologies

The project uses the following libraries:

- Python
- PyTorch
- Hugging Face Datasets
- Hugging Face Hub
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- NLTK
- Torchvision
- tqdm

## 🏋️ Training

The notebook explores several training stages:

1. Training the VAE for image reconstruction.
2. Training the text-to-image generator with an adversarial discriminator.
3. Training the generator to predict the latent representations produced by the VAE encoder.
4. Evaluating generated images using previously unseen prompts.

The project uses Adam optimizers and experiments with different learning rates and training durations.

## 📁 Model Checkpoints

The notebook saves two model checkpoints:

- `vae.pt` – trained VAE weights.
- `generator.pt` – trained generator weights.

These files can be used to restore the corresponding model parameters.

## 📜 License and Attribution

The dataset used in this project, **PixelArt-308K**, is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

This repository acknowledges and attributes the original dataset to its creator:

**Dataset:** PixelArt-308K  
**Author:** Chan-Y  
**Source:** https://huggingface.co/datasets/Chan-Y/pixelart-308k  
**License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The dataset remains subject to its original license. Its use in this project does not transfer ownership or change the original licensing terms.

If you redistribute or adapt dataset materials, provide appropriate attribution and comply with the CC BY 4.0 requirements.

## ⚠️ Disclaimer

This is an experimental machine learning project created for educational and research purposes. The generated images and model performance depend on the training data, architecture, and optimization process.

The repository contains an experimental implementation and should not be considered a production-ready text-to-image system.
