# Applying Denoising Diffusion Model on MNIST Dataset (Improved Version)

<p align="center">
  <img src="./figures/original_images.png" alt="original MNIST images" width="400" height="auto"><br>
  <em>Example images from the MNIST dataset</em>
</p>

| Seed = 1 | Seed = 2 |
| :---: | :---: |
| ![](./figures/reverse_diffusion_3.gif) | ![](./figures/reverse_diffusion_5.gif) |

<p align="center">
  <em>Diffusion model trained on MNIST generating images</em>
</p>

## Key Improvements & Customizations
This repository contains an enhanced implementation of the Denoising Diffusion Probabilistic Model (DDPM) applied to the MNIST dataset, featuring the following advanced modifications:
- **Fourier Embedding:** Used for capturing high-frequency features more effectively in the diffusion time-step and spatial coordinates.
- **Custom U-Net Architecture:** A tailored and optimized neural network backbone redesigned specifically for stable MNIST generation.
- **Cosine Schedule:** Replaced the standard linear noise schedule with an improved Cosine variance schedule to reduce redundant noise steps and improve image quality.
- **Learned Variance:** Implemented learned reverse process variance by optimizing both mean and variance parameterized as `variance_type="learned_range"`.
- **Hybrid Loss:** Optimizes training using a weighted combination of simple loss and variational lower bound loss: $L_{\text{hybrid}} = L_{\text{simple}} + \lambda L_{\text{vlb}}$.

## Forward Diffusion Process 

<p align="center">
  <img src="./figures/noisy_images.png" alt="noisy images" width="400" height="auto"><br>
  <em>Images after applying Gaussian noise over timesteps</em>
</p>

The forward process is a Markov chain of sequentially adding Gaussian noise for $T$ timesteps to the sample image $x_0 \sim q(x)$, resulting in a sequence of noisy samples $x_1, ..., x_T$. The step size is controlled by the improved Cosine variance schedule $\beta_t$.

## Reverse Diffusion Process & Image Labeling

Correctly reversing the noising process leads to a recreation of the true sample image. We train our custom U-Net model $p_\theta$ to approximate this conditional probability.

### Generated Digits & Ordered Labeling
Below are sample generated images representing handwritten digits. During the sampling process, the generated images are labeled and sorted sequentially from 0 to 9 according to their respective classes to easily verify the model's generation quality across all digits.

<p align="center">
  <img src="./figures/generated_images.png" alt="generated MNIST images" width="600" height="auto">
</p>

## Training 

To train the model yourself with these improvements, you can run `train.py` with the following arguments:

```bash
python train.py -e [num_epochs] -l [learning_rate] -b [batch_size]
```

Training for 5 epochs takes around 3 hours depending on your GPU. You can find the corresponding checkpoint file in `checkpoint_5ep.pth` (managed via Git LFS).