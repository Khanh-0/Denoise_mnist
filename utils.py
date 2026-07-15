import math

import matplotlib.pyplot as plt 
import numpy as np
import torchvision
import torch

from model import *

from config import config 


# ----------------------------------------------------------------------
# Learned Variance (Improved DDPM) - các hàm phụ trợ cho Lvlb
# Xem: https://viblo.asia/p/paper-explain-improved-denoising-diffusion-probabilistic-models-v1-0gdJz799Lz5
# ----------------------------------------------------------------------

def mean_flat(tensor):
    """Trung bình trên mọi chiều trừ chiều batch (chiều 0)."""
    return tensor.mean(dim=list(range(1, tensor.dim())))


def normal_kl(mean1, logvar1, mean2, logvar2):
    """KL divergence giữa hai Gaussian chéo (diagonal), theo timestep."""
    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + torch.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * torch.exp(-logvar2)
    )


def approx_standard_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def discretized_gaussian_log_likelihood(x, means, log_scales):
    """NLL rời rạc hoá dùng cho term t=0, giả sử ảnh input đã scale về [-1, 1]
    (đúng với transform trong utils.transform: 2*(x-0.5))."""
    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(
            x > 0.999,
            log_one_minus_cdf_min,
            torch.log(cdf_delta.clamp(min=1e-12)),
        ),
    )
    return log_probs


def _extract(a, t, x_shape):
    """Lấy giá trị theo timestep t rồi reshape để broadcast với x (B,C,H,W)."""
    out = a.gather(-1, t)
    return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class VLBHelper:
    """
    Tính Lvlb cho phần Learned Variance (paper Improved DDPM).
    Tái sử dụng betas / alphas_cumprod từ chính diffusers.DDPMScheduler
    đang dùng để add_noise, nên không lệch với scheduler lúc sample.
    """

    def __init__(self, scheduler, device):
        betas = scheduler.betas.to(device).double()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=device, dtype=torch.double), alphas_cumprod[:-1]]
        )

        self.betas = betas
        self.alphas_cumprod = alphas_cumprod

        # q(x_{t-1} | x_t, x_0) - posterior "thật"
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1.0)
        self.log_betas = torch.log(betas)

    def q_posterior_mean_variance(self, x0, xt, t):
        mean = (
            _extract(self.posterior_mean_coef1, t, xt.shape) * x0
            + _extract(self.posterior_mean_coef2, t, xt.shape) * xt
        )
        log_var_clipped = _extract(self.posterior_log_variance_clipped, t, xt.shape)
        return mean, log_var_clipped

    def p_mean_variance(self, pred_noise, pred_v, xt, t):
        # x0 dự đoán từ epsilon (prediction_type="epsilon")
        x0_pred = (
            _extract(self.sqrt_recip_alphas_cumprod, t, xt.shape) * xt
            - _extract(self.sqrt_recipm1_alphas_cumprod, t, xt.shape) * pred_noise
        )
        x0_pred = x0_pred.clamp(-1.0, 1.0)

        model_mean = (
            _extract(self.posterior_mean_coef1, t, xt.shape) * x0_pred
            + _extract(self.posterior_mean_coef2, t, xt.shape) * xt
        )

        # Σθ(xt,t) = exp(v*log(beta_t) + (1-v)*log(beta_tilde_t))
        min_log = _extract(self.posterior_log_variance_clipped, t, xt.shape)
        max_log = _extract(self.log_betas, t, xt.shape)
        frac = (pred_v + 1.0) / 2.0  # v -> [0,1]
        model_log_variance = frac * max_log + (1.0 - frac) * min_log
        return model_mean, model_log_variance

    def vlb_loss(self, pred_noise, pred_v, x0, xt, t):
        """
        - stop-gradient trên mean (chỉ dùng pred_noise.detach()) để Lvlb chỉ
          update nhánh dự đoán variance (v), đúng như paper.
        - t == 0 dùng discretized NLL, các t khác dùng KL.
        - Trả về giá trị đã average theo batch (đơn vị bits/dim).
        """
        x0, xt = x0.double(), xt.double()
        true_mean, true_log_var = self.q_posterior_mean_variance(x0, xt, t)
        model_mean, model_log_var = self.p_mean_variance(
            pred_noise.double().detach(), pred_v.double(), xt, t
        )

        kl = normal_kl(true_mean, true_log_var, model_mean, model_log_var)
        kl = mean_flat(kl) / math.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x0, means=model_mean, log_scales=0.5 * model_log_var
        )
        decoder_nll = mean_flat(decoder_nll) / math.log(2.0)

        vlb = torch.where(t == 0, decoder_nll, kl)
        return vlb.mean().float()


def plot_mnist_images(dataset):
    fig, axs = plt.subplots(nrows=2, ncols=5, figsize=(10, 5))
    axs = axs.ravel()
    
    for i in range(10):
        image = np.array(dataset[i][0]).reshape(28, 28)
        axs[i].imshow(image, cmap='gray')
        axs[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('./figures/original_images.png')


def plot_mnist_images_noise(dataset): 
    fig, axs = plt.subplots(nrows=2, ncols=5, figsize=(10, 5))
    axs = axs.ravel()
    
    for i in range(10):
        noise = torch.randn(dataset[0][0].shape)
        timesteps = torch.LongTensor([199])
        noisy_image = noise_scheduler.add_noise(dataset[0][0], noise, timesteps)
        image = torchvision.transforms.ToPILImage()(noisy_image.squeeze(1)).resize((256,256))
        axs[i].imshow(image, cmap='gray')
        axs[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('./figures/noisy_images.png')
    plt.show()


def transform(dataset, config):
    preprocess = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(
                (config.image_size, config.image_size)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Lambda(lambda x: 2*(x-0.5)),
        ]
    )
    data = [(preprocess(image), label) for image, label in dataset]
    return data