import diffusers
from config import config

import torch
import os
import torchvision

from custom_unet import CustomUNet2D

# ------------------------------------------------------------------
# Model: dùng CustomUNet2D thay cho diffusers.UNet2DModel
# ------------------------------------------------------------------
model = CustomUNet2D(
    sample_size=config.image_size,
    in_channels=config.in_channels,
    out_channels=config.out_channels,
    layers_per_block=config.layers_per_block,
    block_out_channels=config.model_channels,
    down_attn=config.down_attn,
    up_attn=config.up_attn,
)
noise_scheduler = diffusers.DDPMScheduler(
    num_train_timesteps=config.num_train_timesteps,
    beta_schedule="squaredcos_cap_v2",
    prediction_type="epsilon",
    variance_type="learned_range",)

@torch.no_grad()
def sample(unet, scheduler, seed, class_labels=None, save_process_dir=None):
    torch.manual_seed(seed)

    if save_process_dir:
        if not os.path.exists(save_process_dir):
            os.mkdir(save_process_dir)
    def to_pill(img):
        # img đang ở khoảng [-1, 1] (giống lúc train) -> rescale về [0, 1]
        img =(img.clamp(-1,1)+1)/2
        return torchvision.transforms.ToPILImage()(img.squeeze(0))
    
    # How many timesteps for backward process
    timesteps = config.num_train_timesteps
    scheduler.set_timesteps(timesteps)
    image = torch.randn((1, config.in_channels, config.image_size, config.image_size)).to(model.device)
    num_steps = max(noise_scheduler.timesteps).numpy()

    for t in noise_scheduler.timesteps:
        label = torch.tensor([class_labels], device = image.device)
        model_output = unet(image, t, class_labels=label)['sample']
        image = scheduler.step(model_output, int(t), image, generator=None)['prev_sample']
        if save_process_dir:
            save_image = to_pill(image)
            save_image.resize((256, 256)).save(
                os.path.join(save_process_dir, "seed-" + str(seed) + "_" + f"{num_steps - t.numpy():03d}" + ".png"),
                format="png")

    return to_pill(image)
