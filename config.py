from dataclasses import dataclass


@dataclass
class Config:
    image_size = 32

    in_channels = 1
    out_channels = 2

    layers_per_block = 4
    model_channels = (128, 128, 256, 512)
    down_attn = (False, True, True, True)
    up_attn = (True, True, True, False)

    num_train_timesteps = 1000

    train_batch_size = 32
    eval_batch_size = 32

    fourier_scale = 30.0
    num_classes = 10
    
    lambda_vlb = 0.001

    num_epochs = 15
    gradient_accumulation_steps = 1
    learning_rate = 1e-4
    lr_warmpup_steps = 500

    mixed_precision = "fp16"
    seed = 42

config = Config()