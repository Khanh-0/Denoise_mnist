import torch
import torchvision
import torchvision.datasets as datasets
from accelerate.utils import set_seed
import accelerate
import diffusers

import argparse

from tqdm.auto import tqdm

from config import *
from model import * 
from utils import * 

def train(config, model, optimizer, lr_scheduler, train_loader, noise_scheduler):

    accelerator = accelerate.Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
    )

    
    model, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, lr_scheduler
    )

    # Learned Variance: cần Lhybrid = Lsimple + lambda * Lvlb (paper Improved DDPM, lambda=0.001)
    vlb_helper = VLBHelper(noise_scheduler, accelerator.device)

    for epoch in range(config.num_epochs):
        progress_bar = tqdm(total=len(train_loader),
                            disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in enumerate(train_loader):
            clean_images, labels = batch
            #clean_images = batch['images']

            noise = torch.randn(clean_images.shape).to(clean_images.device)
            batch_size = clean_images.shape[0]

            # Sample a set of random time steps for each image in mini-batch
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=clean_images.device)
            noise_scheduler.alphas_cumprod = noise_scheduler.alphas_cumprod.to(clean_images.device)
            noisy_images=noise_scheduler.add_noise(clean_images, noise, timesteps)
            
            with accelerator.accumulate(model):
                model_output = model(noisy_images, timesteps, class_labels = labels).sample
                pred_noise, pred_v = torch.chunk(model_output, 2, dim=1)  # channel 0: epsilon, channel 1: v

                simple_loss = torch.nn.functional.mse_loss(pred_noise.float(), noise.float())

                # Lvlb: KL/NLL giữa q(x_{t-1}|xt,x0) và p_theta(x_{t-1}|xt).
                # pred_noise được detach bên trong vlb_loss -> chỉ nhánh v (variance) nhận gradient từ Lvlb.
                vlb_loss = vlb_helper.vlb_loss(pred_noise, pred_v, clean_images, noisy_images, timesteps)

                loss = simple_loss + config.lambda_vlb * vlb_loss

                accelerator.backward(loss)

                accelerator.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
            progress_bar.update(1)
            logs = {
                "loss" : loss.detach().item(),
                "simple" : simple_loss.detach().item(),
                "vlb" : vlb_loss.detach().item(),
                "lr" : lr_scheduler.get_last_lr()[0],
            }
            progress_bar.set_postfix(**logs)
    
    model = accelerator.unwrap_model(model)
   
    return model


if __name__ == "__main__":
    
    set_seed(config.seed)

    parser = argparse.ArgumentParser()

    parser.add_argument("-e", "--epochs", type=float, help="How many epochs to train", default= config.num_epochs)
    parser.add_argument("-l", "--learning_rate", type=float, help="Learning rate", default=1e-4)
    parser.add_argument("-b", "--batch_size", type=float, help="Batch size", default=32)

    args = parser.parse_args()

    config.num_epochs = args.epochs
    config.learning_rate = args.learning_rate
    config.train_batch_size = args.batch_size
    config.eval_batch_size = args.batch_size

    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=None)
    dataset = transform(dataset, config)

    train_loader = torch.utils.data.DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config.learning_rate)
    lr_scheduler = diffusers.optimization.get_cosine_schedule_with_warmup(optimizer=optimizer, 
                                                                          num_warmup_steps=config.lr_warmpup_steps, 
                                                                          num_training_steps=len(train_loader) * config.num_epochs)

    
    model = train(config, model, optimizer, lr_scheduler, train_loader, noise_scheduler) 
    torch.save(
    model.state_dict(),
    "./model/checkpoint.pth",
    )