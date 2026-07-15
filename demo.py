# Imports
import torch
import torchvision
import torchvision.datasets as datasets

#import datasets
import diffusers
import accelerate

from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import os
import PIL

import argparse

from config import config
from utils import * 
from model import *
from train import *



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # MNIST training data 
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=None)

    # Plots the first ten images
    plot_mnist_images(dataset)

    # Transform images 
    dataset = transform(dataset, config)

    # Plot first ten images with Gaussian noise added
    plot_mnist_images_noise(dataset)

    # loads model from checkpoint trained for 5 epochs 

    state_dict = torch.load("./model/checkpoint.pth", map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Sinh nhiều ảnh với nhiều seed khác nhau
    for digit in range(10):
        sample(
            model,
            noise_scheduler,
            seed=0,
            class_labels=digit,
            save_process_dir=f"./figures/{digit}"
        )