import torch
import numpy as np



from torcheval.metrics import FrechetInceptionDistance
from data.data_generators.QuadNIST import QuadNIST, FilteredQuadNIST
from data.data_generators.ShiftedMNIST import ShiftedMNIST
from torch.utils.data import DataLoader, Dataset
from src.QuadNISTClassifier import QuadNISTClassifier, NoiseAwareQuadNISTClassifier
from src.QuadNISTDiffusion import QuadNISTDiffusion
from src.ShiftedMNISTSegmenter import SimpleUNet, NoiseAwareUNet
from src.MNISTLeNet import LargeLeNet5
from src.Logics import FuzzyLogic, AdvancedConstraints
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def testQuadNIST_row():
    NUM_SAMPLES = 11
    ROWS = 1
    COLS = 11

    validation_dataset = QuadNIST(train=False, root='./data')

    # Set shuffle=True to get 9 random images every time you run the script
    dataloader = DataLoader(validation_dataset, batch_size=1, shuffle=True)

    fig, axes = plt.subplots(ROWS, COLS, figsize=(COLS * 2.5, ROWS * 3))

    with torch.no_grad():
        axes = axes.flatten() if NUM_SAMPLES > 1 else [axes]
        data_iterator = iter(dataloader)

        for idx in range(NUM_SAMPLES):
            image, label = next(data_iterator)

            # Squeeze channel index to form clean 2D grayscale image
            image_2d = image.squeeze()


            title_text = (
                f'D: {label['digit'].item()} Q: {label['quadrant'].item()}'
            )

            axes[idx].imshow(image_2d, cmap='gray')
            axes[idx].set_title(title_text, fontsize=20)
            axes[idx].axis('off')

    plt.tight_layout()
    plt.show()

def testShiftedMNIST_row():
    NUM_SAMPLES = 11
    ROWS = 1
    COLS = 11

    validation_dataset = ShiftedMNIST(train=False, root='./data')

    # Set shuffle=True to get 9 random images every time you run the script
    dataloader = DataLoader(validation_dataset, batch_size=1, shuffle=True)

    fig, axes = plt.subplots(ROWS, COLS, figsize=(COLS * 2.5, ROWS * 3))

    with torch.no_grad():
        axes = axes.flatten() if NUM_SAMPLES > 1 else [axes]
        data_iterator = iter(dataloader)

        for idx in range(NUM_SAMPLES):
            image, label = next(data_iterator)

            # Squeeze channel index to form clean 2D grayscale image
            image_2d = image.squeeze()


            axes[idx].imshow(image_2d, cmap='gray')
            axes[idx].axis('off')

    plt.tight_layout()
    plt.show()


# Run the function
testQuadNIST_row()
testShiftedMNIST_row()