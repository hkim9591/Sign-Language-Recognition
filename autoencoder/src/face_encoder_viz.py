import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
import pickle
from multiprocessing import freeze_support

from face_encoder_final import Face_landmark_encoder, FaceData, FACE_IDX_END, FACE_IDX_START

if __name__ == '__main__':

    # This is crucial for multiprocessing on Windows
    freeze_support()
    seed = 42
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    with open('face_dataset.pkl', 'rb') as f:
        dataset = pickle.load(f)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size],generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=10000)
    val_loader = DataLoader(val_dataset, batch_size=10)

    bottleneck_size= 25
    model = Face_landmark_encoder(bottleneck_size)

    # Load the saved parameters
    model.load_state_dict(torch.load(f'./face_encoder_{bottleneck_size}.pth', weights_only=False))
    model.eval()

    batch = next(iter(val_loader))
    prediction = model.forward(batch).detach().numpy()
    batch = batch.detach().numpy()
    prediction = np.reshape(prediction, (prediction.shape[0], prediction.shape[1]//2, -1))
    batch = np.reshape(batch, (batch.shape[0], batch.shape[1]//2, -1))

    # Plot each batch separately
    for i in range(10):
        # First window
        plt.figure()  # Create a new figure
        plt.scatter(batch[i, :, 0], batch[i, :, 1], c='blue', label="Ground Truth")
        plt.scatter(prediction[i, :, 0], prediction[i, :, 1], c='red', label="Prediction")
        plt.title(f"Sample {i+1}")
        plt.legend()
        plt.savefig(f"./viz/b_{bottleneck_size}/face_encoder_test_{i+1}.png")

    # Keep plots open until manually closed
    plt.show()
