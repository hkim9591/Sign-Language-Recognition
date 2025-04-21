import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
import pickle
from multiprocessing import freeze_support

from right_encoder_final import Right_Hand_landmark_encoder, RightHandData, RIGHT_IDX_END, RIGHT_IDX_START

if __name__ == '__main__':
    freeze_support()
    seed = 42
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    # Load preprocessed right hand dataset
    with open('right_hand_dataset.pkl', 'rb') as f:
        dataset = pickle.load(f)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=10000)
    val_loader = DataLoader(val_dataset, batch_size=10)

    # Load the trained right hand encoder model
    bottleneck_size = 10
    model = Right_Hand_landmark_encoder(bottleneck_size)
    model.load_state_dict(torch.load(f'./final_models/right_hand_encoder_{bottleneck_size}.pth', weights_only=False))
    model.eval()

    # Get a small batch from validation set for visualization
    batch = next(iter(val_loader))
    prediction = model.forward(batch).detach().numpy()
    batch = batch.detach().numpy()

    # Reshape for scatter plot
    num_points = RIGHT_IDX_END - RIGHT_IDX_START
    prediction = np.reshape(prediction, (prediction.shape[0], num_points, 2))
    batch = np.reshape(batch, (batch.shape[0], num_points, 2))

    # Visualize
    for i in range(min(10, batch.shape[0])):
        plt.figure()
        plt.scatter(batch[i, :, 0], batch[i, :, 1], c='blue', label="Ground Truth")
        plt.scatter(prediction[i, :, 0], prediction[i, :, 1], c='red', label="Prediction")
        plt.title(f"Right Hand Sample {i+1}")
        plt.legend()
        plt.savefig(f"./viz/b_{bottleneck_size}/right_test_{i+1}.png")

    plt.show()
