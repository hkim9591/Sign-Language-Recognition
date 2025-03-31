import numpy as np
import pandas as pd
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import time
import matplotlib.pyplot as plt
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import concurrent
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import freeze_support
import pickle

MAX_FRAMES = 299
MIN_FRAMES = 2

FACE_IDX_START = 0
FACE_IDX_END = 468
LEFT_IDX_START = 468
LEFT_IDX_END = 489
POSE_IDX_START = 489
POSE_IDX_END = 522
RIGHT_IDX_START = 522
RIGHT_IDX_END = 543

TOTAL_LANDMARKS = 543


class FaceData(Dataset):
    def __init__(self, path, labels_path='labels.parqet', num_workers=4):
        self.path = path
        self.labels = pd.read_parquet(os.path.join(path, labels_path))
        print("Loading data...")

        # Load all data with parallel processing
        self.all_face_data = self._load_all_data(num_workers)
        print("Finished Loading data...")

    def _load_all_data(self, num_workers):
        """Loads data while dynamically calculating total frame count."""
        N = len(self.labels)
        #N = 100
        all_videos = []

        def process_video(idx):
            """Process a single video file, returning the number of valid frames and their data."""
            try:
                data_path = os.path.join(self.path, self.labels['path'][idx])
                data = pd.read_parquet(data_path)
                unique_frames = data['frame'].unique()
                frames_data = []
                
                for frame in unique_frames:
                    frame_data = data[data['frame'] == frame][['x', 'y']].values
                    if frame_data.shape[0] >= FACE_IDX_END - FACE_IDX_START:
                        face_data = frame_data[FACE_IDX_START:FACE_IDX_END]
                        if not np.isnan(face_data).any():
                            frames_data.append(face_data.flatten())

                if frames_data:
                    frames_array = np.array(frames_data, dtype=np.float32)
                    return frames_array.shape[0], frames_array  # Return frame count and data
                return 0, None  # No valid frames found
            except:
                return 0, None  # Error case

        # Parallel execution
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(process_video, idx) for idx in range(N)]
            
            # tqdm for tracking video processing
            total_frames = 0
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing videos"):
                frame_count, video_data = future.result()
                if frame_count > 0:
                    all_videos.append(video_data)
                    total_frames += frame_count

        # If no valid frames, return empty array
        if total_frames == 0:
            return np.empty((0, (FACE_IDX_END - FACE_IDX_START) * 2), dtype=np.float32)

        # Preallocate memory and fill it
        all_data = np.zeros((total_frames, (FACE_IDX_END - FACE_IDX_START) * 2), dtype=np.float32)
        index = 0
        for video_data in all_videos:
            num_frames = video_data.shape[0]
            all_data[index : index + num_frames] = video_data
            index += num_frames

        return all_data

    def __len__(self):
        return self.all_face_data.shape[0]

    def __getitem__(self, idx):
        return self.all_face_data[idx, :]


class Face_landmark_encoder(nn.Module):
    def __init__(self, bottleneck_size= 100):
        super(Face_landmark_encoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear((FACE_IDX_END - FACE_IDX_START) * 2, 200),  # Increase width
            nn.Tanh(),
            nn.Linear(200, bottleneck_size),  # Additional layer for a deeper representation
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 200),  # Match encoder size
            nn.Tanh(),
            nn.Linear(200, (FACE_IDX_END - FACE_IDX_START) * 2)
        )
        
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def validate(self, data_loader, device, loss_criteria):
        self.to(device)
        loss = 0.0
        for batch in data_loader:

            face_data = batch.to(device)
            
            # Forward pass
            output = self.forward(face_data)
            
            # Compute loss
            loss += loss_criteria(output, face_data)
            
        loss = loss / len(data_loader)

        return loss
    
    def train_model(self, data_loader, device, loss_criteria, optimizer, epochs, val_loader=None):
        print(f"Training face landmark autoencoder ({self.count_parameters()} parameters)...")
        
        self.to(device)
        start_time = time.time()
        loss_report, val_report = [], []
        
        for epoch in range(epochs):
            self.train()
            running_loss = 0.0

            progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
            
            for batch in progress_bar:
                face_data = batch.to(device)  # Move batch to device
                
                # Forward pass
                output = self(face_data)
                loss = loss_criteria(output, face_data)
                
                optimizer.zero_grad()  # Reset gradients
                loss.backward()  # Backpropagation
                
                optimizer.step()  # Update weights
                
                running_loss += loss.item()
                progress_bar.set_postfix(loss=loss.item())

            avg_loss = running_loss / len(data_loader)
            loss_report.append(avg_loss)
            loss_print_str = f'Epoch [{epoch+1}/{epochs}], Training Loss: {avg_loss:.6f}'
            
            if val_loader:
                with torch.no_grad():
                    val_loss = self.validate(val_loader, device, loss_criteria)
                    val_report.append(val_loss)
                    loss_print_str += f' Validation Loss: {val_loss:.6f}'
            print(loss_print_str)
        
        print(f'\nTraining Completed in {time.time() - start_time:.2f} seconds.')
        return loss_report, torch.tensor(val_report).to("cpu").tolist()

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

    bottleneck_size= 10
    model = Face_landmark_encoder(bottleneck_size)

    # Load the saved parameters
    model.load_state_dict(torch.load(f'./report/2_layer_tanh/b_{bottleneck_size}/face_encoder_{bottleneck_size}.pth', weights_only=False))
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
        plt.savefig(f"./report/2_layer_tanh/b_{bottleneck_size}/viz/test_{i+1}.png")

    # Keep plots open until manually closed
    plt.show()
