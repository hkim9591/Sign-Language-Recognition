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
            nn.ReLU(),
            nn.Linear(200, bottleneck_size),  # Additional layer for a deeper representation
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 200),  # Match encoder size
            nn.ReLU(),
            nn.Linear(200, (FACE_IDX_END - FACE_IDX_START) * 2)
        )
        
    def _normalize(self, x_flat):
        # x_flat: (B, 936)
        B = x_flat.size(0)
        pts = x_flat.view(B, -1, 2)              # (B, 468, 2)
        mean = pts.mean(dim=1, keepdim=True)     # (B, 1, 2)
        std  = pts.std(dim=[1,2], keepdim=True)  # (B, 1, 1)
        std[std == 0] = 1.0
        pts_norm = (pts - mean) / std
        flat = pts_norm.view(B, -1)              # (B, 936)
        return flat, mean, std

    def _denormalize(self, flat_dec, mean, std):
        B = flat_dec.size(0)
        pts = flat_dec.view(B, -1, 2)            # (B, 468, 2)
        pts_denorm = pts * std + mean
        return pts_denorm.view(B, -1)            # (B, 936)

    def forward(self, x):
        x, m, s = self._normalize(x)
        x = self.encoder(x)
        x = self.decoder(x)
        x = self._denormalize(x, m, s)
        return x

    def encode(self, x):
        x, m, s = self._normalize(x)
        x = self.encoder(x)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}\n")

    # Try for different size bottlenecks
    face_encoder_100 = Face_landmark_encoder(bottleneck_size=100)
    face_encoder_100.to(device)

    face_encoder_50 = Face_landmark_encoder(bottleneck_size=50)
    face_encoder_50.to(device)

    face_encoder_25 = Face_landmark_encoder(bottleneck_size=25)
    face_encoder_25.to(device)

    face_encoder_10 = Face_landmark_encoder(bottleneck_size=10)
    face_encoder_10.to(device)

    if os.path.exists("face_dataset.pkl"):
        with open('face_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
    else:
        start_time = time.time()
        dataset = FaceData('./data', num_workers=8)
        print(f"Took {time.time() - start_time:.4f} seconds to load data")

        with open('face_dataset.pkl', 'wb') as f:
            pickle.dump(dataset, f)

    train_size = int(0.8 * len(dataset))
    print(f"\nTraining data size: {train_size} frames\n")
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])


    train_loader = DataLoader(train_dataset, batch_size=10000, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=10000, shuffle=False)


    # Loss function and optimizer
    criterion = nn.MSELoss()  # Mean Squared Error loss for reconstruction
    optimizer_100 = optim.Adam(face_encoder_100.parameters(), lr=5e-4)
    optimizer_50 = optim.Adam(face_encoder_50.parameters(), lr=5e-4)
    optimizer_25 = optim.Adam(face_encoder_25.parameters(), lr=5e-4)
    optimizer_10 = optim.Adam(face_encoder_10.parameters(), lr=5e-4)

    epochs = 30
    training_loss_report_100, val_loss_report_100 = face_encoder_100.train_model(train_loader, device, criterion, optimizer_100, epochs, val_loader=val_loader)
    torch.save(face_encoder_100.state_dict(), 'face_encoder_100.pth')

    training_loss_report_50, val_loss_report_50 = face_encoder_50.train_model(train_loader, device, criterion, optimizer_50, epochs, val_loader=val_loader)
    torch.save(face_encoder_50.state_dict(), 'face_encoder_50.pth')

    training_loss_report_25, val_loss_report_25 = face_encoder_25.train_model(train_loader, device, criterion, optimizer_25, epochs, val_loader=val_loader)
    torch.save(face_encoder_25.state_dict(), 'face_encoder_25.pth')

    training_loss_report_10, val_loss_report_10 = face_encoder_10.train_model(train_loader, device, criterion, optimizer_10, epochs, val_loader=val_loader)
    torch.save(face_encoder_10.state_dict(), 'face_encoder_10.pth')

    # For Bottleneck 100
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs), training_loss_report_100[1:], marker='o', linestyle='-', color='b', label='Training Loss')
    if val_loss_report_100:
        # Move to CPU and convert to NumPy before plotting
        plt.plot(range(1, epochs), np.array(val_loss_report_100[1:]), marker='s', linestyle='-', color='r', label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Autoencoder Training & Validation Loss (Bottleneck 100)')
    plt.legend()
    plt.grid(True)
    plt.savefig("training_validation_loss_100.png")
    plt.show()

    # For Bottleneck 50
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs), training_loss_report_50[1:], marker='o', linestyle='-', color='g', label='Training Loss')
    if val_loss_report_50:
        # Move to CPU and convert to NumPy before plotting
        plt.plot(range(1, epochs), np.array(val_loss_report_50[1:]), marker='s', linestyle='-', color='orange', label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Autoencoder Training & Validation Loss (Bottleneck 50)')
    plt.legend()
    plt.grid(True)
    plt.savefig("training_validation_loss_50.png")
    plt.show()

    # For Bottleneck 25
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs), training_loss_report_25[1:], marker='o', linestyle='-', color='c', label='Training Loss')
    if val_loss_report_25:
        # Move to CPU and convert to NumPy before plotting
        plt.plot(range(1, epochs), np.array(val_loss_report_25[1:]), marker='s', linestyle='-', color='purple', label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Autoencoder Training & Validation Loss (Bottleneck 25)')
    plt.legend()
    plt.grid(True)
    plt.savefig("training_validation_loss_25.png")
    plt.show()

    # For Bottleneck 10
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs), training_loss_report_10[1:], marker='o', linestyle='-', color='m', label='Training Loss')
    if val_loss_report_10:
        # Move to CPU and convert to NumPy before plotting
        plt.plot(range(1, epochs), np.array(val_loss_report_10[1:]), marker='s', linestyle='-', color='brown', label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Autoencoder Training & Validation Loss (Bottleneck 10)')
    plt.legend()
    plt.grid(True)
    plt.savefig("training_validation_loss_10.png")
    plt.show()