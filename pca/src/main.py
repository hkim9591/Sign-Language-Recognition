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


import torch
import pickle
import numpy as np
from torch.utils.data import DataLoader, random_split

if __name__ == '__main__':
    seed = 42
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    with open('face_dataset.pkl', 'rb') as f:
        dataset = pickle.load(f)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=10000)
    val_loader = DataLoader(val_dataset, batch_size=10)

    best_n_components = 50

    # Load the best model
    with open(f'pca_model_{best_n_components}.pkl', 'rb') as f:
        best_model_data = pickle.load(f)
        best_pca = best_model_data['pca']
        best_scaler = best_model_data['scaler']

    # Fetch a batch of validation data
    batch = next(iter(val_loader))  # Assuming batch is a tensor

    # Convert batch to NumPy for PCA processing
    batch_np = batch.numpy() if isinstance(batch, torch.Tensor) else np.array(batch)
    
    # Initialize predictions
    prediction = np.zeros_like(batch_np)

    for i in range(len(batch_np)):
        sample = batch_np[i]  # Use integer indexing
        scaled_sample = best_scaler.transform(sample.reshape(1, -1))  # Reshape for transformation
        
        # Transform to PCA space and back
        transformed = best_pca.transform(scaled_sample)
        inv_transformed = best_pca.inverse_transform(transformed)
        
        # Store the inverse transformed sample
        prediction[i] = best_scaler.inverse_transform(inv_transformed)

        # Calculate error
        reconstruction_error = np.mean((sample - prediction[i]) ** 2)
        print(f"Sample {i+1} reconstruction MSE: {reconstruction_error:.6f}")

    # # Reshape batch and prediction for visualization
    prediction = np.reshape(prediction, (prediction.shape[0], prediction.shape[1] // 2, -1))
    batch_np = np.reshape(batch_np, (batch_np.shape[0], batch_np.shape[1] // 2, -1))
    print(f"Batch shape: {batch_np.shape}")
    print(f"prediction shape: {prediction.shape}")

    for i in range(min(10, len(batch))):  # Ensure we don't exceed available samples
        plt.figure()  # Create a new figure
        
        # Ensure the batch has the expected shape for 2D plotting
        # Assuming batch[i] has shape (num_points, 2)
        plt.scatter(batch_np[i, :, 0], batch_np[i, :, 1], c='blue', label="Ground Truth")
        plt.scatter(prediction[i, :, 0], prediction[i, :, 1], c='red', label="Prediction")
        
        plt.title(f"Sample {i+1}")
        plt.legend()
        plt.savefig(f"./report/pca_{best_n_components}/test_{i+1}.png")
        plt.close()  # Close figure to free memory
