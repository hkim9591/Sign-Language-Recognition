import torch
import pickle
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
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
    batch = next(iter(val_loader))

    # Convert batch to NumPy for PCA processing
    batch_np = batch.numpy() if isinstance(batch, torch.Tensor) else np.array(batch)
    
    # Create output directory if it doesn't exist
    import os
    os.makedirs("./report/pca_components", exist_ok=True)
    
    # 1. Visualize the explained variance ratio
    plt.figure(figsize=(10, 6))
    explained_variance = best_pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(explained_variance) + 1), explained_variance)
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Explained Variance by Component')
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
    plt.axhline(y=0.95, color='r', linestyle='-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance')
    
    plt.tight_layout()
    plt.savefig("./report/pca_components/explained_variance.png")
    plt.close()
    
    # 2. Visualize the principal components (face landmarks)
    # Each component is a direction in the feature space
    components = best_pca.components_
    
    # Get the mean shape
    if hasattr(best_scaler, 'mean_'):
        mean_shape = best_scaler.mean_
    else:
        # If scaler doesn't store the mean, calculate it from training data
        train_batch = next(iter(train_loader))
        train_np = train_batch.numpy() if isinstance(train_batch, torch.Tensor) else np.array(train_batch)
        mean_shape = np.mean(train_np, axis=0)
    
    # Reshape mean and components for visualization (from 1D to 2D points)
    n_landmarks = mean_shape.shape[0] // 2
    mean_shape_2d = np.reshape(mean_shape, (n_landmarks, 2))
    
    # Visualize top components
    top_n = min(10, best_n_components)  # Visualize top 10 or all if less than 10
    
    plt.figure(figsize=(15, 15))
    for i in range(top_n):
        component = components[i]
        component_2d = np.reshape(component, (n_landmarks, 2))
        
        # Scale the component for visualization
        # The magnitude can be scaled based on eigenvalues for better visualization
        scale_factor = np.sqrt(best_pca.explained_variance_[i]) * 3
        
        # Plot the mean shape and the effect of adding/subtracting the component
        plt.subplot(5, 2, i+1)
        
        # Mean shape
        plt.scatter(mean_shape_2d[:, 0], mean_shape_2d[:, 1], c='blue', alpha=0.5, s=5, label='Mean')
        
        # Mean + component
        plus_comp = mean_shape_2d + scale_factor * component_2d
        plt.scatter(plus_comp[:, 0], plus_comp[:, 1], c='red', alpha=0.5, s=5, label='+Component')
        
        # Mean - component
        minus_comp = mean_shape_2d - scale_factor * component_2d
        plt.scatter(minus_comp[:, 0], minus_comp[:, 1], c='green', alpha=0.5, s=5, label='-Component')
        
        # Add arrows to show direction of variation
        for j in range(0, n_landmarks, max(1, n_landmarks // 50)):  # Plot a subset of arrows to avoid clutter
            plt.arrow(mean_shape_2d[j, 0], mean_shape_2d[j, 1], 
                     scale_factor * component_2d[j, 0], scale_factor * component_2d[j, 1],
                     head_width=0.01, head_length=0.02, fc='black', ec='black', alpha=0.3)
        
        plt.title(f'Component {i+1} ({explained_variance[i]*100:.2f}% variance)')
        if i == 0:
            plt.legend()
        
        plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig("./report/pca_components/top_components.png")
    plt.close()
    
    # 3. Visualize the transformation of samples along principal components
    for sample_idx in range(min(5, len(batch_np))):
        sample = batch_np[sample_idx]
        scaled_sample = best_scaler.transform(sample.reshape(1, -1))
        
        # Get the PCA coordinates
        transformed = best_pca.transform(scaled_sample)[0]
        
        # Visualize sample in original and PCA space
        plt.figure(figsize=(15, 6))
        
        # Original sample
        sample_2d = np.reshape(sample, (n_landmarks, 2))
        plt.subplot(1, 2, 1)
        plt.scatter(sample_2d[:, 0], sample_2d[:, 1], c='blue', s=10)
        plt.title(f'Original Sample {sample_idx+1}')
        plt.axis('equal')
        
        # Scree plot with this sample's component values highlighted
        plt.subplot(1, 2, 2)
        sorted_idx = np.argsort(np.abs(transformed))[::-1]  # Sort by absolute value
        component_nums = np.arange(1, len(transformed) + 1)
        
        # Bar chart of component contributions
        plt.bar(component_nums, np.abs(transformed), alpha=0.5)
        plt.bar(component_nums[sorted_idx[:10]], np.abs(transformed[sorted_idx[:10]]), 
                color='red', label='Top 10 Components')
        
        plt.xlabel('Principal Component')
        plt.ylabel('Absolute Coefficient Value')
        plt.title(f'Sample {sample_idx+1} PCA Coefficients')
        plt.xticks(np.arange(0, best_n_components + 1, 5))
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f"./report/pca_components/sample_{sample_idx+1}_pca_coeffs.png")
        plt.close()
        
        # 4. Progressive reconstruction using increasing number of components
        steps = [1, 5, 10, 25, 50]
        plt.figure(figsize=(15, 10))
        
        for i, n_comp in enumerate(steps):
            # Use only the first n_comp components
            reduced_transform = np.zeros_like(transformed)
            reduced_transform[:n_comp] = transformed[:n_comp]
            
            # Reconstruct using limited components
            inv_transformed = best_pca.inverse_transform(reduced_transform)
            reconstruction = best_scaler.inverse_transform(inv_transformed.reshape(1, -1))[0]
            reconstruction_2d = np.reshape(reconstruction, (n_landmarks, 2))
            
            # Calculate reconstruction error
            mse = np.mean((sample - reconstruction) ** 2)
            
            # Plot
            plt.subplot(2, 3, i+1)
            plt.scatter(sample_2d[:, 0], sample_2d[:, 1], c='blue', alpha=0.5, s=5, label='Original')
            plt.scatter(reconstruction_2d[:, 0], reconstruction_2d[:, 1], c='red', alpha=0.5, s=5, 
                      label=f'{n_comp} Components')
            plt.title(f'{n_comp} Components (MSE: {mse:.6f})')
            if i == 0:
                plt.legend()
            plt.axis('equal')
        
        # Also show original for comparison
        plt.subplot(2, 3, 6)
        plt.scatter(sample_2d[:, 0], sample_2d[:, 1], c='blue', s=5)
        plt.title('Original Sample')
        plt.axis('equal')
        
        plt.tight_layout()
        plt.savefig(f"./report/pca_components/sample_{sample_idx+1}_reconstruction.png")
        plt.close()