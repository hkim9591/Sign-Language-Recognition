import numpy as np
import pandas as pd
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torch.utils.data import Dataset, random_split
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
import concurrent.futures
from functools import partial
from multiprocessing import freeze_support
import pickle
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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

def train_pca_model(data, n_components, scaler=None):
    """
    Train a PCA model on the given data.
    
    Args:
        data: Input data for PCA
        n_components: Number of principal components to keep
        scaler: Optional pre-fitted scaler for the data
        
    Returns:
        pca: Trained PCA model
        scaler: Fitted scaler (if used)
        reconstruction_error: Mean squared error of reconstruction
    """
    start_time = time.time()
    print(f"Training PCA with {n_components} components...")
    
    # Scale the data if scaler is provided or create a new one
    if scaler is None:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data)
    else:
        scaled_data = scaler.transform(data)
    
    # Create and fit PCA model
    pca = PCA(n_components=n_components)
    transformed_data = pca.fit_transform(scaled_data)
    
    # Calculate reconstruction error
    reconstructed_data = pca.inverse_transform(transformed_data)
    reconstruction_error = np.mean((scaled_data - reconstructed_data) ** 2)
    
    print(f"PCA with {n_components} components completed in {time.time() - start_time:.2f} seconds.")
    print(f"Explained variance ratio: {sum(pca.explained_variance_ratio_):.4f}")
    print(f"Reconstruction MSE: {reconstruction_error:.6f}")
    
    return pca, scaler, reconstruction_error

def evaluate_pca(data_train, data_val, n_components, scaler=None):
    """
    Evaluate PCA performance on training and validation sets.
    
    Args:
        data_train: Training data
        data_val: Validation data
        n_components: Number of principal components to keep
        scaler: Optional pre-fitted scaler
        
    Returns:
        pca: Trained PCA model
        scaler: Fitted scaler
        train_error: Training reconstruction error
        val_error: Validation reconstruction error
    """
    # Train PCA on training data
    pca, scaler, train_error = train_pca_model(data_train, n_components, scaler)
    
    # Evaluate on validation data
    scaled_val_data = scaler.transform(data_val)
    transformed_val_data = pca.transform(scaled_val_data)
    reconstructed_val_data = pca.inverse_transform(transformed_val_data)
    val_error = np.mean((scaled_val_data - reconstructed_val_data) ** 2)
    
    print(f"Validation MSE: {val_error:.6f}")
    
    return pca, scaler, train_error, val_error

def plot_cumulative_variance(pca, n_components, save_path=None):
    """Plot the cumulative explained variance ratio."""
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, n_components + 1), cumulative_variance, marker='o', linestyle='-', color='b')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title('Cumulative Explained Variance vs Number of Components')
    plt.grid(True)
    
    # Add horizontal lines at common thresholds
    plt.axhline(y=0.8, color='r', linestyle='--', label='80% Variance')
    plt.axhline(y=0.9, color='g', linestyle='--', label='90% Variance')
    plt.axhline(y=0.95, color='orange', linestyle='--', label='95% Variance')
    
    # Find components needed for thresholds
    for threshold in [0.8, 0.9, 0.95]:
        components_needed = np.argmax(cumulative_variance >= threshold) + 1
        plt.annotate(f'{components_needed} components',
                     xy=(components_needed, threshold),
                     xytext=(components_needed + 5, threshold - 0.05),
                     arrowprops=dict(facecolor='black', shrink=0.05, width=1.5))
    
    plt.legend()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_comparison_errors(components_list, train_errors, val_errors, save_path=None):
    """Plot training and validation errors for different component sizes."""
    plt.figure(figsize=(10, 6))
    plt.plot(components_list, train_errors, marker='o', linestyle='-', color='b', label='Training Error')
    plt.plot(components_list, val_errors, marker='s', linestyle='-', color='r', label='Validation Error')
    plt.xlabel('Number of Components')
    plt.ylabel('Mean Squared Error')
    plt.title('PCA Reconstruction Error vs Number of Components')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    plt.show()


if __name__ == '__main__':
    # This is crucial for multiprocessing on Windows
    freeze_support()

    seed = 42
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} for tensor operations\n")

    # Load the dataset
    if os.path.exists("face_dataset.pkl"):
        with open('face_dataset.pkl', 'rb') as f:
            dataset = pickle.load(f)
        print("Loaded dataset from pickle file")
    else:
        start_time = time.time()
        dataset = FaceData('./data', num_workers=8)
        print(f"Took {time.time() - start_time:.4f} seconds to load data")

        with open('face_dataset.pkl', 'wb') as f:
            pickle.dump(dataset, f)
        print("Saved dataset to pickle file")

    # Split the dataset into training and validation sets
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    print(f"\nTraining data size: {train_size} frames")
    print(f"Validation data size: {val_size} frames\n")

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Convert dataset to numpy arrays for PCA
    train_data = np.vstack([train_dataset[i].numpy() if isinstance(train_dataset[i], torch.Tensor) 
                            else train_dataset[i] for i in range(len(train_dataset))])
    val_data = np.vstack([val_dataset[i].numpy() if isinstance(val_dataset[i], torch.Tensor) 
                          else val_dataset[i] for i in range(len(val_dataset))])
    
    print(f"Training data shape: {train_data.shape}")
    print(f"Validation data shape: {val_data.shape}\n")
    
    # Create and fit a scaler once to use with all PCA models
    scaler = StandardScaler()
    scaler.fit(train_data)
    
    # Train a full PCA model to analyze explained variance
    start_time = time.time()
    full_pca = PCA(n_components=min(200, train_data.shape[1]))
    scaled_train_data = scaler.transform(train_data)
    full_pca.fit(scaled_train_data)
    print(f"Full PCA analysis completed in {time.time() - start_time:.2f} seconds.\n")
    
    # Plot cumulative explained variance
    plot_cumulative_variance(full_pca, min(200, full_pca.n_components_), save_path="pca_cumulative_variance.png")
    
    # Train and evaluate PCA models with different component sizes
    components_list = [10, 25, 50, 100]
    train_errors = []
    val_errors = []
    
    for n_components in components_list:
        pca, _, train_error, val_error = evaluate_pca(train_data, val_data, n_components, scaler)
        
        # Save the model
        with open(f'pca_model_{n_components}.pkl', 'wb') as f:
            pickle.dump({'pca': pca, 'scaler': scaler}, f)
        
        train_errors.append(train_error)
        val_errors.append(val_error)
        print("-" * 50)
    
    # Plot comparison of errors
    plot_comparison_errors(components_list, train_errors, val_errors, save_path="pca_comparison_errors.png")
    
    # Find components needed for different variance thresholds
    for threshold in [0.8, 0.9, 0.95, 0.99]:
        cumulative_variance = np.cumsum(full_pca.explained_variance_ratio_)
        components_needed = np.argmax(cumulative_variance >= threshold) + 1
        print(f"Components needed for {threshold*100:.0f}% variance: {components_needed}")
    
    # Demonstrate reconstruction with best model
    best_model_idx = np.argmin(val_errors)
    best_n_components = components_list[best_model_idx]
    print(f"\nBest model has {best_n_components} components with validation error: {val_errors[best_model_idx]:.6f}")
    
    # Load the best model
    with open(f'pca_model_{best_n_components}.pkl', 'rb') as f:
        best_model_data = pickle.load(f)
        best_pca = best_model_data['pca']
        best_scaler = best_model_data['scaler']
    
    # Visualize reconstructions for a few examples
    n_examples = 5
    sample_indices = np.random.choice(len(val_data), n_examples, replace=False)
    
    for i, idx in enumerate(sample_indices):
        sample = val_data[idx].reshape(1, -1)
        scaled_sample = best_scaler.transform(sample)
        
        # Transform to PCA space and back
        transformed = best_pca.transform(scaled_sample)
        reconstructed = best_pca.inverse_transform(transformed)
        unscaled_reconstructed = best_scaler.inverse_transform(reconstructed)
        
        # Calculate error
        reconstruction_error = np.mean((sample - unscaled_reconstructed) ** 2)
        print(f"Sample {i+1} reconstruction MSE: {reconstruction_error:.6f}")