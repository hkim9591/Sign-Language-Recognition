import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from config import *
from model import SLR

# ==== Custom Dataset ====

class AllSignsDataset(Dataset):
    def __init__(self, X, y, non_empty_frame_idxs):
        self.X = X
        self.y = y
        self.non_empty_frame_idxs = non_empty_frame_idxs

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
            torch.tensor(self.non_empty_frame_idxs[idx], dtype=torch.long)
        )

# ==== Weight Decay Callback ====

class WeightDecayCallback:
    def __init__(self, model, weight_decay):
        self.model = model
        self.weight_decay = weight_decay

    def apply(self):
        with torch.no_grad():
            for param in self.model.parameters():
                param.data -= self.weight_decay * param.data

# ==== Learning Rate Scheduler Callback ====

def get_lr_scheduler(optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# ==== Print Info ====

def print_shape_dtype(l, names):
    for e, n in zip(l, names):
        print(f'{n} shape: {e.shape}, dtype: {e.dtype}')

# ==== Calculation ====

# def compute_measurement_percentage(X, idxs, label):
#     percentage = (X[:, :, idxs] != 0).sum() / X[:, :, idxs].size / P_DATA_FILLED * 1e4
#     print(f'{label} MEASUREMENTS: {percentage:.2f}%')
#     return percentage

def compute_mean_std(X, idxs, label, device):
    # Initialize mean and std arrays in numpy
    mean_x = np.zeros(idxs.size, dtype=np.float32)
    mean_y = np.zeros(idxs.size, dtype=np.float32)
    std_x = np.zeros(idxs.size, dtype=np.float32)
    std_y = np.zeros(idxs.size, dtype=np.float32)

    # Convert X to numpy and reshape similarly to the original code
    reshaped = np.transpose(X[:, :, idxs], [2, 3, 0, 1]).reshape([idxs.size, N_DIMS, -1])

    # Loop through reshaped array to calculate mean and std for each joint and dimension
    for col, joint in enumerate(reshaped):
        for dim, coord_values in enumerate(joint):
            # Find non-zero values for each coordinate dimension
            nonzero_vals = coord_values[coord_values != 0]
            if dim == 0:
                mean_x[col] = nonzero_vals.mean()
                std_x[col] = nonzero_vals.std()
            elif dim == 1:
                mean_y[col] = nonzero_vals.mean()
                std_y[col] = nonzero_vals.std()

    # Stack the results into mean and std arrays
    mean = np.stack([mean_x, mean_y], axis=1)
    std = np.stack([std_x, std_y], axis=1)

    # Convert numpy arrays to PyTorch tensors before returning
    mean_tensor = torch.tensor(mean, dtype=torch.float32, device=device)
    std_tensor = torch.tensor(std, dtype=torch.float32, device=device)

    return mean_tensor, std_tensor

# ==== Main ====

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Clear GPU memory
    torch.cuda.empty_cache()

    # Load Data
    print("Loading...")
    if USE_VAL:
        X_train = np.load(f'{ROOT_DIR}/X_train.npy', mmap_mode='r')
        y_train = np.load(f'{ROOT_DIR}/y_train.npy', mmap_mode='r')
        NON_EMPTY_FRAME_IDXS_TRAIN = np.load(f'{ROOT_DIR}/NON_EMPTY_FRAME_IDXS_TRAIN.npy', mmap_mode='r')
        print(f"Training set loaded, total: {X_train.shape}")
        X_val = np.load(f'{ROOT_DIR}/X_val.npy', mmap_mode='r')
        y_val = np.load(f'{ROOT_DIR}/y_val.npy', mmap_mode='r')
        NON_EMPTY_FRAME_IDXS_VAL = np.load(f'{ROOT_DIR}/NON_EMPTY_FRAME_IDXS_VAL.npy', mmap_mode='r')
    else:
        X_train = np.load(f'{ROOT_DIR}/X.npy')
        y_train = np.load(f'{ROOT_DIR}/y.npy')
        NON_EMPTY_FRAME_IDXS_TRAIN = np.load(f'{ROOT_DIR}/NON_EMPTY_FRAME_IDXS.npy')

    print_shape_dtype([X_train, y_train, NON_EMPTY_FRAME_IDXS_TRAIN], ['X_train', 'y_train', 'NON_EMPTY_FRAME_IDXS_TRAIN'])

    best_n_components = 50

    # Load the best model
    with open(f'pca_model_{best_n_components}.pkl', 'rb') as f:
        best_model_data = pickle.load(f)
        best_pca = best_model_data['pca']
        best_scaler = best_model_data['scaler']

    
    # Compute and print percentages
    P_DATA_FILLED = (NON_EMPTY_FRAME_IDXS_TRAIN != -1).sum() / NON_EMPTY_FRAME_IDXS_TRAIN.size * 100

    # P_LIPS_MEASUREMENTS = compute_measurement_percentage(X_train, LIPS_IDXS, "P_LIPS")
    # P_LEFT_HAND_MEASUREMENTS = compute_measurement_percentage(X_train, LEFT_HAND_IDXS, "P_LEFT_HAND")
    # P_POSE_MEASUREMENTS = compute_measurement_percentage(X_train, POSE_IDXS, "P_POSE")

    # Compute mean and std
    LIPS_MEAN, LIPS_STD = compute_mean_std(X_train, LIPS_IDXS, "Lips", device)
    LEFT_HANDS_MEAN, LEFT_HANDS_STD = compute_mean_std(X_train, LEFT_HAND_IDXS, "Left Hand", device)
    POSE_MEAN, POSE_STD = compute_mean_std(X_train, POSE_IDXS, "Pose", device)

    
    # Create model
    model = SLR(
        input_size=INPUT_SIZE,
        n_cols=N_COLS,
        n_dims=N_DIMS,
        num_classes=NUM_CLASSES,
        classifier_dropout_ratio=CLASSIFIER_DROPOUT_RATIO,
        lips_mean=LIPS_MEAN,
        lips_std=LIPS_STD,
        left_hands_mean=LEFT_HANDS_MEAN,
        left_hands_std=LEFT_HANDS_STD,
        pose_mean=POSE_MEAN,
        pose_std=POSE_STD,
        num_blocks=NUM_BLOCKS,
    ).to(device)

    print(model)
    print(f'Model initialized with {sum(p.numel() for p in model.parameters())} parameters.')

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = get_lr_scheduler(optimizer)
    weight_decay_callback = WeightDecayCallback(model, weight_decay=1e-5)

    # Dataset and DataLoader
    dataset = AllSignsDataset(X_train, y_train, NON_EMPTY_FRAME_IDXS_TRAIN)
    loader = DataLoader(dataset, batch_size=BATCH_ALL_SIGNS_N * NUM_CLASSES, shuffle=True)

    # Training loop
    model.train()
    for epoch in range(N_EPOCHS):
        total_loss = 0
        for batch in loader:
            frames, labels, frame_idxs = [x.to(device) for x in batch]

            optimizer.zero_grad()
            outputs = model(frames, frame_idxs)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

            # Simulate weight decay callback
            weight_decay_callback.apply()

            total_loss += loss.item()

        scheduler.step()

        if VERBOSE:
            print(f"Epoch {epoch+1}/{N_EPOCHS} - Loss: {total_loss/len(loader):.4f}")

        # Optional validation
        if USE_VAL and (epoch + 1) % 1 == 0:
            model.eval()
            with torch.no_grad():
                X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
                y_val_tensor = torch.tensor(y_val, dtype=torch.long, device=device)
                val_idxs_tensor = torch.tensor(NON_EMPTY_FRAME_IDXS_VAL, dtype=torch.long, device=device)

                outputs = model(X_val_tensor, val_idxs_tensor)
                val_loss = F.cross_entropy(outputs, y_val_tensor)
                val_acc = (outputs.argmax(dim=-1) == y_val_tensor).float().mean()

                print(f"Validation Loss: {val_loss.item():.4f}, Accuracy: {val_acc.item():.4f}")
            model.train()
