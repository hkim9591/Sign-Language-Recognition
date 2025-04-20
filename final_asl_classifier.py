# -*- coding: utf-8 -*-
"""
Refactored ASL Landmark Processing Script with Autoencoders
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib as mpl
# import seaborn as sn # Uncomment if seaborn plots are needed
import keras # Keep this if specific keras functions outside tf.keras are used
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.model_selection import GroupShuffleSplit
import glob
import sys
import os
import math
import gc
import sklearn
import scipy

# Optional: Import tensorflow_addons if using AdamW
try:
    import tensorflow_addons as tfa
    USING_ADAMW = True
except ImportError:
    USING_ADAMW = False
    print("tensorflow_addons not found. Using standard Adam optimizer.")


print(f'Tensorflow V{tf.__version__}')
print(f'Keras V{keras.__version__}')
print(f'PyTorch V{torch.__version__}')
print(f'Python V{sys.version}')

# ==================================
#        Plot Config
# ==================================
mpl.rcParams.update(mpl.rcParamsDefault)
mpl.rcParams['xtick.labelsize'] = 16
mpl.rcParams['ytick.labelsize'] = 16
mpl.rcParams['axes.labelsize'] = 18
mpl.rcParams['axes.titlesize'] = 24

# ==================================
#        Configuration
# ==================================
# If True, processing data from scratch
# If False, loads preprocessed data
PREPROCESS_DATA = True # <<<=== SET TO TRUE TO REPROCESS WITH YOUR AUTOENCODERS
TRAIN_MODEL = True
# True: use 10% of participants as validation set
# False: use all data for training -> gives better LB result
USE_VAL = True

# --- Data Parameters ---
# Adjust path as needed for your train.csv and landmark data directories
TRAIN_CSV_PATH = '/oldhome/asingh3064/flash/Project/train.csv' # <<<--- UPDATE
DATA_PATH_PREFIX = '/oldhome/asingh3064/flash/Project/' # <<<--- UPDATE

# --- Landmark Indices ---
N_ROWS = 543
N_DIMS = 3 # x, y, z
DIM_NAMES = ['x', 'y', 'z']
FACE_IDXS = np.arange(0, 468)
LEFT_HAND_IDXS = np.arange(468, 489)
POSE_IDXS = np.arange(489, 522) # Includes body, shoulders, elbows, wrists
RIGHT_HAND_IDXS = np.arange(522, 543)
POSE_LANDMARKS_IDXS = np.arange(489, 522) # Pose landmarks used by AE

N_FACE_LANDMARKS = len(FACE_IDXS)
N_LH_LANDMARKS = len(LEFT_HAND_IDXS)
N_POSE_LANDMARKS = len(POSE_LANDMARKS_IDXS)
N_RH_LANDMARKS = len(RIGHT_HAND_IDXS)

X_IDX, Y_IDX, Z_IDX = 0, 1, 2

# --- Preprocessing Parameters ---
INPUT_SIZE = 64 # Max number of frames after preprocessing
SEED = 42
NUM_CLASSES = 250
# Set to True if running interactively (e.g., in debug mode)
IS_INTERACTIVE = False # Usually False for script execution
VERBOSE = 1 if IS_INTERACTIVE else 2 # Keras verbosity

# --- Autoencoder Config ---
# Define the dimensions AFTER encoding by autoencoders (as specified by user)
FACE_ENCODED_DIM = 25
RH_ENCODED_DIM = 10
LH_ENCODED_DIM = 10
POSE_ENCODED_DIM = 10

# The final feature dimension per frame after encoding and concatenation
# Assuming only dominant hand is used
FEATURE_DIM = FACE_ENCODED_DIM + RH_ENCODED_DIM + POSE_ENCODED_DIM # 25 + 10 + 10 = 45

# Paths to your saved autoencoder .pth files (Update these)
FACE_AE_PATH = 'path/to/your/face_encoder_25.pth' # <<<--- UPDATE
LH_AE_PATH = 'path/to/your/left_hand_encoder_10.pth' # <<<--- UPDATE
RH_AE_PATH = 'path/to/your/right_hand_encoder_10.pth' # <<<--- UPDATE
POSE_AE_PATH = 'path/to/your/pose_encoder_10.pth' # <<<--- UPDATE

# --- Transformer Model Parameters ---
UNITS = 256 # Transformer internal dimension
NUM_BLOCKS = 2 # Number of transformer blocks
NUM_HEADS = 4 # Number of attention heads
MLP_RATIO = 2 # Ratio for MLP dimension inside transformer
DROPOUT_RATE = 0.10 # Dropout rate within transformer
LAYER_NORM_EPS = 1e-6 # Epsilon for Layer Normalization
MASK_VAL = 4237 # Placeholder for masked values if needed (used for TF masking)

# --- Training Parameters ---
BATCH_ALL_SIGNS_N = 4 # Not used in current training loop, maybe for custom generator?
BATCH_SIZE = 256
N_EPOCHS = 100
LR_MAX = 1e-3
N_WARMUP_EPOCHS = 0
WD_RATIO = 0.05

# --- PyTorch Device ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using PyTorch device: {DEVICE}")

# --- Output/Saving Config ---
# Directory to save/load preprocessed .npy files and model weights/files
SAVE_LOAD_ROOT_DIR = '.' # Save in current directory
os.makedirs(SAVE_LOAD_ROOT_DIR, exist_ok=True) # Ensure directory exists

# ==================================
#          Utils
# ==================================
# Prints Shape and Dtype For List Of Variables
def print_shape_dtype(l, names):
    for e, n in zip(l, names):
        print(f'{n} shape: {e.shape}, dtype: {e.dtype}')

# Get complete file path to file
def get_file_path(path):
    # Use os.path.join for better cross-platform compatibility
    return os.path.join(DATA_PATH_PREFIX, path)

# Function to display head/info cleanly in script context
def display_df_info(df, name="DataFrame"):
    print(f"\n--- {name} Info ---")
    df.info()
    print(f"\n--- {name} Head ---")
    print(df.head())


# ==================================
#     Load Initial Train Data
# ==================================
print("\n--- Loading Training Metadata ---")
try:
    if IS_INTERACTIVE or not PREPROCESS_DATA:
        # Sample fewer rows for faster interactive testing/when not preprocessing
        train = pd.read_csv(TRAIN_CSV_PATH).sample(int(5e3), random_state=SEED)
    else:
        train = pd.read_csv(TRAIN_CSV_PATH)
    N_SAMPLES = len(train)
    print(f"Loaded {N_SAMPLES} samples from {TRAIN_CSV_PATH}")
except FileNotFoundError:
    print(f"Error: Training CSV not found at {TRAIN_CSV_PATH}. Please update TRAIN_CSV_PATH.")
    sys.exit(1) # Exit if metadata is missing

# Add file path column
train['file_path'] = train['path'].apply(get_file_path)

# Add ordinally Encoded Sign (assign number to each sign name)
train['sign_ord'] = train['sign'].astype('category').cat.codes

# Dictionaries to translate sign <-> ordinal encoded sign
SIGN2ORD = train[['sign', 'sign_ord']].set_index('sign').squeeze().to_dict()
ORD2SIGN = train[['sign_ord', 'sign']].set_index('sign_ord').squeeze().to_dict()

display_df_info(train, "Train Metadata")


# ==================================
#   Autoencoder Definitions
# ==================================
print("\n--- Defining Autoencoder Classes ---")
# --- Define Constants based on your script indices ---
_FACE_IDX_START = 0
_FACE_IDX_END = 468
_LEFT_IDX_START = 468
_LEFT_IDX_END = 489
_POSE_IDX_START = 489
_POSE_IDX_END = 522
_RIGHT_IDX_START = 522
_RIGHT_IDX_END = 543

# --- Face Autoencoder Class (from face_encoder_final.py) ---
class Face_landmark_encoder(nn.Module):
    def __init__(self, bottleneck_size= 100): # Default from script, will be overridden
        super(Face_landmark_encoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear((_FACE_IDX_END - _FACE_IDX_START) * 2, 200),  # 468*2 = 936
            nn.ReLU(),
            nn.Linear(200, bottleneck_size),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 200),
            nn.ReLU(),
            nn.Linear(200, (_FACE_IDX_END - _FACE_IDX_START) * 2)
        )

    def _normalize(self, x_flat):
        # x_flat: (B, 936)
        B = x_flat.size(0)
        # Check for empty tensor before reshaping
        if B == 0:
            return x_flat, torch.zeros((B, 1, 2), device=x_flat.device), torch.ones((B, 1, 1), device=x_flat.device)

        pts = x_flat.view(B, -1, 2)              # (B, 468, 2)
        mean = pts.mean(dim=1, keepdim=True)     # (B, 1, 2)
        std  = pts.std(dim=[1,2], keepdim=True)  # (B, 1, 1)
        std = torch.where(std == 0, torch.ones_like(std), std) # Avoid division by zero
        pts_norm = (pts - mean) / std
        flat = pts_norm.view(B, -1)              # (B, 936)
        return flat, mean, std

    def _denormalize(self, flat_dec, mean, std):
        B = flat_dec.size(0)
        if B == 0:
            return flat_dec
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

# --- Left Hand Autoencoder Class (from left_encoder_final.py) ---
class Left_Hand_landmark_encoder(nn.Module):
    def __init__(self, bottleneck_size= 10): # Default from script
        super(Left_Hand_landmark_encoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear((_LEFT_IDX_END - _LEFT_IDX_START) * 2, 50),  # 21*2 = 42
            nn.ReLU(),
            nn.Linear(50, bottleneck_size),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 50),
            nn.ReLU(),
            nn.Linear(50, (_LEFT_IDX_END - _LEFT_IDX_START) * 2)
        )

    def _normalize(self, x_flat):
        # x_flat: (B, 42)
        B = x_flat.size(0)
        if B == 0:
            return x_flat, torch.zeros((B, 1, 2), device=x_flat.device), torch.ones((B, 1, 1), device=x_flat.device)

        pts = x_flat.view(B, -1, 2)                   # (B, 21, 2)
        mean = pts.mean(dim=1, keepdim=True)          # (B, 1, 2)
        std = pts.std(dim=[1,2], keepdim=True)        # (B, 1, 1)
        std = torch.where(std == 0, torch.ones_like(std), std) # Avoid division by zero
        pts_norm = (pts - mean) / std
        flat = pts_norm.view(B, -1)                   # (B, 42)
        return flat, mean, std

    def _denormalize(self, flat_dec, mean, std):
        B = flat_dec.size(0)
        if B == 0:
            return flat_dec
        pts = flat_dec.view(B, -1, 2)                 # (B, 21, 2)
        pts_denorm = pts * std + mean
        return pts_denorm.view(B, -1)                 # (B, 42)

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

# --- Right Hand Autoencoder Class (from right_encoder_final.py) ---
class Right_Hand_landmark_encoder(nn.Module):
    def __init__(self, bottleneck_size= 10): # Default from script
        super(Right_Hand_landmark_encoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear((_RIGHT_IDX_END - _RIGHT_IDX_START) * 2, 50),  # 21*2 = 42
            nn.ReLU(),
            nn.Linear(50, bottleneck_size),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 50),
            nn.ReLU(),
            nn.Linear(50, (_RIGHT_IDX_END - _RIGHT_IDX_START) * 2)
        )

    def _normalize(self, x_flat):
        # x_flat: (B, 42)
        B = x_flat.size(0)
        if B == 0:
            return x_flat, torch.zeros((B, 1, 2), device=x_flat.device), torch.ones((B, 1, 1), device=x_flat.device)

        pts = x_flat.view(B, -1, 2)                   # (B, 21, 2)
        mean = pts.mean(dim=1, keepdim=True)          # (B, 1, 2)
        std = pts.std(dim=[1,2], keepdim=True)        # (B, 1, 1)
        std = torch.where(std == 0, torch.ones_like(std), std) # Avoid division by zero
        pts_norm = (pts - mean) / std
        flat = pts_norm.view(B, -1)                   # (B, 42)
        return flat, mean, std

    def _denormalize(self, flat_dec, mean, std):
        B = flat_dec.size(0)
        if B == 0:
            return flat_dec
        pts = flat_dec.view(B, -1, 2)                 # (B, 21, 2)
        pts_denorm = pts * std + mean
        return pts_denorm.view(B, -1)                 # (B, 42)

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

# --- Pose Autoencoder Class (from pose_encoder_final.py) ---
class Pose_landmark_encoder(nn.Module):
    def __init__(self, bottleneck_size=20): # Default from script
        super(Pose_landmark_encoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear((_POSE_IDX_END - _POSE_IDX_START) * 2, 40),  # 33*2 = 66
            nn.ReLU(),
            nn.Linear(40, bottleneck_size),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_size, 40),
            nn.ReLU(),
            nn.Linear(40, (_POSE_IDX_END - _POSE_IDX_START) * 2)
        )

    def _normalize(self, x_flat):
        # x_flat: (B, 66)
        B = x_flat.size(0)
        if B == 0:
            return x_flat, torch.zeros((B, 1, 2), device=x_flat.device), torch.ones((B, 1, 1), device=x_flat.device)

        pts = x_flat.view(B, -1, 2)              # (B, 33, 2)
        mean = pts.mean(dim=1, keepdim=True)     # (B, 1, 2)
        std  = pts.std(dim=[1,2], keepdim=True)  # (B, 1, 1)
        std = torch.where(std == 0, torch.ones_like(std), std) # Avoid division by zero
        pts_norm = (pts - mean) / std
        flat = pts_norm.view(B, -1)              # (B, 66)
        return flat, mean, std

    def _denormalize(self, flat_dec, mean, std):
        B = flat_dec.size(0)
        if B == 0:
            return flat_dec
        pts = flat_dec.view(B, -1, 2)            # (B, 33, 2)
        pts_denorm = pts * std + mean
        return pts_denorm.view(B, -1)            # (B, 66)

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


# ==================================
#      Load Autoencoders
# ==================================
print("\n--- Loading Pre-trained Autoencoders ---")
try:
    # Instantiate with user-specified bottleneck dimensions
    face_ae = Face_landmark_encoder(bottleneck_size=FACE_ENCODED_DIM).to(DEVICE) # FACE_ENCODED_DIM = 25
    face_ae.load_state_dict(torch.load(FACE_AE_PATH, map_location=DEVICE))
    face_ae.eval() # Set to evaluation mode

    lh_ae = Left_Hand_landmark_encoder(bottleneck_size=LH_ENCODED_DIM).to(DEVICE) # LH_ENCODED_DIM = 10
    lh_ae.load_state_dict(torch.load(LH_AE_PATH, map_location=DEVICE))
    lh_ae.eval()

    rh_ae = Right_Hand_landmark_encoder(bottleneck_size=RH_ENCODED_DIM).to(DEVICE) # RH_ENCODED_DIM = 10
    rh_ae.load_state_dict(torch.load(RH_AE_PATH, map_location=DEVICE))
    rh_ae.eval()

    pose_ae = Pose_landmark_encoder(bottleneck_size=POSE_ENCODED_DIM).to(DEVICE) # POSE_ENCODED_DIM = 10
    pose_ae.load_state_dict(torch.load(POSE_AE_PATH, map_location=DEVICE))
    pose_ae.eval()

    print("Autoencoders loaded successfully using provided classes and specified dimensions.")
    AUTOENCODERS_LOADED = True

except FileNotFoundError:
    print(f"!!! Error: Autoencoder .pth file(s) not found. Please update paths in the Config section. !!!")
    print(f"Checked paths:\n- Face: {FACE_AE_PATH}\n- LH: {LH_AE_PATH}\n- RH: {RH_AE_PATH}\n- Pose: {POSE_AE_PATH}")
    face_ae, lh_ae, rh_ae, pose_ae = None, None, None, None
    AUTOENCODERS_LOADED = False
except Exception as e:
     print(f"Error loading autoencoders: {e}")
     face_ae, lh_ae, rh_ae, pose_ae = None, None, None, None
     AUTOENCODERS_LOADED = False


# ==================================
#     Data Preprocessing
# ==================================
print("\n--- Defining Data Processing Functions ---")

# Load data from parquet file
def load_relevant_data_subset_pd(pq_path):
    data_columns = ['x', 'y', 'z']
    try:
        data = pd.read_parquet(pq_path, columns=data_columns)
    except Exception as e:
        print(f"Error reading parquet file {pq_path}: {e}")
        return None
    if data.empty:
        print(f"Warning: Parquet file {pq_path} is empty.")
        return np.array([], dtype=np.float32)

    n_frames = int(len(data) / N_ROWS)
    if len(data) % N_ROWS != 0:
        print(f"Warning: Data length in {pq_path} ({len(data)}) is not a multiple of {N_ROWS}. Truncating.")
        valid_length = n_frames * N_ROWS
        data = data.iloc[:valid_length]
        if n_frames == 0:
            return np.array([], dtype=np.float32)

    data = data.values.reshape(n_frames, N_ROWS, len(data_columns))
    return data.astype(np.float32)


# TensorFlow preprocessing function
@tf.function(
    input_signature=(tf.TensorSpec(shape=[None, N_ROWS, N_DIMS], dtype=tf.float32),),
    jit_compile=False) # Consider jit_compile=True for potential speedup
def tf_preprocess_for_ae(data0):
    N_FRAMES0 = tf.shape(data0)[0]

    if N_FRAMES0 == 0:
         empty_face = tf.zeros((0, N_FACE_LANDMARKS, 2), dtype=tf.float32)
         empty_hand = tf.zeros((0, N_LH_LANDMARKS, 2), dtype=tf.float32)
         empty_pose = tf.zeros((0, N_POSE_LANDMARKS, 2), dtype=tf.float32)
         empty_idxs = tf.zeros((0,), dtype=tf.float32)
         left_dominant_flag = tf.constant(False, dtype=tf.bool)
         return empty_face, empty_hand, empty_pose, empty_idxs, left_dominant_flag

    left_hand_data = tf.gather(data0, LEFT_HAND_IDXS, axis=1)
    right_hand_data = tf.gather(data0, RIGHT_HAND_IDXS, axis=1)
    left_hand_sum = tf.reduce_sum(tf.abs(tf.where(tf.math.is_nan(left_hand_data[:,:,:2]), 0.0, left_hand_data[:,:,:2])))
    right_hand_sum = tf.reduce_sum(tf.abs(tf.where(tf.math.is_nan(right_hand_data[:,:,:2]), 0.0, right_hand_data[:,:,:2])))
    left_dominant = left_hand_sum >= right_hand_sum
    left_dominant_flag = tf.cast(left_dominant, tf.bool)

    if left_dominant:
        frames_hands_non_nan = tf.logical_not(tf.math.is_nan(left_hand_data[..., X_IDX]))
    else:
        frames_hands_non_nan = tf.logical_not(tf.math.is_nan(right_hand_data[..., X_IDX]))
    frames_hands_non_nan_sum = tf.reduce_sum(tf.cast(frames_hands_non_nan, tf.int32), axis=1)
    non_empty_frames_idxs = tf.where(frames_hands_non_nan_sum > 0)
    non_empty_frames_idxs = tf.squeeze(non_empty_frames_idxs, axis=1)

    if tf.size(non_empty_frames_idxs) == 0:
         empty_face = tf.zeros((0, N_FACE_LANDMARKS, 2), dtype=tf.float32)
         empty_hand = tf.zeros((0, N_LH_LANDMARKS, 2), dtype=tf.float32)
         empty_pose = tf.zeros((0, N_POSE_LANDMARKS, 2), dtype=tf.float32)
         empty_idxs = tf.zeros((0,), dtype=tf.float32)
         return empty_face, empty_hand, empty_pose, empty_idxs, left_dominant_flag

    data = tf.gather(data0, non_empty_frames_idxs, axis=0)
    data = tf.where(tf.math.is_nan(data), 0.0, data)

    face_data_xy = data[:, FACE_IDXS, :2]
    pose_data_xy = data[:, POSE_LANDMARKS_IDXS, :2]

    if left_dominant:
        hand_data_xy = data[:, LEFT_HAND_IDXS, :2]
    else:
        rh_data_orig = data[:, RIGHT_HAND_IDXS, :]
        x_flipped = 1.0 - rh_data_orig[..., X_IDX]
        hand_data_xy = tf.stack([x_flipped, rh_data_orig[..., Y_IDX]], axis=-1)

    N_FRAMES = tf.shape(data)[0]
    non_empty_frames_idxs_tf = tf.cast(non_empty_frames_idxs, tf.float32)
    non_empty_frames_idxs_tf -= tf.reduce_min(non_empty_frames_idxs_tf)

    if N_FRAMES < INPUT_SIZE:
        idx_padding = INPUT_SIZE - N_FRAMES
        data_padding = [[0, idx_padding], [0, 0], [0, 0]]
        non_empty_frames_idxs_final = tf.pad(non_empty_frames_idxs_tf, [[0, idx_padding]], constant_values=-1.0)
        face_data_xy_padded = tf.pad(face_data_xy, data_padding, constant_values=0.0)
        hand_data_xy_padded = tf.pad(hand_data_xy, data_padding, constant_values=0.0)
        pose_data_xy_padded = tf.pad(pose_data_xy, data_padding, constant_values=0.0)
    else:
        indices_to_keep = tf.cast(tf.linspace(0., tf.cast(N_FRAMES - 1, tf.float32), INPUT_SIZE), tf.int32)
        face_data_xy_padded = tf.gather(face_data_xy, indices_to_keep, axis=0)
        hand_data_xy_padded = tf.gather(hand_data_xy, indices_to_keep, axis=0)
        pose_data_xy_padded = tf.gather(pose_data_xy, indices_to_keep, axis=0)
        non_empty_frames_idxs_final = tf.gather(non_empty_frames_idxs_tf, indices_to_keep, axis=0)

    face_data_xy_padded = tf.reshape(face_data_xy_padded, [INPUT_SIZE, N_FACE_LANDMARKS, 2])
    hand_data_xy_padded = tf.reshape(hand_data_xy_padded, [INPUT_SIZE, N_LH_LANDMARKS, 2])
    pose_data_xy_padded = tf.reshape(pose_data_xy_padded, [INPUT_SIZE, N_POSE_LANDMARKS, 2])
    non_empty_frames_idxs_final = tf.reshape(non_empty_frames_idxs_final, [INPUT_SIZE])

    return face_data_xy_padded, hand_data_xy_padded, pose_data_xy_padded, non_empty_frames_idxs_final, left_dominant_flag


# PyTorch encoding function
def encode_features(face_xy, hand_xy, pose_xy, is_left_dominant):
    if not AUTOENCODERS_LOADED: # Check if models were loaded correctly
        print("Error during encode: Autoencoder models not loaded.")
        return np.zeros((INPUT_SIZE, FEATURE_DIM), dtype=np.float32)

    hand_ae_model = lh_ae if is_left_dominant else rh_ae

    with torch.no_grad():
        face_tensor = torch.tensor(face_xy, dtype=torch.float32).to(DEVICE).view(INPUT_SIZE, -1)
        hand_tensor = torch.tensor(hand_xy, dtype=torch.float32).to(DEVICE).view(INPUT_SIZE, -1)
        pose_tensor = torch.tensor(pose_xy, dtype=torch.float32).to(DEVICE).view(INPUT_SIZE, -1)

        face_encoded = face_ae.encode(face_tensor)
        hand_encoded = hand_ae_model.encode(hand_tensor)
        pose_encoded = pose_ae.encode(pose_tensor)

        encoded_features = torch.cat([face_encoded, hand_encoded, pose_encoded], dim=1)
        return encoded_features.cpu().numpy()


# Main data processing function per sample
def get_encoded_data(file_path):
    data_raw = load_relevant_data_subset_pd(file_path)
    if data_raw is None or data_raw.size == 0:
         print(f"Warning: No data loaded for {file_path}. Returning zeros.")
         return np.zeros((INPUT_SIZE, FEATURE_DIM), dtype=np.float32), np.full(INPUT_SIZE, -1.0, dtype=np.float32)

    face_xy_tf, hand_xy_tf, pose_xy_tf, frame_idxs_tf, is_left_dominant_tf = tf_preprocess_for_ae(tf.constant(data_raw, dtype=tf.float32))

    face_xy_np = face_xy_tf.numpy()
    hand_xy_np = hand_xy_tf.numpy()
    pose_xy_np = pose_xy_tf.numpy()
    frame_idxs_np = frame_idxs_tf.numpy()
    is_left_dominant_np = is_left_dominant_tf.numpy()

    if face_xy_np.shape[0] != INPUT_SIZE:
         print(f"Warning: Preprocessing shape mismatch ({face_xy_np.shape[0]}) for {file_path}. Expected {INPUT_SIZE}. Returning zeros.")
         return np.zeros((INPUT_SIZE, FEATURE_DIM), dtype=np.float32), np.full(INPUT_SIZE, -1.0, dtype=np.float32)

    encoded_data = encode_features(face_xy_np, hand_xy_np, pose_xy_np, is_left_dominant_np)
    return encoded_data, frame_idxs_np


# Function to create the full encoded dataset
def create_encoded_dataset():
    X_encoded = np.zeros([N_SAMPLES, INPUT_SIZE, FEATURE_DIM], dtype=np.float32)
    y = np.zeros([N_SAMPLES], dtype=np.int32)
    NON_EMPTY_FRAME_IDXS = np.full([N_SAMPLES, INPUT_SIZE], -1.0, dtype=np.float32)

    if not AUTOENCODERS_LOADED:
        print("Error: Autoencoders are not loaded. Cannot create encoded dataset.")
        return False

    print("Generating encoded dataset...")
    successful_samples = 0
    skipped_indices = []
    for row_idx, (file_path, sign_ord) in enumerate(tqdm(train[['file_path', 'sign_ord']].values, desc="Encoding Samples")):
        encoded_data, non_empty_frame_idxs = get_encoded_data(file_path)

        if encoded_data.shape == (INPUT_SIZE, FEATURE_DIM) and non_empty_frame_idxs.shape == (INPUT_SIZE,):
            X_encoded[row_idx] = encoded_data
            y[row_idx] = sign_ord
            NON_EMPTY_FRAME_IDXS[row_idx] = non_empty_frame_idxs
            successful_samples += 1

            if np.isnan(encoded_data).sum() > 0:
                print(f"Warning: NaN value encountered in encoded data for row {row_idx}, file: {file_path}. Filling with 0.")
                X_encoded[row_idx] = np.nan_to_num(encoded_data, nan=0.0)
        else:
             print(f"Skipping row {row_idx} ({file_path}) due to shape mismatch. Encoded: {encoded_data.shape}, Idx: {non_empty_frame_idxs.shape}")
             skipped_indices.append(row_idx)

    print(f"Successfully processed {successful_samples}/{N_SAMPLES} samples.")

    # Filter out skipped samples before saving and splitting
    if successful_samples < N_SAMPLES:
         print(f"Warning: {len(skipped_indices)} samples were skipped. Removing them before saving/splitting.")
         valid_indices = np.delete(np.arange(N_SAMPLES), skipped_indices)
         X_encoded = X_encoded[valid_indices]
         y = y[valid_indices]
         NON_EMPTY_FRAME_IDXS = NON_EMPTY_FRAME_IDXS[valid_indices]
         # Also filter participant IDs for splitting
         PARTICIPANT_IDS_filtered = train['participant_id'].iloc[valid_indices].values
         print(f"Dataset size after filtering: {len(X_encoded)}")
    else:
         PARTICIPANT_IDS_filtered = train['participant_id'].values # Use all participant IDs

    print("Saving encoded data...")
    np.save(os.path.join(SAVE_LOAD_ROOT_DIR, 'X_encoded.npy'), X_encoded)
    np.save(os.path.join(SAVE_LOAD_ROOT_DIR, 'y_encoded.npy'), y)
    np.save(os.path.join(SAVE_LOAD_ROOT_DIR, 'NON_EMPTY_FRAME_IDXS_encoded.npy'), NON_EMPTY_FRAME_IDXS)

    if USE_VAL:
        print("Splitting data into train/validation sets...")
        current_n_samples = len(X_encoded) # Use count after filtering
        unique_participants = np.unique(PARTICIPANT_IDS_filtered)
        min_samples_for_split = 2
        min_groups_for_split = 2

        if current_n_samples < min_samples_for_split or len(unique_participants) < min_groups_for_split:
            print(f"Warning: Not enough samples ({current_n_samples}) or unique groups ({len(unique_participants)}) for train/validation split. Saving full dataset as training data.")
            np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'X_train_encoded.npy'), X_encoded)
            np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'y_train_encoded.npy'), y)
            np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'NON_EMPTY_FRAME_IDXS_TRAIN_encoded.npy'), NON_EMPTY_FRAME_IDXS)
        else:
             splitter = GroupShuffleSplit(test_size=0.10, n_splits=1, random_state=SEED)
             train_idxs, val_idxs = next(splitter.split(X_encoded, y, groups=PARTICIPANT_IDS_filtered))

             X_train_encoded = X_encoded[train_idxs]
             NON_EMPTY_FRAME_IDXS_TRAIN_encoded = NON_EMPTY_FRAME_IDXS[train_idxs]
             y_train_encoded = y[train_idxs]
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'X_train_encoded.npy'), X_train_encoded)
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'y_train_encoded.npy'), y_train_encoded)
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'NON_EMPTY_FRAME_IDXS_TRAIN_encoded.npy'), NON_EMPTY_FRAME_IDXS_TRAIN_encoded)

             X_val_encoded = X_encoded[val_idxs]
             NON_EMPTY_FRAME_IDXS_VAL_encoded = NON_EMPTY_FRAME_IDXS[val_idxs]
             y_val_encoded = y[val_idxs]
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'X_val_encoded.npy'), X_val_encoded)
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'y_val_encoded.npy'), y_val_encoded)
             np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'NON_EMPTY_FRAME_IDXS_VAL_encoded.npy'), NON_EMPTY_FRAME_IDXS_VAL_encoded)

             train_participants = PARTICIPANT_IDS_filtered[train_idxs]
             val_participants = PARTICIPANT_IDS_filtered[val_idxs]
             print(f'Patient ID Intersection Train/Val: {set(train_participants).intersection(set(val_participants))}')
             print(f'X_train_encoded shape: {X_train_encoded.shape}, X_val_encoded shape: {X_val_encoded.shape}')
             print(f'y_train_encoded shape: {y_train_encoded.shape}, y_val_encoded shape: {y_val_encoded.shape}')
    else:
         np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'X_train_encoded.npy'), X_encoded)
         np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'y_train_encoded.npy'), y)
         np.save(os.path.join(SAVE_LOAD_ROOT_DIR,'NON_EMPTY_FRAME_IDXS_TRAIN_encoded.npy'), NON_EMPTY_FRAME_IDXS)
         print("USE_VAL is False. Saving full dataset as training data.")

    print("Encoded dataset creation/saving complete.")
    return True


# ==================================
#     Run Preprocessing if Needed
# ==================================
preprocessing_successful = True # Assume success if not preprocessing
if PREPROCESS_DATA:
    preprocessing_successful = create_encoded_dataset()
    if not preprocessing_successful:
         print("Halting execution due to failure in dataset creation (check AE loading/paths).")
         sys.exit(1) # Exit if preprocessing failed
else:
    print(f"PREPROCESS_DATA is False. Attempting to load pre-saved ENCODED data from: {SAVE_LOAD_ROOT_DIR}")


# ==================================
#      Load Data for Training
# ==================================
print("\n--- Loading Data for Training ---")
X_train, y_train, NON_EMPTY_FRAME_IDXS_TRAIN = None, None, None
X_val, y_val, NON_EMPTY_FRAME_IDXS_VAL = None, None, None
validation_data = None
DATA_LOADED = False

try:
    if USE_VAL:
        X_train = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'X_train_encoded.npy'))
        y_train = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'y_train_encoded.npy'))
        NON_EMPTY_FRAME_IDXS_TRAIN = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'NON_EMPTY_FRAME_IDXS_TRAIN_encoded.npy'))
        X_val = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'X_val_encoded.npy'))
        y_val = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'y_val_encoded.npy'))
        NON_EMPTY_FRAME_IDXS_VAL = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'NON_EMPTY_FRAME_IDXS_VAL_encoded.npy'))
        validation_data = ({ 'frames': X_val, 'non_empty_frame_idxs': NON_EMPTY_FRAME_IDXS_VAL }, y_val)
        DATA_LOADED = True
    else:
        X_train = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'X_train_encoded.npy'))
        y_train = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'y_train_encoded.npy'))
        NON_EMPTY_FRAME_IDXS_TRAIN = np.load(os.path.join(SAVE_LOAD_ROOT_DIR, 'NON_EMPTY_FRAME_IDXS_TRAIN_encoded.npy'))
        DATA_LOADED = True

    print("\n--- Loaded Data Shapes ---")
    if X_train is not None:
        print_shape_dtype([X_train, y_train, NON_EMPTY_FRAME_IDXS_TRAIN], ['X_train', 'y_train', 'NON_EMPTY_FRAME_IDXS_TRAIN'])
        print(f'# NaN Values X_train: {np.isnan(X_train).sum()}')
    if USE_VAL and X_val is not None:
        print_shape_dtype([X_val, y_val, NON_EMPTY_FRAME_IDXS_VAL], ['X_val', 'y_val', 'NON_EMPTY_FRAME_IDXS_VAL'])
        print(f'# NaN Values X_val: {np.isnan(X_val).sum()}')

except FileNotFoundError:
     print("\n!!! Error: Encoded data files (.npy) not found.")
     print(f"!!! Looked in: {SAVE_LOAD_ROOT_DIR}")
     print("!!! Please ensure PREPROCESS_DATA=True was run successfully or check SAVE_LOAD_ROOT_DIR.")
     DATA_LOADED = False


# ==================================
#     Transformer Model Definition
# ==================================
print("\n--- Defining Transformer Model Components ---")

class PositionEmbedding(tf.keras.layers.Layer):
    def __init__(self, units=UNITS, **kwargs):
        super().__init__(**kwargs)
        self.units=units
        self.position_embedding = tf.keras.layers.Embedding(INPUT_SIZE, self.units)

    def call(self, inputs): # Input not used, relies on fixed INPUT_SIZE
        positions = tf.range(start=0, limit=INPUT_SIZE, delta=1)
        embedded_positions = self.position_embedding(positions)
        return tf.expand_dims(embedded_positions, axis=0) # Add batch dim for broadcasting

class FramePositionEmbedding(tf.keras.layers.Layer):
    def __init__(self, units=UNITS, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.frame_position_embedding = tf.keras.layers.Dense(self.units)
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=LAYER_NORM_EPS)
        self.dropout = tf.keras.layers.Dropout(DROPOUT_RATE)

    def call(self, non_empty_frame_idxs):
        mask = tf.not_equal(non_empty_frame_idxs, -1.0)
        masked_idxs = tf.where(mask, non_empty_frame_idxs, tf.zeros_like(non_empty_frame_idxs))
        denominator = tf.maximum(tf.cast(INPUT_SIZE - 1, tf.float32), 1.0)
        normalized_idxs = masked_idxs / denominator
        normalized_idxs = tf.expand_dims(normalized_idxs, axis=-1)
        frame_embeddings = self.frame_position_embedding(normalized_idxs)
        frame_embeddings = self.layer_norm(frame_embeddings)
        frame_embeddings = self.dropout(frame_embeddings)
        mask_expanded = tf.expand_dims(tf.cast(mask, tf.float32), axis=-1)
        frame_embeddings = frame_embeddings * mask_expanded
        return frame_embeddings


class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(self, units=UNITS, num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO, dropout_rate=DROPOUT_RATE, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.num_heads = num_heads
        self.mlp_dim = int(units * mlp_ratio)
        self.dropout_rate = dropout_rate

        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=LAYER_NORM_EPS)
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.units // self.num_heads, dropout=self.dropout_rate
        )
        self.dropout1 = tf.keras.layers.Dropout(self.dropout_rate)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=LAYER_NORM_EPS)
        self.dense1 = tf.keras.layers.Dense(self.mlp_dim, activation=tf.nn.gelu)
        self.dropout2 = tf.keras.layers.Dropout(self.dropout_rate)
        self.dense2 = tf.keras.layers.Dense(self.units)
        self.dropout3 = tf.keras.layers.Dropout(self.dropout_rate)
        self.add1 = tf.keras.layers.Add()
        self.add2 = tf.keras.layers.Add()

    def call(self, inputs, attention_mask=None, training=None):
        x1 = self.norm1(inputs)
        if attention_mask is not None:
             # Create the boolean mask MHA expects: (BATCH, Tq, Tv) -> (BATCH, INPUT_SIZE, INPUT_SIZE)
             mha_mask_final = tf.expand_dims(tf.cast(attention_mask, dtype=tf.bool), axis=1) # (B, 1, T)
             mha_mask_final = mha_mask_final & tf.expand_dims(tf.cast(attention_mask, dtype=tf.bool), axis=2) # (B, T, T)
        else:
             mha_mask_final = None

        attention_output = self.mha(
            query=x1, value=x1, key=x1,
            attention_mask=mha_mask_final,
            training=training
        )
        attention_output = self.dropout1(attention_output, training=training)
        x2 = self.add1([inputs, attention_output])
        x3 = self.norm2(x2)
        x3 = self.dense1(x3)
        x3 = self.dropout2(x3, training=training)
        x3 = self.dense2(x3)
        x3 = self.dropout3(x3, training=training)
        outputs = self.add2([x2, x3])
        return outputs


def get_transformer_model(num_classes=NUM_CLASSES, input_shape=(INPUT_SIZE, FEATURE_DIM),
                          units=UNITS, num_blocks=NUM_BLOCKS, num_heads=NUM_HEADS,
                          mlp_ratio=MLP_RATIO, dropout_rate=DROPOUT_RATE):
    frames_input = tf.keras.Input(shape=input_shape, dtype=tf.float32, name='frames')
    indices_input = tf.keras.Input(shape=(INPUT_SIZE,), dtype=tf.float32, name='non_empty_frame_idxs')

    # Initial Projection
    x = tf.keras.layers.Dense(units, name='feature_projection')(frames_input)
    x = tf.keras.layers.LayerNormalization(epsilon=LAYER_NORM_EPS)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)

    # Positional Encoding
    position_embedding = PositionEmbedding(units=units)(None)
    frame_pos_embedding = FramePositionEmbedding(units=units)(indices_input)
    x = x + position_embedding + frame_pos_embedding

    # Transformer Blocks
    attention_mask = tf.not_equal(indices_input, -1.0)
    for _ in range(num_blocks):
        x = TransformerEncoder(
            units=units, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout_rate=dropout_rate
        )(x, attention_mask=attention_mask)

    # Final Representation (Mean Pooling over non-masked outputs)
    mask_expanded = tf.expand_dims(tf.cast(attention_mask, tf.float32), axis=-1)
    x_masked = x * mask_expanded
    summed_features = tf.reduce_sum(x_masked, axis=1)
    count_non_masked = tf.reduce_sum(tf.cast(attention_mask, tf.float32), axis=1, keepdims=True)
    count_non_masked = tf.maximum(count_non_masked, 1.0)
    representation = summed_features / count_non_masked

    # Classification Head
    representation = tf.keras.layers.Dropout(0.3)(representation)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name='classifier')(representation)

    model = tf.keras.Model(inputs=[frames_input, indices_input], outputs=outputs)
    return model


# ==================================
#    Instantiate & Compile Model
# ==================================
print("\n--- Building and Compiling Transformer Model ---")
tf.keras.backend.clear_session()
model = None

if DATA_LOADED:
    model = get_transformer_model()
    model.summary(expand_nested=True)

    if USING_ADAMW:
        optimizer = tfa.optimizers.AdamW(
            learning_rate=LR_MAX, weight_decay=WD_RATIO * LR_MAX
        )
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=LR_MAX)

    loss = tf.keras.losses.SparseCategoricalCrossentropy()
    metrics = [
        tf.keras.metrics.SparseCategoricalAccuracy(name='acc'),
        tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name='top_5_acc')
    ]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    print("Model compiled successfully.")
else:
    print("Data not loaded. Skipping model instantiation and compilation.")


# ==================================
#           Callbacks
# ==================================
callbacks_list = []
if model is not None and DATA_LOADED:
    print("\n--- Defining Callbacks ---")
    model_checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(SAVE_LOAD_ROOT_DIR, 'best_model_encoded.weights.h5'),
        monitor='val_loss' if USE_VAL else 'loss',
        mode='min',
        save_best_only=True,
        save_weights_only=True,
        verbose=VERBOSE
    )

    def lr_schedule(epoch, lr):
        if epoch < N_WARMUP_EPOCHS:
            return (LR_MAX / N_WARMUP_EPOCHS) * (epoch + 1) if N_WARMUP_EPOCHS > 0 else LR_MAX
        # Example Step Decay:
        if epoch > N_WARMUP_EPOCHS and (epoch - N_WARMUP_EPOCHS) % 20 == 0:
             new_lr = lr * 0.5
             print(f"\nEpoch {epoch+1}: Reducing learning rate to {new_lr:.6f}")
             return new_lr
        return lr

    lr_scheduler_cb = tf.keras.callbacks.LearningRateScheduler(lr_schedule, verbose=0) # verbose=0 to avoid duplicate LR print

    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss' if USE_VAL else 'loss',
        patience=15,
        mode='min',
        verbose=VERBOSE,
        restore_best_weights=True
    )

    callbacks_list = [model_checkpoint_cb, lr_scheduler_cb]
    if USE_VAL:
        callbacks_list.append(early_stopping_cb)
    else:
        print("Note: Early stopping based on validation loss is disabled when USE_VAL=False.")

else:
    print("Skipping callback definition as model/data is not ready.")


# ==================================
#           Train Model
# ==================================
history = None
if TRAIN_MODEL and model is not None and DATA_LOADED:
    print("\n--- Starting Model Training ---")
    print(f"Training with encoded features (Feature Dim: {FEATURE_DIM})")
    print(f"Using {'Validation Set' if USE_VAL else 'Full Training Data'}")

    history = model.fit(
        x={'frames': X_train, 'non_empty_frame_idxs': NON_EMPTY_FRAME_IDXS_TRAIN},
        y=y_train,
        epochs=N_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=validation_data,
        callbacks=callbacks_list,
        verbose=VERBOSE
    )
    print("\n--- Training Finished ---")

    # Plotting function
    def plot_history(history, save_path='training_history_encoded.png'):
        if not history: return
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        epochs_range = range(len(history.history['loss']))

        # Loss
        axes[0].plot(epochs_range, history.history['loss'], label='Train Loss')
        if 'val_loss' in history.history:
            axes[0].plot(epochs_range, history.history['val_loss'], label='Val Loss')
        axes[0].set_title('Loss Over Epochs')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Accuracy
        axes[1].plot(epochs_range, history.history['acc'], label='Train Accuracy')
        if 'val_acc' in history.history:
            axes[1].plot(epochs_range, history.history['val_acc'], label='Val Accuracy')
        if 'top_5_acc' in history.history:
             axes[1].plot(epochs_range, history.history['top_5_acc'], label='Train Top 5 Acc', linestyle='--')
        if 'val_top_5_acc' in history.history:
             axes[1].plot(epochs_range, history.history['val_top_5_acc'], label='Val Top 5 Acc', linestyle='--')
        axes[1].set_title('Accuracy Over Epochs')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(SAVE_LOAD_ROOT_DIR, save_path))
        print(f"Training history plot saved to {os.path.join(SAVE_LOAD_ROOT_DIR, save_path)}")
        # plt.show() # Avoid showing plot in script execution

    plot_history(history)

    # Load best weights (might be redundant if restore_best_weights=True in EarlyStopping)
    best_weights_path = os.path.join(SAVE_LOAD_ROOT_DIR, 'best_model_encoded.weights.h5')
    if os.path.exists(best_weights_path):
        print(f"\nLoading best weights from: {best_weights_path}")
        try:
            model.load_weights(best_weights_path)
        except Exception as e:
            print(f"Warning: Could not load best weights. Error: {e}")
    else:
        print("\nWarning: Best weights file not found. Model retains weights from end of training.")

elif not TRAIN_MODEL:
    print("\nSkipping model training as TRAIN_MODEL is False.")
else:
    print("\nSkipping model training as model or data was not loaded/prepared correctly.")


# ==================================
#         Evaluation
# ==================================
if model is not None and USE_VAL and validation_data is not None:
    print("\n--- Evaluating Model on Validation Set (with best weights) ---")
    # Ensure weights are loaded if they exist
    best_weights_path = os.path.join(SAVE_LOAD_ROOT_DIR, 'best_model_encoded.weights.h5')
    if os.path.exists(best_weights_path):
         try:
            model.load_weights(best_weights_path)
            print("Loaded best weights for evaluation.")
         except Exception as e:
            print(f"Warning: Could not load best weights for evaluation. Using current weights. Error: {e}")

    val_loss, val_acc, val_top5_acc = model.evaluate(
        x={'frames': X_val, 'non_empty_frame_idxs': NON_EMPTY_FRAME_IDXS_VAL},
        y=y_val,
        batch_size=BATCH_SIZE,
        verbose=VERBOSE
    )
    print(f"\nValidation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Validation Top 5 Accuracy: {val_top5_acc:.4f}")
elif not USE_VAL:
     print("\nSkipping evaluation as no validation set was used (USE_VAL=False).")
else:
     print("\nSkipping evaluation as model/data/weights are not available.")


# ==================================
#       Save Final Model
# ==================================
if model is not None and TRAIN_MODEL: # Only save if training was attempted
    best_weights_path = os.path.join(SAVE_LOAD_ROOT_DIR, 'best_model_encoded.weights.h5')
    save_path = os.path.join(SAVE_LOAD_ROOT_DIR, 'final_model_encoded')

    # Ensure best weights are loaded before saving the full model if possible
    if os.path.exists(best_weights_path):
        try:
            print(f"Loading best weights from {best_weights_path} before saving full model.")
            model.load_weights(best_weights_path)
        except Exception as e:
            print(f"Warning: Could not load best weights before saving. Saving model with current weights. Error: {e}")
    else:
        print("Warning: Best weights file not found. Saving model with weights from end of training (or initial if training failed).")

    print(f"\nSaving final model (architecture + weights) to: {save_path}")
    try:
        model.save(save_path)
        print("Model saved successfully.")
    except Exception as e:
        print(f"Error saving final model: {e}")
else:
    print("\nSkipping saving final model.")


# ==================================
#     Inference Placeholder
# ==================================
print("\n--- Inference Placeholder ---")
# Inference requires loading the saved model and autoencoders,
# then looping through test data, applying preprocessing/encoding,
# and predicting with the transformer model.
# The structure would be similar to the commented-out section in the notebook version.


print("\nScript execution finished.")