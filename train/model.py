import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import *

# GELU activation
def GELU(x):
    return F.gelu(x)

class LandmarkEmbedding(nn.Module):
    def __init__(self, input_dim, name):
        super().__init__()
        self.name = name
        
        # Learnable empty embedding initialized with zeros
        self.empty_embedding = nn.Parameter(torch.zeros(DENSE_UNITS))
        
        # Dense layers
        self.dense = nn.Sequential(
            nn.Linear(input_dim, DENSE_UNITS, bias=False),
            nn.GELU(),
            nn.Linear(DENSE_UNITS, DENSE_UNITS, bias=False),
        )
        
        # Initialize weights
        nn.init.xavier_uniform_(self.dense[0].weight)
        nn.init.kaiming_uniform_(self.dense[2].weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        # Check for missing landmarks
        mask = x.sum(dim=2, keepdim=True) == 0
        # Get embeddings
        embeddings = self.dense(x)
        # Replace masked positions with empty embedding
        return torch.where(mask, self.empty_embedding, embeddings)

class Embedding(nn.Module):
    def __init__(self, lips_input_dim, left_hand_input_dim, pose_input_dim, input_size):
        super().__init__()
        self.input_size = input_size
        
        # Positional embedding
        self.positional_embedding = nn.Embedding(input_size + 1, UNITS)
        nn.init.zeros_(self.positional_embedding.weight)
        
        # Landmark embeddings
        self.lips_embedding = LandmarkEmbedding(lips_input_dim, 'lips')
        self.left_hand_embedding = LandmarkEmbedding(left_hand_input_dim, 'left_hand')
        self.pose_embedding = LandmarkEmbedding(pose_input_dim, 'pose')
        
        # Learnable weights for landmarks
        self.landmark_weights = nn.Parameter(torch.zeros(3))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(DENSE_UNITS, UNITS, bias=False),
            nn.GELU(),
            nn.Linear(UNITS, UNITS, bias=False),
        )
        nn.init.xavier_uniform_(self.fc[0].weight)
        nn.init.kaiming_uniform_(self.fc[2].weight, mode='fan_in', nonlinearity='relu')

    def forward(self, lips, left_hand, pose, non_empty_frame_idxs):
        # Get embeddings for each landmark type
        lips_emb = self.lips_embedding(lips)
        left_hand_emb = self.left_hand_embedding(left_hand)
        pose_emb = self.pose_embedding(pose)
        
        # Combine embeddings with learnable weights
        x = torch.stack([lips_emb, left_hand_emb, pose_emb], dim=3)
        weights = F.softmax(self.landmark_weights, dim=0)
        x = x * weights.view(1, 1, 1, -1)
        x = x.sum(dim=3)
        
        # Process through FC layers
        x = self.fc(x)
        
        # Calculate positional indices
        max_frame_idxs = torch.clamp(non_empty_frame_idxs.max(dim=1, keepdim=True)[0], min=1.0)
        normalized_idxs = torch.where(
            non_empty_frame_idxs == -1.0,
            self.input_size,
            (non_empty_frame_idxs / max_frame_idxs * self.input_size).long()
        )
        
        # Add positional embeddings
        x = x + self.positional_embedding(normalized_idxs)
        
        return x


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.GELU(),
            nn.Linear(ff_hidden_dim, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        # Create attention mask: True where masked (invalid)
        key_padding_mask = (mask.squeeze(-1) == 0)

        # Multi-head self-attention
        attn_output, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feedforward
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class Transformer(nn.Module):
    def __init__(self, num_blocks, embed_dim=UNITS, num_heads=8, ff_hidden_dim=UNITS*4, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_hidden_dim, dropout)
            for _ in range(num_blocks)
        ])

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return x

class SLR(nn.Module):
    def __init__(self, input_size, n_cols, n_dims, num_classes, classifier_dropout_ratio, lips_mean, lips_std, left_hands_mean, left_hands_std, pose_mean, pose_std, num_blocks):
        super(SLR, self).__init__()
        self.input_size = input_size
        self.n_cols = n_cols
        self.n_dims = n_dims
        self.num_classes = num_classes

        self.lips_mean = lips_mean
        self.lips_std = lips_std
        self.left_hands_mean = left_hands_mean
        self.left_hands_std = left_hands_std
        self.pose_mean = pose_mean
        self.pose_std = pose_std

        self.lips_input_dim = 40*2
        self.left_hand_input_dim = 21*2
        self.pose_input_dim = 5*2

        self.embedding = Embedding(self.lips_input_dim, self.left_hand_input_dim, self.pose_input_dim, INPUT_SIZE)
        self.transformer = Transformer(num_blocks)
        self.dropout = nn.Dropout(classifier_dropout_ratio)
        self.classifier = nn.Linear(UNITS, num_classes)  # Adjust if embedding output dimension is different

    def forward(self, frames, non_empty_frame_idxs):
        # Padding mask
        mask0 = (non_empty_frame_idxs != -1).float().unsqueeze(2)

        # Random masking
        random_mask = (torch.rand_like(mask0) > 0.25) & (mask0 != 0.0)
        mask = random_mask.float()
        all_masked = (mask.sum(dim=(1, 2), keepdim=True) == 0.0)
        mask = torch.where(all_masked, mask0, mask)

        # Feature slicing
        x = frames[:, :, :, :2]  # shape: [B, INPUT_SIZE, N_COLS, 2]

        lips = x[:, :, :40, :]
        lips = torch.where(
            lips == 0.0,
            torch.tensor(0.0, device=frames.device),
            (lips - self.lips_mean) / self.lips_std
        )

        left_hand = x[:, :, 40:61, :]
        left_hand = torch.where(
            left_hand == 0.0,
            torch.tensor(0.0, device=frames.device),
            (left_hand - self.left_hands_mean) / self.left_hands_std
        )

        pose = x[:, :, 61:66, :]
        pose = torch.where(
            pose == 0.0,
            torch.tensor(0.0, device=frames.device),
            (pose - self.pose_mean) / self.pose_std
        )

        # Flatten
        lips = lips.reshape(-1, self.input_size, 40 * 2)
        left_hand = left_hand.reshape(-1, self.input_size, 21 * 2)
        pose = pose.reshape(-1, self.input_size, 5 * 2)

        # Embedding
        x = self.embedding(lips, left_hand, pose, non_empty_frame_idxs)

        # Transformer
        x = self.transformer(x, mask)

        # Masked pooling
        x = (x * mask).sum(dim=1) / mask.sum(dim=1)

        # Dropout and classification
        x = self.dropout(x)
        x = self.classifier(x)
        return F.softmax(x, dim=1)
