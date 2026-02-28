
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Any

class STraTSDataset(Dataset):
    """
    Dataset for STraTS model.
    Handles variable length sequences by padding/masking.
    """
    def __init__(self, X_grouped, y_grouped, max_len=100):
        self.X = X_grouped
        self.y = y_grouped
        self.max_len = max_len

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # x_seq: [Seq_Len, Num_Features]
        x_seq = self.X[idx]
        y_label = self.y[idx]
        
        seq_len = x_seq.shape[0]
        
        # Padding
        if seq_len < self.max_len:
            pad_len = self.max_len - seq_len
            # Pad with zeros
            x_seq_padded = np.pad(x_seq, ((0, pad_len), (0, 0)), mode='constant')
            mask = np.concatenate([np.ones(seq_len), np.zeros(pad_len)])
        else:
            x_seq_padded = x_seq[:self.max_len]
            mask = np.ones(self.max_len)
            
        return {
            'x': torch.FloatTensor(x_seq_padded),
            'mask': torch.FloatTensor(mask),
            'y': torch.tensor(y_label, dtype=torch.float32)
        }

class STraMSEmbedding(nn.Module):
    """
    Time-series embedding module.
    Projects scalar features to vectors effectively.
    """
    def __init__(self, num_features, d_model):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        
        # Simple linear projection for each feature value
        # In full STraTS, it uses variable specific embeddings, but for general table input,
        # we can use a linear layer to project [F] dimensions to [d_model]
        # Or if we treat each feature as independent channel?
        # Here we assume X is [Batch, Time, Features]
        
        self.feature_projection = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

    def forward(self, x):
        # x: [Batch, Time, Features]
        # output: [Batch, Time, d_model]
        
        x_emb = self.feature_projection(x)
        x_emb = self.pos_encoder(x_emb)
        return x_emb

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: [Batch, Time, d_model]
        return x + self.pe[:, :x.size(1)]

class STraTSModel(nn.Module):
    """
    Simplified STraTS-like Transformer for Supervised Classification.
    """
    def __init__(self, num_features, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        
        self.embedding = STraMSEmbedding(num_features, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x, mask=None):
        # x: [Batch, Time, Features]
        # mask: [Batch, Time] (1 for valid, 0 for pad)
        
        x_emb = self.embedding(x)
        
        # Create attention mask
        # Transformer expects mask where True is IGNORED (masked out)
        if mask is not None:
             # invert mask: 0 -> True (Padding, ignore), 1 -> False (Keep)
             key_padding_mask = (mask == 0)
        else:
             key_padding_mask = None

        # Transformer Encoder
        # Output: [Batch, Time, d_model]
        feat = self.transformer(x_emb, src_key_padding_mask=key_padding_mask)
        
        # Pooling: Use the last valid time step or mean pool?
        # Typically CLS token or Mean over time.
        # Here we use Mean Pooling over valid steps
        
        if mask is not None:
             mask_expanded = mask.unsqueeze(-1) # [B, T, 1]
             sum_emb = (feat * mask_expanded).sum(dim=1)
             count = mask_expanded.sum(dim=1)
             pooled = sum_emb / (count + 1e-8)
        else:
             pooled = feat.mean(dim=1)
             
        # Classification
        out = self.classifier(pooled)
        return out
