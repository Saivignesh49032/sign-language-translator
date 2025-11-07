import torch
import torch.nn as nn
import math # Often included

# --- GRU Model Definition ---
class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout=0.6): # Matches training dropout
        """ GRU model for sequence classification. """
        super(GRUModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection layer
        self.input_proj = nn.Linear(input_dim, hidden_dim // 2) # Project 225 -> 128
        self.relu_in = nn.ReLU()

        # GRU layer
        gru_dropout_rate = dropout if num_layers > 1 else 0
        self.gru = nn.GRU(hidden_dim // 2, hidden_dim, num_layers, # Input 128, Output 256
                          batch_first=True, dropout=gru_dropout_rate)

        # Classifier Head
        self.fc = nn.Sequential(
            nn.BatchNorm1d(hidden_dim), # Operates on the (B, hidden_dim) output
            nn.ReLU(),
            nn.Dropout(dropout), # Apply dropout here
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        """ Input x shape: (batch_size, seq_length, input_dim) e.g., (B, 32, 225) """
        # Project input
        x = self.relu_in(self.input_proj(x)) # (B, Seq, hidden_dim // 2)

        # Initialize hidden state: (num_layers, batch_size, hidden_dim)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)

        # Pass through GRU
        # out: (B, Seq, hidden_dim), hn: (num_layers, B, hidden_dim)
        out, hn = self.gru(x, h0)

        # Use the output features from the very last time step for classification
        # out[:, -1, :] shape: (batch_size, hidden_dim)
        out = self.fc(out[:, -1, :])
        return out