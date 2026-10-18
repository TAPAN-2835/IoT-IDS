import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Plain feed-forward baseline (no convolution, no recurrence).
    Used in the ablation to test whether the CNN and GRU parts of the hybrid add
    anything over a simple network of similar size on tabular features.
    Input -> Dense(64) -> ReLU -> Dropout -> Dense(32) -> ReLU -> Output
    """
    def __init__(self, input_dim, num_classes=1):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """
    1D CNN Baseline
    Input -> Conv1D -> BatchNorm -> ReLU -> MaxPooling -> Dropout -> Dense -> Output
    Note: CNN is tested empirically on ordered flow features. 
    We do not claim feature ordering is naturally spatial.
    """
    def __init__(self, input_dim, num_classes=1):
        super(CNN1D, self).__init__()
        
        # input_dim corresponds to the number of features.
        # We treat the tabular vector as 1 channel, sequence length = input_dim.
        # Shape expected by Conv1d: (batch_size, in_channels, sequence_length) -> (N, 1, input_dim)
        
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.2)
        )
        
        # Calculate size after Conv and MaxPool
        # Length becomes input_dim // 2
        linear_input_size = 32 * (input_dim // 2)
        
        self.dense = nn.Sequential(
            nn.Linear(linear_input_size, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x shape: (N, input_dim)
        x = x.unsqueeze(1) # (N, 1, input_dim)
        x = self.conv(x) # (N, 32, input_dim // 2)
        x = x.view(x.size(0), -1) # Flatten (N, 32 * (input_dim // 2))
        x = self.dense(x)
        return x

class GRUBaseline(nn.Module):
    """
    GRU Baseline
    Limitation Documented: The preprocessed dataset does not provide defensible 
    temporal sequence information since IP and timestamps were removed as leakage.
    We DO NOT create fake temporal sequences by randomly reshaping independent rows.
    This GRU experiment is explicitly scoped as exploratory, treating the feature vector
    as a single time step sequence (seq_len=1, input_size=input_dim).
    """
    def __init__(self, input_dim, num_classes=1):
        super(GRUBaseline, self).__init__()
        
        # Sequence length = 1, input_size = input_dim
        self.gru = nn.GRU(input_size=input_dim, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.dense = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x shape: (N, input_dim)
        x = x.unsqueeze(1) # (N, seq_len=1, input_size=input_dim)
        out, _ = self.gru(x) # out shape: (N, 1, 64)
        out = out[:, -1, :] # (N, 64)
        out = self.dropout(out)
        out = self.dense(out)
        return out

class CNN_GRU(nn.Module):
    """
    Proposed Hybrid CNN-GRU
    Input -> Conv1D -> BatchNorm -> ReLU -> MaxPooling -> Dropout -> GRU -> Dense -> Dropout -> Output
    """
    def __init__(self, input_dim, num_classes=1, conv_filters=32, kernel_size=3,
                 gru_units=64, dense_units=32, dropout=0.2):
        super(CNN_GRU, self).__init__()
        # Defaults reproduce the original architecture, so earlier checkpoints still load.
        
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=conv_filters, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(conv_filters),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout)
        )
        
        # Output of conv is (N, conv_filters, input_dim // 2)
        # We transpose this to (N, input_dim // 2, conv_filters) so seq_len = input_dim // 2
        
        self.gru = nn.GRU(input_size=conv_filters, hidden_size=gru_units, batch_first=True)
        self.dense = nn.Sequential(
            nn.Linear(gru_units, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, num_classes)
        )

    def forward(self, x):
        # x shape: (N, input_dim)
        x = x.unsqueeze(1) # (N, 1, input_dim)
        x = self.conv(x) # (N, 32, input_dim // 2)
        
        # Transpose for GRU: (batch, seq_len, features)
        x = x.transpose(1, 2) # (N, input_dim // 2, 32)
        
        out, _ = self.gru(x) # (N, input_dim // 2, 64)
        out = out[:, -1, :] # Take last hidden state (N, 64)
        out = self.dense(out)
        return out


class UnifiedCNNGRU(nn.Module):
    """
    One CNN-GRU network for two datasets, with a shared classifier over one label space.

    Edge-IIoTset branch: a window of W consecutive packets, (N, W, d_packet). The
      convolution runs over TIME (neighbouring packets) and the GRU reads the packets in
      order, so the recurrent part sees a real sequence. Optional window summary features
      (N, d_agg) join the GRU state.
    CICIoT2023 branch: a flow-window feature vector, (N, d_cic), with the original design
      (convolution over feature positions, GRU over the convolved positions); these records
      carry no packet order.
    Both branches produce a vector of size gru_units that goes through the same classifier.
    forward() returns logits for the Edge rows followed by the CICIoT2023 rows.
    """
    def __init__(self, d_packet, d_cic, num_classes, d_agg=0, conv_filters=64, kernel_size=3,
                 cic_kernel_size=5, gru_units=128, dense_units=64, dropout=0.2):
        super().__init__()
        self.edge_conv = nn.Sequential(
            nn.Conv1d(d_packet, conv_filters, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(conv_filters), nn.ReLU(), nn.Dropout(dropout))
        self.edge_gru = nn.GRU(conv_filters, gru_units, batch_first=True)
        self.edge_agg = nn.Sequential(nn.Linear(d_agg, gru_units), nn.ReLU()) if d_agg else None
        self.edge_merge = nn.Linear(2 * gru_units, gru_units) if d_agg else None
        self.cic_conv = nn.Sequential(
            nn.Conv1d(1, conv_filters, cic_kernel_size, padding=cic_kernel_size // 2),
            nn.BatchNorm1d(conv_filters), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(dropout))
        self.cic_gru = nn.GRU(conv_filters, gru_units, batch_first=True)
        self.head = nn.Sequential(nn.Linear(gru_units, dense_units), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(dense_units, num_classes))

    def encode_edge(self, seq, agg=None):
        x = self.edge_conv(seq.transpose(1, 2)).transpose(1, 2)    # (N, W, conv_filters)
        h = self.edge_gru(x)[0][:, -1, :]                           # state after the last packet
        if self.edge_agg is not None:
            h = torch.relu(self.edge_merge(torch.cat([h, self.edge_agg(agg)], dim=1)))
        return h

    def encode_cic(self, x):
        z = self.cic_conv(x.unsqueeze(1)).transpose(1, 2)           # (N, d_cic // 2, conv_filters)
        return self.cic_gru(z)[0][:, -1, :]

    def forward(self, edge_seq=None, edge_agg=None, cic=None):
        parts = []
        if edge_seq is not None and len(edge_seq):
            parts.append(self.encode_edge(edge_seq, edge_agg))
        if cic is not None and len(cic):
            parts.append(self.encode_cic(cic))
        return self.head(torch.cat(parts))
