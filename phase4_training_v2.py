import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

class ImplicitGraphGCN(nn.Module):
    def __init__(self, in_dim=54, hidden_dim=64):
        super(ImplicitGraphGCN, self).__init__()
        self.w_explicit = nn.Linear(in_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, A_seq, A_type):
        h = F.relu(torch.matmul(A_seq + A_type, self.w_explicit(x)))
        q, k = self.query(h), self.key(h)
        # NOVELTY: Implicit Graph attention calculation
        A_imp = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (64**0.5), dim=-1)
        h_imp = torch.matmul(A_imp, h)
        lstm_out, _ = self.lstm(h_imp)
        logits = self.fc(lstm_out[:, -1, :])
        return logits # Returning raw logits for BCEWithLogitsLoss stability

def run_training():
    print("📦 Loading tensors into 170GB RAM...")
    X = np.load('processed_graphs/node_features_X.npz')['data']
    A_seq = np.load('processed_graphs/adj_sequential_A.npz')['data']
    A_type = np.load('processed_graphs/adj_type_A.npz')['data']
    Y = np.load('processed_graphs/labels_Y.npy')

    dataset = TensorDataset(torch.Tensor(X), torch.Tensor(A_seq), torch.Tensor(A_type), torch.Tensor(Y))
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = ImplicitGraphGCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Author's standard: 10,000x penalty for missing a malicious session
    pos_weight_val = 10000.0

    print("🏁 Starting Training (Fixed Batch Weighting)...")
    for epoch in range(1, 11):
        total_loss = 0
        for b_x, b_seq, b_type, b_y in tqdm(loader, desc=f"Epoch {epoch}"):
            optimizer.zero_grad()
            logits = model(b_x, b_seq, b_type).squeeze()

            # FIXED: Apply weight ONLY to the malicious samples in THIS batch
            # This ensures size consistency (256 == 256)
            weights = torch.where(b_y == 1, torch.tensor(pos_weight_val), torch.tensor(1.0))
            loss = F.binary_cross_entropy_with_logits(logits, b_y, weight=weights)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch} | Avg Batch Loss: {total_loss/len(loader):.6f}")

    # Save the model weights
    torch.save(model.state_state_dict(), 'dual_gcn_implicit_model.pth')
    print("✅ Training complete. Model saved.")

if __name__ == "__main__":
    run_training()