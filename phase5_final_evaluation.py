import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt

# --- ARCHITECTURE (Must match Phase 4) ---
class ImplicitGraphGCN(nn.Module):
    def __init__(self, in_dim=54, hidden_dim=64):
        super(ImplicitGraphGCN, self).__init__()
        self.w_explicit = nn.Linear(in_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, A_seq, A_type):
        h = torch.relu(torch.matmul(A_seq + A_type, self.w_explicit(x)))
        q, k = self.query(h), self.key(h)
        A_imp = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (64**0.5), dim=-1)
        h_imp = torch.matmul(A_imp, h)
        lstm_out, _ = self.lstm(h_imp)
        logits = self.fc(lstm_out[:, -1, :])
        return torch.sigmoid(logits)

def run_evaluation():
    print("📋 STARTING FINAL EVALUATION...")
    # 1. Load Data
    X = np.load('processed_graphs/node_features_X.npz')['data']
    A_seq = np.load('processed_graphs/adj_sequential_A.npz')['data']
    A_type = np.load('processed_graphs/adj_type_A.npz')['data']
    Y = np.load('processed_graphs/labels_Y.npy')

    dataset = TensorDataset(torch.Tensor(X), torch.Tensor(A_seq), torch.Tensor(A_type), torch.Tensor(Y))
    loader = DataLoader(dataset, batch_size=512, shuffle=False)

    # 2. Load Trained Model
    model = ImplicitGraphGCN()
    model.load_state_dict(torch.load('dual_gcn_implicit_model.pth'))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for b_x, b_seq, b_type, b_y in loader:
            probs = model(b_x, b_seq, b_type).squeeze()
            all_preds.extend(probs.cpu().numpy())
            all_labels.extend(b_y.cpu().numpy())

    # 3. Metrics Calculation
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # We use a threshold of 0.5 for the Confusion Matrix
    binary_preds = (all_preds > 0.5).astype(int)
    cm = confusion_matrix(all_labels, binary_preds)
    
    print("\n--- FINAL CLASSIFICATION REPORT ---")
    print(classification_report(all_labels, binary_preds))
    print(f"Final ROC-AUC Score: {roc_auc_score(all_labels, all_preds):.4f}")

    print("\n--- CONFUSION MATRIX ---")
    print(f"True Negatives: {cm[0][0]} (Correct Normal)")
    print(f"False Positives: {cm[0][1]} (False Alarms)")
    print(f"False Negatives: {cm[1][0]} (Missed Threats)")
    print(f"True Positives: {cm[1][1]} (Caught Threats)")

    # 4. Save results to a text file for your research documentation
    with open('evaluation_results.txt', 'w') as f:
        f.write(f"ROC-AUC: {roc_auc_score(all_labels, all_preds):.4f}\n")
        f.write(classification_report(all_labels, binary_preds))

if __name__ == "__main__":
    run_evaluation()
