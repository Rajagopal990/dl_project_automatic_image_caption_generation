# ============================================================
# MODULE 1: ANN - Basic Label Prediction
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class ANN_LabelPredictor(nn.Module):
    """
    Artificial Neural Network for basic label prediction.
    Takes flattened image features and predicts top-level category labels.
    """

    def __init__(self, input_dim=512, hidden_dims=[256, 128], num_classes=10):
        super(ANN_LabelPredictor, self).__init__()

        layers = []
        in_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, num_classes))
        self.network = nn.Sequential(*layers)

        # Label names for CIFAR-10 style classification
        self.label_names = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"
        ]

    def forward(self, x):
        # Flatten if needed
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)

    def predict_labels(self, features, top_k=3):
        """Returns top-k predicted labels with confidence scores."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(features)
            probs = F.softmax(logits, dim=-1)
            top_probs, top_indices = torch.topk(probs, top_k, dim=-1)

        results = []
        for i in range(top_indices.size(0)):
            labels = [self.label_names[idx] for idx in top_indices[i].tolist()]
            scores = top_probs[i].tolist()
            results.append(list(zip(labels, scores)))
        return results


# Quick test
if __name__ == "__main__":
    model = ANN_LabelPredictor(input_dim=512, hidden_dims=[256, 128], num_classes=10)
    dummy_input = torch.randn(4, 512)
    output = model(dummy_input)
    print(f"[ANN] Output shape: {output.shape}")
    labels = model.predict_labels(dummy_input)
    print(f"[ANN] Predicted labels (batch[0]): {labels[0]}")
