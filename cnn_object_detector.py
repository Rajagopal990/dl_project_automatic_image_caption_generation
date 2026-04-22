# ============================================================
# MODULE 2: CNN - Object Detection & Feature Extraction
# ============================================================
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


class CNN_ObjectDetector(nn.Module):
    """
    CNN backbone using pretrained ResNet-50 for:
    1. Feature extraction (512-d embedding)
    2. Object detection (bounding box regression)
    3. Object classification
    """

    def __init__(self, num_classes=10, pretrained=True):
        super(CNN_ObjectDetector, self).__init__()

        # Backbone: ResNet-50 pretrained on ImageNet
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

        # Feature extractor: everything except the final FC layer
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-2])  # (B, 2048, 7, 7)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # (B, 2048, 1, 1)

        # Project to 512-d embedding for ANN / LSTM
        self.embedding_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Classification head
        self.classifier = nn.Linear(512, num_classes)

        # Bounding box regression head (simple anchor-free regression)
        self.bbox_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # [x_min, y_min, x_max, y_max] normalised 0-1
        )

        # Freeze backbone layers for faster fine-tuning
        for param in self.feature_extractor[:6].parameters():
            param.requires_grad = False

    def forward(self, x):
        feats = self.feature_extractor(x)          # (B, 2048, 7, 7)
        pooled = self.avgpool(feats)               # (B, 2048, 1, 1)
        pooled = pooled.view(pooled.size(0), -1)   # (B, 2048)
        embedding = self.embedding_head(pooled)    # (B, 512)
        class_logits = self.classifier(embedding)  # (B, num_classes)
        bbox_preds = self.bbox_head(embedding)     # (B, 4)
        return {
            "embedding": embedding,
            "class_logits": class_logits,
            "bbox": torch.sigmoid(bbox_preds)      # normalise to [0,1]
        }

    def extract_features(self, x):
        """Returns only the 512-d embedding (used by LSTM & ANN)."""
        out = self.forward(x)
        return out["embedding"]


class ImagePreprocessor:
    """Handles image loading and preprocessing for the CNN."""

    def __init__(self, image_size=224):
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def preprocess(self, image_path_or_pil):
        """Accepts file path or PIL Image → returns tensor (1, 3, H, W)."""
        if isinstance(image_path_or_pil, str):
            img = Image.open(image_path_or_pil).convert("RGB")
        else:
            img = image_path_or_pil.convert("RGB")
        return self.transform(img).unsqueeze(0)  # add batch dim

    def preprocess_batch(self, images):
        """List of PIL Images → batched tensor."""
        tensors = [self.transform(img.convert("RGB")) for img in images]
        return torch.stack(tensors)


# Quick test
if __name__ == "__main__":
    model = CNN_ObjectDetector(num_classes=10, pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"[CNN] Embedding shape  : {out['embedding'].shape}")
    print(f"[CNN] Class logits shape: {out['class_logits'].shape}")
    print(f"[CNN] BBox preds shape : {out['bbox'].shape}")
    print("[CNN] Module OK ✓")
