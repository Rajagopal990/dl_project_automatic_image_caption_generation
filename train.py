# ============================================================
# TRAINING SCRIPT - Train all modules end-to-end
# ============================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import FakeData
from tqdm import tqdm
import os

from ann_label_predictor import ANN_LabelPredictor
from cnn_object_detector import CNN_ObjectDetector
from lstm_caption_generator import LSTM_CaptionGenerator, Vocabulary
from gan_cnn_pipeline import FullCaptioningPipeline, GANTrainer


# ─── Synthetic Caption Dataset ───────────────────────────────────────────────
SAMPLE_CAPTIONS = [
    "a dog playing in the sunny park",
    "a cat sitting on a wooden chair",
    "a bird flying over the blue ocean",
    "people walking on a busy street",
    "a red car parked near a building",
    "a ship sailing on the calm sea",
    "a horse running on green grass",
    "a deer standing in the forest",
    "a frog sitting near a pond",
    "a truck driving on the highway",
]

LABEL_MAP = {
    0: "airplane", 1: "automobile", 2: "bird",  3: "cat",  4: "deer",
    5: "dog",      6: "frog",       7: "horse",  8: "ship", 9: "truck"
}


class SyntheticCaptionDataset(Dataset):
    """
    Uses FakeData (random images) with synthetic captions for demo training.
    Replace with a real dataset like COCO for production.
    """

    def __init__(self, size=200, vocab=None, max_caption_len=15):
        self.size = size
        self.vocab = vocab
        self.max_len = max_caption_len

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
        self.fake_data = FakeData(size=size, image_size=(3, 224, 224),
                                  num_classes=10, transform=self.transform)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        image, label = self.fake_data[idx]
        caption_text = SAMPLE_CAPTIONS[label % len(SAMPLE_CAPTIONS)]
        tokens = self.vocab.encode(caption_text)

        # Pad / truncate
        tokens = tokens[:self.max_len]
        padded = tokens + [0] * (self.max_len - len(tokens))
        return image, label, torch.tensor(padded, dtype=torch.long)


def collate_fn(batch):
    images, labels, captions = zip(*batch)
    return torch.stack(images), torch.tensor(labels), torch.stack(captions)


# ─── Trainer ─────────────────────────────────────────────────────────────────
class Trainer:

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Trainer] Using device: {self.device}")

        # Build vocabulary
        self.vocab = Vocabulary()
        self.vocab.build_from_captions(SAMPLE_CAPTIONS)
        print(f"[Trainer] Vocabulary size: {len(self.vocab)}")

        # Build models
        self.cnn = CNN_ObjectDetector(num_classes=10, pretrained=False).to(self.device)
        self.ann = ANN_LabelPredictor(input_dim=512, num_classes=10).to(self.device)
        self.lstm = LSTM_CaptionGenerator(
            vocab_size=len(self.vocab), embed_dim=128, hidden_dim=256
        ).to(self.device)

        self.pipeline = FullCaptioningPipeline(
            self.cnn, self.ann, self.lstm, self.vocab
        ).to(self.device)

        self.gan_trainer = GANTrainer(
            self.pipeline.generator, self.pipeline.discriminator,
            device=self.device
        )

        # Optimisers
        self.opt_cnn = optim.Adam(self.cnn.parameters(), lr=config["lr"])
        self.opt_ann = optim.Adam(self.ann.parameters(), lr=config["lr"])
        self.opt_lstm = optim.Adam(self.lstm.parameters(), lr=config["lr"])

        # Loss functions
        self.cls_loss_fn = nn.CrossEntropyLoss()
        self.cap_loss_fn = nn.CrossEntropyLoss(ignore_index=0)

        # Dataset
        dataset = SyntheticCaptionDataset(
            size=config["dataset_size"], vocab=self.vocab
        )
        self.loader = DataLoader(
            dataset, batch_size=config["batch_size"],
            shuffle=True, collate_fn=collate_fn, num_workers=0
        )

    def train_epoch(self, epoch):
        self.cnn.train(); self.ann.train(); self.lstm.train()
        total_cls, total_cap, total_g, total_d = 0, 0, 0, 0

        for images, labels, captions in tqdm(self.loader,
                                              desc=f"Epoch {epoch+1}",
                                              leave=False):
            images  = images.to(self.device)
            labels  = labels.to(self.device)
            captions = captions.to(self.device)

            # ── Step A: CNN + ANN classification ─────────────────────────
            cnn_out = self.cnn(images)
            features = cnn_out["embedding"]

            self.opt_cnn.zero_grad()
            self.opt_ann.zero_grad()
            ann_logits = self.ann(features.detach())
            cls_loss = self.cls_loss_fn(ann_logits, labels)
            cls_loss.backward()
            self.opt_cnn.step()
            self.opt_ann.step()
            total_cls += cls_loss.item()

            # ── Step B: LSTM caption generation ──────────────────────────
            self.opt_lstm.zero_grad()
            input_caps = captions[:, :-1]  # all but last token
            target_caps = captions[:, 1:]  # all but first token

            features_detached = features.detach()
            logits = self.lstm(features_detached, input_caps)  # (B, T, V)
            B, T, V = logits.shape
            cap_loss = self.cap_loss_fn(
                logits.reshape(B * T, V),
                target_caps.reshape(B * T)
            )
            cap_loss.backward()
            nn.utils.clip_grad_norm_(self.lstm.parameters(), 5.0)
            self.opt_lstm.step()
            total_cap += cap_loss.item()

            # ── Step C: GAN training ──────────────────────────────────────
            gan_losses = self.gan_trainer.train_step(
                features.detach(), labels.tolist()
            )
            total_g += gan_losses["g_loss"]
            total_d += gan_losses["d_loss"]

        n = len(self.loader)
        print(f"  Epoch {epoch+1:3d} | "
              f"cls={total_cls/n:.4f} | "
              f"cap={total_cap/n:.4f} | "
              f"g={total_g/n:.4f} | "
              f"d={total_d/n:.4f}")

    def train(self):
        print(f"\n{'='*60}")
        print("  AUTOMATIC IMAGE CAPTURING SYSTEM — TRAINING")
        print(f"{'='*60}\n")
        for epoch in range(self.config["epochs"]):
            self.train_epoch(epoch)

        self.save_models()
        print("\n[Trainer] Training complete! Models saved.")

    def save_models(self):
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(self.cnn.state_dict(),   "checkpoints/cnn.pth")
        torch.save(self.ann.state_dict(),   "checkpoints/ann.pth")
        torch.save(self.lstm.state_dict(),  "checkpoints/lstm.pth")
        torch.save(self.pipeline.generator.state_dict(),     "checkpoints/gan_g.pth")
        torch.save(self.pipeline.discriminator.state_dict(), "checkpoints/gan_d.pth")
        torch.save(self.vocab.word2idx, "checkpoints/vocab.pth")
        print("[Trainer] Checkpoints saved to ./checkpoints/")

    def load_models(self):
        self.cnn.load_state_dict(torch.load("checkpoints/cnn.pth", map_location=self.device))
        self.ann.load_state_dict(torch.load("checkpoints/ann.pth", map_location=self.device))
        self.lstm.load_state_dict(torch.load("checkpoints/lstm.pth", map_location=self.device))
        self.pipeline.generator.load_state_dict(torch.load("checkpoints/gan_g.pth", map_location=self.device))
        self.vocab.word2idx = torch.load("checkpoints/vocab.pth", map_location="cpu")
        self.vocab.idx2word = {v: k for k, v in self.vocab.word2idx.items()}
        print("[Trainer] Checkpoints loaded ✓")


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    config = {
        "lr":           1e-3,
        "epochs":       5,        # increase for real training
        "batch_size":   16,
        "dataset_size": 160,      # use real COCO for production
    }
    trainer = Trainer(config)
    trainer.train()
