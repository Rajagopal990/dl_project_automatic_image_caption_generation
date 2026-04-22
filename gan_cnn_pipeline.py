# ============================================================
# MODULE 5: GAN + CNN - Full Captioning Pipeline
# ============================================================
"""
GAN component: A conditional GAN that learns to generate
visual feature embeddings (image→feature distribution).
Combined with CNN encoder for the complete end-to-end pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np


# ─── GAN: Generator ──────────────────────────────────────────────────────────
class GAN_Generator(nn.Module):
    """
    Generator G(z, c) → visual feature embedding.
    z = random noise, c = class condition (one-hot or label embedding)
    Produces 512-d feature vector conditioned on class.
    """

    def __init__(self, noise_dim=128, condition_dim=10, output_dim=512):
        super(GAN_Generator, self).__init__()
        input_dim = noise_dim + condition_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, output_dim),
            nn.Tanh()
        )

    def forward(self, noise, condition):
        x = torch.cat([noise, condition], dim=-1)
        return self.net(x)


# ─── GAN: Discriminator ───────────────────────────────────────────────────────
class GAN_Discriminator(nn.Module):
    """
    Discriminator D(f, c) → real/fake probability.
    f = 512-d feature vector, c = class condition
    """

    def __init__(self, feature_dim=512, condition_dim=10):
        super(GAN_Discriminator, self).__init__()
        input_dim = feature_dim + condition_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)  # raw logit (use BCEWithLogitsLoss)
        )

    def forward(self, features, condition):
        x = torch.cat([features, condition], dim=-1)
        return self.net(x)


# ─── Full Pipeline ────────────────────────────────────────────────────────────
class FullCaptioningPipeline(nn.Module):
    """
    End-to-end pipeline that combines:
      CNN  → extract real features from image
      GAN  → augment / hallucinate missing feature diversity
      ANN  → predict labels from features
      LSTM → generate raw captions from features
    """

    def __init__(self,
                 cnn_model,
                 ann_model,
                 lstm_model,
                 vocab,
                 num_classes=10,
                 noise_dim=128,
                 feature_dim=512):
        super(FullCaptioningPipeline, self).__init__()

        self.cnn = cnn_model
        self.ann = ann_model
        self.lstm = lstm_model
        self.vocab = vocab
        self.num_classes = num_classes
        self.noise_dim = noise_dim

        # GAN components
        self.generator = GAN_Generator(
            noise_dim=noise_dim,
            condition_dim=num_classes,
            output_dim=feature_dim
        )
        self.discriminator = GAN_Discriminator(
            feature_dim=feature_dim,
            condition_dim=num_classes
        )

        # Feature fusion: blend real CNN features with GAN-augmented features
        self.feature_fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )

    def _one_hot(self, class_indices, device):
        oh = torch.zeros(len(class_indices), self.num_classes, device=device)
        for i, idx in enumerate(class_indices):
            oh[i, idx % self.num_classes] = 1.0
        return oh

    def extract_and_augment(self, images, use_gan=True):
        """
        Step 1+2: CNN feature extraction + GAN augmentation.
        Returns enriched feature vectors.
        """
        device = images.device

        # Real CNN features
        cnn_out = self.cnn(images)
        real_features = cnn_out["embedding"]           # (B, 512)
        class_logits = cnn_out["class_logits"]
        pred_classes = class_logits.argmax(dim=-1).tolist()

        if use_gan:
            # Condition GAN on predicted class
            condition = self._one_hot(pred_classes, device)  # (B, num_classes)
            noise = torch.randn(images.size(0), self.noise_dim, device=device)
            gan_features = self.generator(noise, condition)   # (B, 512)

            # Fuse real + generated features
            fused = self.feature_fusion(
                torch.cat([real_features, gan_features], dim=-1)
            )
        else:
            fused = real_features

        return fused, pred_classes

    def generate_caption(self, images, use_gan=True, beam=True,
                         temperature=0.8, beam_width=3):
        """
        Full pipeline: image → raw caption string.
        """
        self.eval()
        with torch.no_grad():
            # 1. CNN + GAN feature extraction
            features, pred_classes = self.extract_and_augment(images, use_gan)

            # 2. ANN label prediction
            ann_logits = self.ann(features)
            ann_labels = self.ann.predict_labels(features, top_k=3)

            # 3. LSTM caption generation
            captions = []
            for i in range(images.size(0)):
                feat_i = features[i:i+1]  # (1, 512)
                if beam:
                    cap = self.lstm.beam_search(feat_i, self.vocab,
                                                beam_width=beam_width)
                else:
                    cap = self.lstm.generate(feat_i, self.vocab,
                                             temperature=temperature)
                captions.append(cap)

        return {
            "captions": captions,
            "labels": ann_labels,
            "features": features.detach()
        }


# ─── GAN Training Helper ─────────────────────────────────────────────────────
class GANTrainer:
    """Handles the GAN training loop (adversarial + feature matching loss)."""

    def __init__(self, generator, discriminator, device="cpu", lr=2e-4):
        self.G = generator.to(device)
        self.D = discriminator.to(device)
        self.device = device

        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_features, class_labels):
        B = real_features.size(0)
        real_labels = torch.ones(B, 1, device=self.device)
        fake_labels = torch.zeros(B, 1, device=self.device)

        condition = torch.zeros(B, 10, device=self.device)
        for i, c in enumerate(class_labels):
            condition[i, c % 10] = 1.0

        # ── Discriminator step ────────────────────────────────────────────
        self.opt_D.zero_grad()
        d_real = self.D(real_features.detach(), condition)
        loss_real = self.criterion(d_real, real_labels)

        noise = torch.randn(B, self.G.net[0].in_features - 10, device=self.device)
        fake_features = self.G(noise, condition).detach()
        d_fake = self.D(fake_features, condition)
        loss_fake = self.criterion(d_fake, fake_labels)

        d_loss = (loss_real + loss_fake) / 2
        d_loss.backward()
        self.opt_D.step()

        # ── Generator step ────────────────────────────────────────────────
        self.opt_G.zero_grad()
        noise = torch.randn(B, self.G.net[0].in_features - 10, device=self.device)
        fake_features = self.G(noise, condition)
        d_pred = self.D(fake_features, condition)
        g_loss = self.criterion(d_pred, real_labels)  # fool D
        g_loss.backward()
        self.opt_G.step()

        return {"d_loss": d_loss.item(), "g_loss": g_loss.item()}


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Import sibling modules
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from cnn_object_detector import CNN_ObjectDetector
    from ann_label_predictor import ANN_LabelPredictor
    from lstm_caption_generator import LSTM_CaptionGenerator, Vocabulary

    vocab = Vocabulary()
    vocab.build_from_captions([
        "a dog playing in the park",
        "a cat sitting on a red chair",
        "a bird flying over the ocean",
        "people walking on a sunny street",
        "a car parked next to a building"
    ])

    cnn = CNN_ObjectDetector(num_classes=10, pretrained=False)
    ann = ANN_LabelPredictor(input_dim=512, num_classes=10)
    lstm = LSTM_CaptionGenerator(vocab_size=len(vocab))

    pipeline = FullCaptioningPipeline(cnn, ann, lstm, vocab)
    dummy_images = torch.randn(2, 3, 224, 224)
    result = pipeline.generate_caption(dummy_images, use_gan=True)
    print(f"[Pipeline] Captions : {result['captions']}")
    print(f"[Pipeline] Labels   : {result['labels']}")
    print("[Pipeline] Full pipeline OK ✓")

    # GAN training test
    trainer = GANTrainer(pipeline.generator, pipeline.discriminator)
    fake_feats = torch.randn(4, 512)
    losses = trainer.train_step(fake_feats, [0, 1, 2, 3])
    print(f"[GAN] d_loss={losses['d_loss']:.4f}  g_loss={losses['g_loss']:.4f}")
