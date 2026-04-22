# ============================================================
# MODULE 3: LSTM - Sentence / Caption Generation
# ============================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Simple vocabulary ────────────────────────────────────────────────────────
class Vocabulary:
    """Minimal token↔id vocabulary used by the LSTM decoder."""

    PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"

    def __init__(self):
        self.word2idx = {self.PAD: 0, self.SOS: 1, self.EOS: 2, self.UNK: 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.freq = {}

    def add_word(self, word):
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        self.freq[word] = self.freq.get(word, 0) + 1

    def build_from_captions(self, captions, min_freq=1):
        for caption in captions:
            for word in caption.lower().split():
                self.add_word(word)
        # Prune rare words
        if min_freq > 1:
            rare = [w for w, f in self.freq.items() if f < min_freq]
            for w in rare:
                idx = self.word2idx.pop(w)
                del self.idx2word[idx]

    def encode(self, sentence):
        tokens = [self.word2idx.get(w, self.word2idx[self.UNK])
                  for w in sentence.lower().split()]
        return [self.word2idx[self.SOS]] + tokens + [self.word2idx[self.EOS]]

    def decode(self, indices):
        words = [self.idx2word.get(i, self.UNK) for i in indices]
        words = [w for w in words if w not in (self.SOS, self.EOS, self.PAD)]
        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)


# ─── LSTM Caption Decoder ─────────────────────────────────────────────────────
class LSTM_CaptionGenerator(nn.Module):
    """
    Attention-equipped LSTM decoder.
    Input  : 512-d CNN embedding
    Output : sequence of word tokens forming a caption
    """

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512,
                 feature_dim=512, num_layers=2, dropout=0.3):
        super(LSTM_CaptionGenerator, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Image feature → initial hidden & cell state
        self.feat2hidden = nn.Linear(feature_dim, hidden_dim)
        self.feat2cell = nn.Linear(feature_dim, hidden_dim)

        # Word embedding
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)

        # Attention mechanism
        self.attn = nn.Linear(hidden_dim + feature_dim, 1)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim + feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Output projection
        self.fc_out = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size)
        )

    def _init_hidden(self, features):
        """Initialise LSTM hidden/cell from image features."""
        h = torch.tanh(self.feat2hidden(features))          # (B, H)
        c = torch.tanh(self.feat2cell(features))            # (B, H)
        # Repeat for num_layers
        h = h.unsqueeze(0).repeat(self.num_layers, 1, 1)   # (L, B, H)
        c = c.unsqueeze(0).repeat(self.num_layers, 1, 1)   # (L, B, H)
        return h, c

    def forward(self, features, captions):
        """
        Teacher-forcing forward pass.
        features : (B, feature_dim)
        captions : (B, T)  token ids INCLUDING <sos> but excluding last token
        """
        B, T = captions.shape
        h, c = self._init_hidden(features)

        embeds = self.embed_dropout(self.embedding(captions))  # (B, T, E)
        feat_exp = features.unsqueeze(1).expand(B, T, -1)      # (B, T, F)
        lstm_input = torch.cat([embeds, feat_exp], dim=-1)     # (B, T, E+F)

        lstm_out, _ = self.lstm(lstm_input, (h, c))            # (B, T, H)
        logits = self.fc_out(lstm_out)                         # (B, T, V)
        return logits

    @torch.no_grad()
    def generate(self, features, vocab, max_len=30, temperature=1.0):
        """
        Greedy / temperature-based caption generation (inference).
        features : (1, feature_dim)  single image
        """
        self.eval()
        device = features.device
        h, c = self._init_hidden(features)

        input_token = torch.tensor([[vocab.word2idx[vocab.SOS]]], device=device)
        generated = []

        for _ in range(max_len):
            embed = self.embed_dropout(self.embedding(input_token))  # (1,1,E)
            feat_exp = features.unsqueeze(1)                         # (1,1,F)
            lstm_in = torch.cat([embed, feat_exp], dim=-1)           # (1,1,E+F)
            out, (h, c) = self.lstm(lstm_in, (h, c))
            logits = self.fc_out(out.squeeze(1)) / temperature       # (1, V)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()

            if next_token == vocab.word2idx[vocab.EOS]:
                break
            generated.append(next_token)
            input_token = torch.tensor([[next_token]], device=device)

        return vocab.decode(generated)

    @torch.no_grad()
    def beam_search(self, features, vocab, beam_width=3, max_len=30):
        """Beam-search decoding for higher-quality captions."""
        self.eval()
        device = features.device
        h, c = self._init_hidden(features)

        sos = vocab.word2idx[vocab.SOS]
        eos = vocab.word2idx[vocab.EOS]

        # beam: list of (score, tokens, h, c)
        beams = [(0.0, [sos], h, c)]
        completed = []

        for _ in range(max_len):
            new_beams = []
            for score, tokens, bh, bc in beams:
                last = torch.tensor([[tokens[-1]]], device=device)
                embed = self.embedding(last)
                feat_exp = features.unsqueeze(1)
                lstm_in = torch.cat([embed, feat_exp], dim=-1)
                out, (nh, nc) = self.lstm(lstm_in, (bh, bc))
                log_probs = F.log_softmax(self.fc_out(out.squeeze(1)), dim=-1)
                topk = torch.topk(log_probs, beam_width)
                for prob, idx in zip(topk.values[0].tolist(),
                                     topk.indices[0].tolist()):
                    new_score = score + prob
                    new_tokens = tokens + [idx]
                    if idx == eos:
                        completed.append((new_score, new_tokens))
                    else:
                        new_beams.append((new_score, new_tokens, nh, nc))

            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            if not beams:
                break

        if completed:
            best = max(completed, key=lambda x: x[0])
        else:
            best = max(beams, key=lambda x: x[0])

        return vocab.decode(best[1][1:])  # skip <sos>


# Quick test
if __name__ == "__main__":
    vocab = Vocabulary()
    sample_captions = [
        "a dog playing in the park",
        "a cat sitting on a chair",
        "a bird flying over the ocean",
        "two people walking on the street"
    ]
    vocab.build_from_captions(sample_captions)
    print(f"[LSTM] Vocab size: {len(vocab)}")

    model = LSTM_CaptionGenerator(vocab_size=len(vocab))
    features = torch.randn(2, 512)
    caps = torch.randint(0, len(vocab), (2, 10))
    logits = model(features, caps)
    print(f"[LSTM] Logits shape: {logits.shape}")

    caption = model.generate(features[:1], vocab)
    print(f"[LSTM] Generated caption: '{caption}'")
    beam_cap = model.beam_search(features[:1], vocab)
    print(f"[LSTM] Beam-search caption: '{beam_cap}'")
    print("[LSTM] Module OK ✓")
