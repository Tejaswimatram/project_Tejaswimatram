"""
model.py — baseline model components for the story sequence task.
Visual Encoder -> Text Encoder -> Fusion -> Sequence Model -> Attention -> Decoders
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VisualEncoder(nn.Module):
    def __init__(self, embed_dim=512, freeze=True):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        resnet.fc = nn.Identity()  # 512-dim pooled features
        self.backbone = resnet
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Linear(512, embed_dim) if embed_dim != 512 else nn.Identity()

    def forward(self, images):
        orig_shape = images.shape[:-3]
        images = images.reshape(-1, *images.shape[-3:])
        if self.freeze:
            with torch.no_grad():
                feats = self.backbone(images)
        else:
            feats = self.backbone(images)
        feats = self.proj(feats)
        return feats.reshape(*orig_shape, -1)


class TextEncoder(nn.Module):
    """LSTM encoder: embeds token ids, returns final hidden state per (image, text) step."""
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, text_ids):
        # text_ids: (..., max_text_len) -> flatten leading dims for the LSTM
        orig_shape = text_ids.shape[:-1]
        L = text_ids.shape[-1]
        text_ids = text_ids.reshape(-1, L)
        emb = self.embedding(text_ids)
        _, (h_n, _) = self.lstm(emb)
        feats = h_n[-1]
        return feats.reshape(*orig_shape, -1)


class FusionModule(nn.Module):
    """Baseline fusion: concat + linear. Swap this for cross-attention in Phase 4 (innovation)."""
    def __init__(self, visual_dim, text_dim, fused_dim=512):
        super().__init__()
        self.linear = nn.Linear(visual_dim + text_dim, fused_dim)

    def forward(self, visual_feats, text_feats):
        fused = torch.cat([visual_feats, text_feats], dim=-1)
        return F.relu(self.linear(fused))


class SequenceModel(nn.Module):
    """LSTM over fused per-step vectors; masks variable-length prefixes."""
    def __init__(self, fused_dim=512, hidden_dim=512):
        super().__init__()
        self.lstm = nn.LSTM(fused_dim, hidden_dim, batch_first=True)

    def forward(self, fused_seq, mask):
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            fused_seq, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, _) = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=fused_seq.size(1)
        )
        return outputs, h_n[-1]  # (B, K, hidden_dim), (B, hidden_dim)


class AdditiveAttention(nn.Module):
    """Bahdanau-style attention over sequence model outputs."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, query, keys, mask):
        q = self.W_q(query).unsqueeze(1)
        k = self.W_k(keys)
        scores = self.v(torch.tanh(q + k)).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)
        return context, weights  # weights kept for Phase 5 explainability


class TextDecoder(nn.Module):
    """LSTM decoder generating the next sentence, teacher-forced."""
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, context, target_text_ids):
        decoder_input = target_text_ids[:, :-1]      # predict tokens[1:] from tokens[:-1]
        emb = self.embedding(decoder_input)
        h0 = context.unsqueeze(0)
        c0 = torch.zeros_like(h0)
        outputs, _ = self.lstm(emb, (h0, c0))
        return self.out(outputs)                      # (B, max_len-1, vocab_size)

    @torch.no_grad()
    def generate(self, context, sos_idx, eos_idx, max_len, pad_idx=0):
        batch_size = context.size(0)
        device = context.device
        h = context.unsqueeze(0)
        c = torch.zeros_like(h)
        input_token = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)

        generated = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            emb = self.embedding(input_token)
            out, (h, c) = self.lstm(emb, (h, c))
            logits = self.out(out[:, -1, :])
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, pad_idx), next_token)
            generated.append(next_token)
            finished = finished | (next_token == eos_idx)
            input_token = next_token.unsqueeze(1)
            if finished.all():
                break

        return torch.stack(generated, dim=1)  # (B, gen_len)


class ImageEmbeddingPredictor(nn.Module):
    """Predicts the next image's embedding (not raw pixels) from the context vector."""
    def __init__(self, hidden_dim=512, image_embed_dim=512):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, image_embed_dim)

    def forward(self, context):
        return self.linear(context)


class StoryModel(nn.Module):
    """Wires all components together for one forward pass over a batch."""
    def __init__(self, vocab_size, pad_idx=0, visual_dim=512, text_dim=512,
                 fused_dim=512, hidden_dim=512, freeze_visual=True):
        super().__init__()
        self.visual_encoder = VisualEncoder(embed_dim=visual_dim, freeze=freeze_visual)
        self.text_encoder = TextEncoder(vocab_size, hidden_dim=text_dim, pad_idx=pad_idx)
        self.fusion = FusionModule(visual_dim, text_dim, fused_dim)
        self.sequence_model = SequenceModel(fused_dim, hidden_dim)
        self.attention = AdditiveAttention(hidden_dim)
        self.text_decoder = TextDecoder(vocab_size, hidden_dim=hidden_dim, pad_idx=pad_idx)
        self.image_predictor = ImageEmbeddingPredictor(hidden_dim, visual_dim)

    def forward(self, batch):
        visual_feats = self.visual_encoder(batch["input_images"])
        text_feats = self.text_encoder(batch["input_text_ids"])
        fused = self.fusion(visual_feats, text_feats)

        seq_outputs, last_hidden = self.sequence_model(fused, batch["input_mask"])
        context, attn_weights = self.attention(last_hidden, seq_outputs, batch["input_mask"])

        text_logits = self.text_decoder(context, batch["target_text_ids"])
        predicted_image_embedding = self.image_predictor(context)

        with torch.no_grad():
            target_image_embedding = self.visual_encoder(batch["target_images"])

        return {
            "text_logits": text_logits,
            "predicted_image_embedding": predicted_image_embedding,
            "target_image_embedding": target_image_embedding,
            "attention_weights": attn_weights,
        }