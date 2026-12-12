"""
train.py — loss functions, training loop, validation loop, and test-set evaluation
for the baseline model.
"""

import os
import time
import torch
import torch.nn.functional as F
import numpy as np
from tqdm.auto import tqdm
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def compute_losses(output, batch, pad_idx, lambda_img=1.0):
    target_tokens = batch["target_text_ids"][:, 1:]
    text_logits = output["text_logits"]

    text_loss = F.cross_entropy(
        text_logits.reshape(-1, text_logits.size(-1)),
        target_tokens.reshape(-1),
        ignore_index=pad_idx,
    )

    pred_emb = output["predicted_image_embedding"]
    target_emb = output["target_image_embedding"]
    cos_sim = F.cosine_similarity(pred_emb, target_emb, dim=-1)
    image_loss = (1 - cos_sim).mean()

    total_loss = text_loss + lambda_img * image_loss
    return {"total_loss": total_loss, "text_loss": text_loss, "image_loss": image_loss}


def move_batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, device, pad_idx, lambda_img=1.0):
    model.train()
    total = {"total_loss": 0.0, "text_loss": 0.0, "image_loss": 0.0}
    n_batches = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        output = model(batch)
        losses = compute_losses(output, batch, pad_idx, lambda_img)
        losses["total_loss"].backward()
        optimizer.step()

        for k in total:
            total[k] += losses[k].item()
        n_batches += 1
        pbar.set_postfix(loss=f"{losses['total_loss'].item():.3f}")

    return {k: v / n_batches for k, v in total.items()}


@torch.no_grad()
def evaluate(model, loader, device, pad_idx, lambda_img=1.0):
    model.eval()
    total = {"total_loss": 0.0, "text_loss": 0.0, "image_loss": 0.0}
    n_batches = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        output = model(batch)
        losses = compute_losses(output, batch, pad_idx, lambda_img)
        for k in total:
            total[k] += losses[k].item()
        n_batches += 1

    return {k: v / n_batches for k, v in total.items()}


def run_training(model, train_loader, val_loader, device, pad_idx,
                  num_epochs=10, lr=1e-3, lambda_img=1.0,
                  checkpoint_dir=None, checkpoint_name="model.pt"):
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)

    history = {"train": [], "val": []}
    best_val_loss = float("inf")
    epoch_times = []

    for epoch in range(1, num_epochs + 1):
        start = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, pad_idx, lambda_img)
        val_metrics = evaluate(model, val_loader, device, pad_idx, lambda_img)
        elapsed = time.time() - start
        epoch_times.append(elapsed)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        eta_seconds = avg_epoch_time * (num_epochs - epoch)
        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        print(
            f"Epoch {epoch:02d}/{num_epochs} ({elapsed:.1f}s, ETA {eta_str}) | "
            f"train_loss={train_metrics['total_loss']:.4f} "
            f"(text={train_metrics['text_loss']:.4f}, img={train_metrics['image_loss']:.4f}) | "
            f"val_loss={val_metrics['total_loss']:.4f} "
            f"(text={val_metrics['text_loss']:.4f}, img={val_metrics['image_loss']:.4f})"
        )

        if checkpoint_dir is not None and val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, checkpoint_name))
            print(f"  -> saved new best checkpoint (val_loss={best_val_loss:.4f})")

    return history


# ---------------------------------------------------------------------------
# Test-set evaluation: BLEU-4, perplexity, image retrieval accuracy
# ---------------------------------------------------------------------------

def ids_to_tokens(ids, inv_vocab, eos_idx, pad_idx):
    tokens = []
    for i in ids:
        i = int(i)
        if i == eos_idx or i == pad_idx:
            break
        tokens.append(inv_vocab.get(i, "<unk>"))
    return tokens


@torch.no_grad()
def evaluate_test_set(model, test_loader, device, vocab, pad_idx, max_len=128):
    model.eval()
    inv_vocab = {v: k for k, v in vocab.items()}
    sos_idx, eos_idx = vocab["<sos>"], vocab["<eos>"]
    smoothie = SmoothingFunction().method4

    total_text_loss, n_batches = 0.0, 0
    bleu_scores = []
    all_pred_embeds, all_target_embeds = [], []

    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch)

        target_tokens = batch["target_text_ids"][:, 1:]
        text_loss = F.cross_entropy(
            output["text_logits"].reshape(-1, output["text_logits"].size(-1)),
            target_tokens.reshape(-1),
            ignore_index=pad_idx,
        )
        total_text_loss += text_loss.item()
        n_batches += 1

        visual_feats = model.visual_encoder(batch["input_images"])
        text_feats = model.text_encoder(batch["input_text_ids"])
        fused = model.fusion(visual_feats, text_feats)
        seq_outputs, last_hidden = model.sequence_model(fused, batch["input_mask"])
        context, _ = model.attention(last_hidden, seq_outputs, batch["input_mask"])
        generated_ids = model.text_decoder.generate(context, sos_idx, eos_idx, max_len, pad_idx)

        for i in range(generated_ids.size(0)):
            hyp = ids_to_tokens(generated_ids[i], inv_vocab, eos_idx, pad_idx) or ["<empty>"]
            ref = ids_to_tokens(batch["target_text_ids"][i, 1:], inv_vocab, eos_idx, pad_idx)
            bleu_scores.append(
                sentence_bleu([ref], hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
            )

        all_pred_embeds.append(output["predicted_image_embedding"].cpu())
        all_target_embeds.append(output["target_image_embedding"].cpu())

    perplexity = float(np.exp(total_text_loss / n_batches))
    bleu4 = float(np.mean(bleu_scores))

    pred_embeds = torch.cat(all_pred_embeds, dim=0)
    target_embeds = torch.cat(all_target_embeds, dim=0)
    sim_matrix = F.normalize(pred_embeds, dim=-1) @ F.normalize(target_embeds, dim=-1).T
    retrieved = sim_matrix.argmax(dim=-1)
    retrieval_acc = (retrieved == torch.arange(len(retrieved))).float().mean().item()

    return {"perplexity": perplexity, "bleu4": bleu4, "image_retrieval_accuracy": retrieval_acc}

def contrastive_image_loss(pred_emb, target_emb, temperature=0.07):
    """In-batch InfoNCE: pushes predicted embeddings for different targets apart."""
    pred_norm = F.normalize(pred_emb, dim=-1)
    target_norm = F.normalize(target_emb, dim=-1)
    logits = pred_norm @ target_norm.T / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


def compute_losses_improved(output, batch, pad_idx, lambda_img=1.0, lambda_contrast=1.0):
    target_tokens = batch["target_text_ids"][:, 1:]
    text_logits = output["text_logits"]

    text_loss = F.cross_entropy(
        text_logits.reshape(-1, text_logits.size(-1)),
        target_tokens.reshape(-1),
        ignore_index=pad_idx,
    )

    pred_emb = output["predicted_image_embedding"]
    target_emb = output["target_image_embedding"]
    cos_sim = F.cosine_similarity(pred_emb, target_emb, dim=-1)
    image_loss = (1 - cos_sim).mean()
    contrast_loss = contrastive_image_loss(pred_emb, target_emb)

    total_loss = text_loss + lambda_img * image_loss + lambda_contrast * contrast_loss
    return {
        "total_loss": total_loss,
        "text_loss": text_loss,
        "image_loss": image_loss,
        "contrast_loss": contrast_loss,
    }


def train_one_epoch_improved(model, loader, optimizer, device, pad_idx, lambda_img=1.0, lambda_contrast=1.0):
    model.train()
    total = {"total_loss": 0.0, "text_loss": 0.0, "image_loss": 0.0, "contrast_loss": 0.0}
    n_batches = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        output = model(batch)
        losses = compute_losses_improved(output, batch, pad_idx, lambda_img, lambda_contrast)
        losses["total_loss"].backward()
        optimizer.step()

        for k in total:
            total[k] += losses[k].item()
        n_batches += 1
        pbar.set_postfix(loss=f"{losses['total_loss'].item():.3f}")

    return {k: v / n_batches for k, v in total.items()}


@torch.no_grad()
def evaluate_improved(model, loader, device, pad_idx, lambda_img=1.0, lambda_contrast=1.0):
    model.eval()
    total = {"total_loss": 0.0, "text_loss": 0.0, "image_loss": 0.0, "contrast_loss": 0.0}
    n_batches = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        output = model(batch)
        losses = compute_losses_improved(output, batch, pad_idx, lambda_img, lambda_contrast)
        for k in total:
            total[k] += losses[k].item()
        n_batches += 1

    return {k: v / n_batches for k, v in total.items()}


def run_training_improved(model, train_loader, val_loader, device, pad_idx,
                           num_epochs=10, lr=1e-3, lambda_img=1.0, lambda_contrast=1.0,
                           checkpoint_dir=None, checkpoint_name="model.pt"):
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr)

    history = {"train": [], "val": []}
    best_val_loss = float("inf")
    epoch_times = []

    for epoch in range(1, num_epochs + 1):
        start = time.time()
        train_metrics = train_one_epoch_improved(model, train_loader, optimizer, device, pad_idx, lambda_img, lambda_contrast)
        val_metrics = evaluate_improved(model, val_loader, device, pad_idx, lambda_img, lambda_contrast)
        elapsed = time.time() - start
        epoch_times.append(elapsed)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        eta_seconds = avg_epoch_time * (num_epochs - epoch)
        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        print(
            f"Epoch {epoch:02d}/{num_epochs} ({elapsed:.1f}s, ETA {eta_str}) | "
            f"train_loss={train_metrics['total_loss']:.4f} "
            f"(text={train_metrics['text_loss']:.4f}, img={train_metrics['image_loss']:.4f}, contrast={train_metrics['contrast_loss']:.4f}) | "
            f"val_loss={val_metrics['total_loss']:.4f} "
            f"(text={val_metrics['text_loss']:.4f}, img={val_metrics['image_loss']:.4f}, contrast={val_metrics['contrast_loss']:.4f})"
        )

        if checkpoint_dir is not None and val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            os.makedirs(checkpoint_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, checkpoint_name))
            print(f"  -> saved new best checkpoint (val_loss={best_val_loss:.4f})")

    return history
