import re
import random
import numpy as np
from datasets import load_dataset


def load_full_dataset(dataset_name):
    return load_dataset(dataset_name, split="train")


def filter_by_frame_count(dataset, min_frames, max_frames):
    frame_counts = np.array(dataset["frame_count"])
    indices = [i for i, fc in enumerate(frame_counts) if min_frames <= fc <= max_frames]
    return indices, frame_counts


def sample_subset(dataset, indices, target_samples, seed):
    random.seed(seed)
    sampled_indices = random.sample(indices, target_samples)
    sampled_indices.sort()
    return dataset.select(sampled_indices)


def split_dataset(dataset, train_ratio, val_ratio, seed):
    random.seed(seed)
    n = len(dataset)
    idx = list(range(n))
    random.shuffle(idx)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    train_idx = idx[:train_end]
    val_idx = idx[train_end:val_end]
    test_idx = idx[val_end:]
    return dataset.select(train_idx), dataset.select(val_idx), dataset.select(test_idx)


def parse_story_text(story_text, frame_count):
    frame_blocks = re.findall(r"<gdi image(\d+)>(.*?)</gdi>", story_text, re.DOTALL)
    frame_dict = {}
    for frame_num_str, block_text in frame_blocks:
        frame_num = int(frame_num_str)
        clean_text = re.sub(r"<gd[oa]\s+[^>]*>", "", block_text)
        clean_text = re.sub(r"<gdl\s+[^>]*>", "", clean_text)
        clean_text = re.sub(r"</gd[oal]>", "", clean_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        frame_dict[frame_num] = clean_text
    ordered_texts = [frame_dict.get(i, "") for i in range(1, frame_count + 1)]
    return ordered_texts


def build_story_sequence(example):
    texts = parse_story_text(example["story"], example["frame_count"])
    images = example["images"]
    return images, texts


from collections import Counter


def build_vocabulary(all_texts, min_freq=2):
    counter = Counter()
    for text in all_texts:
        counter.update(text.lower().split())

    vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)

    return vocab


def tokenize_text(text, vocab, max_len):
    tokens = text.lower().split()
    ids = [vocab.get(tok, vocab["<unk>"]) for tok in tokens]
    ids = [vocab["<sos>"]] + ids + [vocab["<eos>"]]
    if len(ids) < max_len:
        ids = ids + [vocab["<pad>"]] * (max_len - len(ids))
    else:
        ids = ids[:max_len - 1] + [vocab["<eos>"]]
    return ids


import torch
from torch.utils.data import Dataset
from torchvision import transforms


def get_image_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


class StorySequenceDataset(Dataset):
    """
    Each sample = a prefix of a story: first `step` (image, text) pairs as
    context, the (step+1)-th image + text as the target. Every valid step
    (1 .. frame_count-1) of every story becomes one training example.
    """

    def __init__(self, hf_dataset, vocab, max_text_len, image_size=224):
        self.dataset = hf_dataset
        self.vocab = vocab
        self.max_text_len = max_text_len
        self.image_transform = get_image_transform(image_size)

        self.index = []  # (story_idx, step)
        for story_idx in range(len(hf_dataset)):
            frame_count = hf_dataset[story_idx]["frame_count"]
            for step in range(1, frame_count):
                self.index.append((story_idx, step))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        story_idx, step = self.index[idx]
        example = self.dataset[story_idx]
        images, texts = build_story_sequence(example)

        input_images = torch.stack(
            [self.image_transform(images[i].convert("RGB")) for i in range(step)]
        )
        input_text_ids = torch.tensor(
            [tokenize_text(texts[i], self.vocab, self.max_text_len) for i in range(step)],
            dtype=torch.long,
        )

        target_image = self.image_transform(images[step].convert("RGB"))
        target_text_ids = torch.tensor(
            tokenize_text(texts[step], self.vocab, self.max_text_len), dtype=torch.long
        )

        return {
            "input_images": input_images,        # (step, C, H, W)
            "input_text_ids": input_text_ids,    # (step, max_text_len)
            "target_image": target_image,        # (C, H, W)
            "target_text_ids": target_text_ids,  # (max_text_len,)
            "step": step,
        }


def collate_story_batch(batch):
    max_step = max(item["step"] for item in batch)
    B = len(batch)
    C, H, W = batch[0]["input_images"].shape[1:]
    max_text_len = batch[0]["input_text_ids"].shape[1]

    input_images = torch.zeros(B, max_step, C, H, W)
    input_text_ids = torch.zeros(B, max_step, max_text_len, dtype=torch.long)
    input_mask = torch.zeros(B, max_step, dtype=torch.bool)  # True = real step
    target_images = torch.zeros(B, C, H, W)
    target_text_ids = torch.zeros(B, max_text_len, dtype=torch.long)

    for i, item in enumerate(batch):
        s = item["step"]
        input_images[i, :s] = item["input_images"]
        input_text_ids[i, :s] = item["input_text_ids"]
        input_mask[i, :s] = True
        target_images[i] = item["target_image"]
        target_text_ids[i] = item["target_text_ids"]

    return {
        "input_images": input_images,
        "input_text_ids": input_text_ids,
        "input_mask": input_mask,
        "target_images": target_images,
        "target_text_ids": target_text_ids,
    }
