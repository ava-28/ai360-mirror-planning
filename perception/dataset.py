from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ImageNet stats, same normalisation SegFormer was pretrained with
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MirrorDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split):
        self.root = Path(data_dir)
        self.split = split
        self.ids = (self.root / "splits" / f"{split}.txt").read_text().split()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        img = np.array(Image.open(self.root / "rgb" / self.split / f"{sid}.png"), dtype=np.float32) / 255
        mask = np.array(Image.open(self.root / "masks" / self.split / f"{sid}.png")) > 127
        x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())
        y = torch.from_numpy(mask.astype(np.int64))
        return x, y


def load_masks(data_dir, split):
    root = Path(data_dir)
    ids = (root / "splits" / f"{split}.txt").read_text().split()
    masks = [np.array(Image.open(root / "masks" / split / f"{sid}.png")) > 127 for sid in ids]
    return ids, np.stack(masks)
