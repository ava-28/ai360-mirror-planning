import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

# SegFormer-B0 trained on ADE20K (150 classes). Class 27 is "mirror".
CHECKPOINT = "nvidia/segformer-b0-finetuned-ade-512-512"
ADE_MIRROR = 27


def load_zero_shot():
    model = SegformerForSemanticSegmentation.from_pretrained(CHECKPOINT)
    assert model.config.id2label[ADE_MIRROR] == "mirror"
    return model


def load_for_finetuning():
    # keep the pretrained encoder, swap the 150-class head for background/mirror
    return SegformerForSemanticSegmentation.from_pretrained(
        CHECKPOINT,
        num_labels=2,
        id2label={0: "background", 1: "mirror"},
        label2id={"background": 0, "mirror": 1},
        ignore_mismatched_sizes=True,
    )


def upsampled_logits(model, x):
    # SegFormer predicts at 1/4 resolution; upsample the logits (not probabilities)
    logits = model(pixel_values=x).logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def mirror_logit(model, x, zero_shot=False):
    """Per-pixel log-odds of 'mirror', shape (B, H, W). sigmoid of this = P(mirror)."""
    logits = upsampled_logits(model, x).float()
    if zero_shot:
        # log P(mirror) - log P(any other ADE20K class)
        others = torch.cat([logits[:, :ADE_MIRROR], logits[:, ADE_MIRROR + 1:]], dim=1)
        return logits[:, ADE_MIRROR] - torch.logsumexp(others, dim=1)
    return logits[:, 1] - logits[:, 0]
