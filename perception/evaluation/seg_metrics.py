import numpy as np


def iou_pooled(pred, masks):
    # one IoU over all pixels of the split
    return float((pred & masks).sum() / max((pred | masks).sum(), 1))


def iou_per_image(pred, masks):
    # mean IoU over images that contain a mirror
    has = masks.any(axis=(1, 2))
    inter = (pred & masks).sum(axis=(1, 2))[has]
    union = (pred | masks).sum(axis=(1, 2))[has]
    return float(np.mean(inter / union))


def precision_recall(pred, masks):
    tp = (pred & masks).sum()
    return float(tp / max(pred.sum(), 1)), float(tp / max(masks.sum(), 1))


def f_beta(pred, masks, beta2=0.3):
    # beta^2 = 0.3 is the usual choice in the mirror-segmentation papers
    tp = (pred & masks).sum()
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(masks.sum(), 1)
    return float((1 + beta2) * precision * recall / max(beta2 * precision + recall, 1e-12))


def mae(probs, masks):
    return float(np.mean(np.abs(probs - masks)))


def auroc(scores, labels):
    # Mann-Whitney form: P(score of a positive > score of a negative), ties count half
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for s in np.unique(scores):          # average ranks over ties
        tie = scores == s
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    n_pos, n_neg = labels.sum(), (~labels).sum()
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
