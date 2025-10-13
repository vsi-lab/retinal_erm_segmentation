# training/evaluate.py
import torch
import torch.nn.functional as F

@torch.no_grad()
def dice_score(logits, targets, num_classes=2):
    """
    Multi-class mean Dice. logits: (B,C,H,W), targets: (B,H,W)
    """
    probs = F.softmax(logits, dim=1)
    preds = torch.argmax(probs, dim=1)

    dices = []
    for c in range(1, num_classes):  # skip background
        pred_c = (preds == c).float()

        # TODO : fix float
        true_c = (targets == c).float()
        inter = (pred_c * true_c).sum()
        denom = pred_c.sum() + true_c.sum() + 1e-6
        dices.append((2*inter/denom).item())
    return sum(dices)/len(dices) if dices else 0.0
