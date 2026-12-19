# CVA 1.04 Part 3 — an open-vocabulary detector and a promptable
# segmenter composed into one system, at teaching scale.
# Eight known classes are the only prompts. Ship and truck are held
# out entirely: no training image, no caption, no prompt — they exist
# only as validation and test objects the system has no word for.
# The rejection rule has Part 2's form (a winning-score threshold and
# a runner-up margin, both required). Its numbers are chosen on the
# validation set alone, by the cheapest-meeting-the-budget rule,
# then frozen before the single test application.

import json, math, operator
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset

CONFIG = dict(
    seed=20261215, train_per_class=1000, val_per_class=100,
    test_per_class=200, batch=128, align_epochs=30,
    lr=2e-3, embed_dim=128, text_dim=64,
    board_threshold=0.55, board_margin=0.05,
    budget_per_hundred=2, thin_band=0.01,
    sweep_thresholds=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
    sweep_margins=[0.00, 0.02, 0.05, 0.08],
)

KNOWN = ["aeroplane", "car", "bird", "cat",
         "deer", "dog", "frog", "horse"]
UNKNOWN = ["ship", "truck"]
ALL_CLASSES = KNOWN + UNKNOWN

TEMPLATES = ["a photograph of a {name}",
             "a picture of a {name}",
             "an image showing a {name}",
             "a {name} in a photograph"]

def build_vocab():
    words = set()
    for template in TEMPLATES:
        for word in template.replace("{name}", " ").split():
            words.add(word)
    for name in KNOWN:
        words.add(name)
    vocab = {"pad": 0}
    for word in sorted(words):
        vocab[word] = len(vocab)
    return vocab

VOCAB = build_vocab()
MAX_LEN = 6

def tokenize(caption):
    ids = [VOCAB[word] for word in caption.split()]
    ids = ids + [0] * (MAX_LEN - len(ids))
    return torch.tensor(ids[:MAX_LEN], dtype=torch.long)

def quota_subset(full, per_class, classes, skip, seed):
    by_class = {name: [] for name in classes}
    for index in range(len(full)):
        image, label = full[index]
        name = datasets.CIFAR10.classes[label]
        if name in by_class:
            by_class[name].append(index)
    g = torch.Generator().manual_seed(seed)
    chosen = []
    for name in classes:
        order = torch.randperm(len(by_class[name]), generator=g)
        pool = [by_class[name][int(i)] for i in order]
        chosen = chosen + pool[skip: skip + per_class]
    return Subset(full, chosen)

class CaptionedKnown(Dataset):
    def __init__(self, base):
        self.base = base
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        image, label = self.base[index]
        name = datasets.CIFAR10.classes[label]
        template = TEMPLATES[(index + label) % len(TEMPLATES)]
        return image, tokenize(template.format(name=name)), label

def make_sets(cfg):
    plain = transforms.ToTensor()
    train_full = datasets.CIFAR10(root="data", train=True,
                                  download=True, transform=plain)
    test_full = datasets.CIFAR10(root="data", train=False,
                                 download=True, transform=plain)
    train = CaptionedKnown(quota_subset(
        train_full, cfg["train_per_class"], KNOWN, 0, cfg["seed"]))
    val = quota_subset(test_full, cfg["val_per_class"],
                       ALL_CLASSES, 0, cfg["seed"] + 1)
    test = quota_subset(test_full, cfg["test_per_class"],
                        ALL_CLASSES, cfg["val_per_class"],
                        cfg["seed"] + 1)
    return train, val, test

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 256), nn.SiLU())
        self.project = nn.Linear(256, embed_dim)
    def forward(self, images):       # images: batch, 3, 32, 32
        return self.project(self.features(images))

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, text_dim, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.project = nn.Linear(text_dim, embed_dim)
    def forward(self, tokens):       # tokens: batch, 6
        mask = tokens.ne(0).float().unsqueeze(-1)
        pooled = (self.embed(tokens) * mask).sum(dim=1)
        pooled = pooled / mask.sum(dim=1).clamp(min=1.0)
        return self.project(pooled)

def five_regions(image):             # image: 3, 32, 32
    half = image.shape[1] // 2
    quads = [image[:, :half, :half], image[:, :half, half:],
             image[:, half:, :half], image[:, half:, half:]]
    regions = [image]
    for quad in quads:
        regions.append(F.interpolate(quad.unsqueeze(0),
                                     size=(32, 32)).squeeze(0))
    return torch.stack(regions)      # regions: 5, 3, 32, 32

def decide_row(scores, threshold, margin_min):
    top = scores.topk(2).values
    winner, runner = float(top[0]), float(top[1])
    margin = winner - runner
    named = operator.ge(winner, threshold) and operator.ge(
        margin, margin_min)
    return named, int(scores.argmax()), winner, margin

def check_board_rule():
    board = torch.tensor([
        [0.78, 0.15, 0.20, 0.28, 0.12],
        [0.14, 0.81, 0.10, 0.19, 0.22],
        [0.18, 0.12, 0.76, 0.25, 0.09],
        [0.62, 0.18, 0.24, 0.71, 0.33],
        [0.20, 0.26, 0.11, 0.30, 0.74],
        [0.48, 0.31, 0.22, 0.44, 0.39]])
    cfg = CONFIG
    outcomes = [decide_row(row, cfg["board_threshold"],
                           cfg["board_margin"]) for row in board]
    named = sum(1 for item in outcomes if item[0])
    refused = sum(1 for item in outcomes if not item[0])
    para_margin = round(outcomes[3][3], 2)
    assert named == 5 and refused == 1
    assert outcomes[5][0] == False and para_margin == 0.09
    return dict(board_named=named, board_refused=refused,
                paraglider_margin=para_margin)

def symmetric_loss(logits):
    labels = torch.arange(len(logits), device=logits.device)
    rows = F.cross_entropy(logits, labels)
    cols = F.cross_entropy(logits.t(), labels)
    return (rows + cols) / 2.0

def train_alignment(img_enc, txt_enc, logit_scale, loader, cfg,
                    device):
    params = list(img_enc.parameters()) + list(txt_enc.parameters())
    params = params + [logit_scale]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    for epoch in range(cfg["align_epochs"]):
        img_enc.train(); txt_enc.train()
        for images, tokens, labels in loader:
            images, tokens = images.to(device), tokens.to(device)
            img = F.normalize(img_enc(images), dim=-1)
            txt = F.normalize(txt_enc(tokens), dim=-1)
            scale = logit_scale.exp().clamp(max=100.0)
            opt.zero_grad()
            loss = symmetric_loss(scale * img.matmul(txt.t()))
            loss.backward(); opt.step()
    return img_enc, txt_enc

def prompt_directions(txt_enc, device):
    prompts = torch.stack([tokenize(TEMPLATES[0].format(name=name))
                           for name in KNOWN]).to(device)
    with torch.no_grad():
        return F.normalize(txt_enc(prompts), dim=-1)

def image_verdicts(img_enc, text_dirs, dataset, device):
    verdicts = []
    loader = DataLoader(dataset, batch_size=CONFIG["batch"])
    with torch.no_grad():
        for images, labels in loader:
            for image, label in zip(images, labels):
                regions = five_regions(image).to(device)
                feats = F.normalize(img_enc(regions), dim=-1)
                sims = feats.matmul(text_dirs.t())
                best = max(range(len(sims)),
                           key=lambda r: float(sims[r].max()))
                named, pred, winner, margin = decide_row(
                    sims[best], 0.0, 0.0)
                verdicts.append(dict(
                    label=int(label), best_region=best,
                    pred=int(pred), winner=winner, margin=margin,
                    region_image=image))
    return verdicts

def apply_rule(verdicts, threshold, margin_min):
    named_known, correct, refused_known = 0, 0, 0
    false_accepts, refused_unknown = 0, 0
    false_by_prompt = {name: 0 for name in KNOWN}
    margins = []
    for item in verdicts:
        passes = operator.ge(item["winner"], threshold) and (
            operator.ge(item["margin"], margin_min))
        truth = datasets.CIFAR10.classes[item["label"]]
        if passes:
            margins.append(item["margin"])
        if truth in KNOWN:
            if passes:
                named_known += 1
                if operator.eq(KNOWN[item["pred"]], truth):
                    correct += 1
            else:
                refused_known += 1
        else:
            if passes:
                false_accepts += 1
                false_by_prompt[KNOWN[item["pred"]]] += 1
            else:
                refused_unknown += 1
    return dict(named_known=named_known, correct=correct,
                refused_known=refused_known,
                false_accepts=false_accepts,
                refused_unknown=refused_unknown,
                false_by_prompt=false_by_prompt, margins=margins)

def sweep_rule(val_verdicts, cfg):
    val_unknown = sum(1 for item in val_verdicts
                      if datasets.CIFAR10.classes[item["label"]]
                      in UNKNOWN)
    val_budget = val_unknown * cfg["budget_per_hundred"] // 100
    rows, chosen = [], None
    for threshold in cfg["sweep_thresholds"]:
        for margin_min in cfg["sweep_margins"]:
            result = apply_rule(val_verdicts, threshold, margin_min)
            meets = operator.le(result["false_accepts"], val_budget)
            rows.append(dict(threshold=threshold, margin=margin_min,
                             refused_known=result["refused_known"],
                             false_accepts=result["false_accepts"],
                             meets_budget=meets))
            if meets and (chosen is None or operator.lt(
                    result["refused_known"], chosen["refused_known"])):
                chosen = dict(threshold=threshold, margin=margin_min,
                              refused_known=result["refused_known"],
                              false_accepts=result["false_accepts"])
    return rows, chosen, val_budget

def patch_mask(img_enc, region_image, device):
    region = region_image.unsqueeze(0).to(device)
    with torch.no_grad():
        centre = F.normalize(img_enc(region), dim=-1)
    patches = []
    for row in range(8):
        for col in range(8):
            patch = region_image[:, row * 4: row * 4 + 4,
                                 col * 4: col * 4 + 4]
            patches.append(F.interpolate(patch.unsqueeze(0),
                                         size=(32, 32)).squeeze(0))
    patches = torch.stack(patches).to(device)
    with torch.no_grad():
        feats = F.normalize(img_enc(patches), dim=-1)
        sims = feats.matmul(centre.t()).squeeze(-1)
        point_ref = feats[27].unsqueeze(0)
        point_sims = feats.matmul(point_ref.t()).squeeze(-1)
    line = float(sims.median())
    box_mask = torch.tensor([operator.ge(float(s), line)
                             for s in sims])
    point_line = float(point_sims.median())
    point_mask = torch.tensor([operator.ge(float(s), point_line)
                               for s in point_sims])
    both = int((box_mask * point_mask).sum())
    either = int(((box_mask + point_mask).clamp(max=1)).sum())
    overlap = round(both / either, 4) if either else 0.0
    area = round(float(box_mask.float().mean()), 4)
    return dict(mask_area_share=area, prompt_overlap=overlap)

def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert 5 * 8 == 40 and 2000 * 40 == 80000
    assert 400 * cfg["budget_per_hundred"] // 100 == 8
    assert 200 * cfg["budget_per_hundred"] // 100 == 4
    assert check_board_rule()["board_refused"] == 1
    train_set, val_set, test_set = make_sets(cfg)
    assert len(train_set) == 8000 and len(val_set) == 1000
    assert len(test_set) == 2000
    loader = DataLoader(train_set, batch_size=cfg["batch"],
                        shuffle=True)
    img_enc = ImageEncoder(cfg["embed_dim"]).to(device)
    txt_enc = TextEncoder(len(VOCAB), cfg["text_dim"],
                          cfg["embed_dim"]).to(device)
    logit_scale = nn.Parameter(torch.tensor(math.log(10.0),
                                            device=device))
    train_alignment(img_enc, txt_enc, logit_scale, loader, cfg,
                    device)
    print("trained: board check", check_board_rule())

if __name__ == "__main__":
    main()
