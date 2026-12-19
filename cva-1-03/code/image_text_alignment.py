# CVA 1.03 Part 3 — a small image-text alignment model at teaching scale.
# Two encoders, one shared 128-direction space, symmetric contrastive loss.
# Captions are synthetic, built from class names by four fixed templates:
# declared on screen — alignment training uses those paired captions, so
# zero-shot here means no classifier trained on the target labels.
# Measurements: zero-shot accuracy, a supervised linear probe at two
# label budgets, retrieval recall, a prompt-wording audit, margin audit.

import json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, Subset

CONFIG = dict(
    seed=20261214, train_size=10000, test_size=2000,
    batch=128, align_epochs=30, probe_epochs=100,
    lr=2e-3, probe_lr=1e-2, embed_dim=128, text_dim=64,
    init_logit_scale=math.log(10.0), thin_margin=0.02,
    budgets=[10, 100],
)

CLASSES = ["aeroplane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

TEMPLATES = ["a photograph of a {name}",
             "a picture of a {name}",
             "an image showing a {name}",
             "a {name} in a photograph"]

def build_vocab():
    words = set()
    for template in TEMPLATES:
        for word in template.replace("{name}", " ").split():
            words.add(word)
    for name in CLASSES:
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

class CaptionedData(Dataset):
    def __init__(self, base):
        self.base = base
    def __len__(self):
        return len(self.base)
    def __getitem__(self, index):
        image, label = self.base[index]
        template = TEMPLATES[(index + label) % len(TEMPLATES)]
        caption = template.format(name=CLASSES[label])
        return image, tokenize(caption), label

def make_data(cfg):
    plain = transforms.ToTensor()
    train_full = datasets.CIFAR10(root="data", train=True,
                                  download=True, transform=plain)
    test_full = datasets.CIFAR10(root="data", train=False,
                                 download=True, transform=plain)
    g = torch.Generator().manual_seed(cfg["seed"])
    train_idx = torch.randperm(len(train_full), generator=g)
    train_idx = train_idx[: cfg["train_size"]].tolist()
    test_idx = torch.randperm(len(test_full), generator=g)
    test_idx = test_idx[: cfg["test_size"]].tolist()
    train = CaptionedData(Subset(train_full, train_idx))
    test = CaptionedData(Subset(test_full, test_idx))
    return (DataLoader(train, batch_size=cfg["batch"], shuffle=True),
            DataLoader(test, batch_size=cfg["batch"]),
            train, test)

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

def symmetric_loss(logits):
    labels = torch.arange(len(logits), device=logits.device)
    rows = F.cross_entropy(logits, labels)
    cols = F.cross_entropy(logits.t(), labels)
    return (rows + cols) / 2.0

def pair_logits(images, texts, logit_scale):
    img = F.normalize(images, dim=-1)
    txt = F.normalize(texts, dim=-1)
    scale = logit_scale.exp().clamp(max=100.0)
    return scale * img.matmul(txt.t())

def train_alignment(img_enc, txt_enc, logit_scale, loader, cfg, device):
    params = list(img_enc.parameters()) + list(txt_enc.parameters())
    params = params + [logit_scale]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    for epoch in range(cfg["align_epochs"]):
        img_enc.train(); txt_enc.train()
        for images, tokens, labels in loader:
            images, tokens = images.to(device), tokens.to(device)
            logits = pair_logits(img_enc(images), txt_enc(tokens),
                                 logit_scale)
            opt.zero_grad()
            loss = symmetric_loss(logits)
            loss.backward(); opt.step()
    return img_enc, txt_enc

def encode_all(img_enc, txt_enc, loader, device):
    img_out, txt_out, lab_out = [], [], []
    with torch.no_grad():
        for images, tokens, labels in loader:
            img_out.append(img_enc(images.to(device)).cpu())
            txt_out.append(txt_enc(tokens.to(device)).cpu())
            lab_out.append(labels)
    return (torch.cat(img_out), torch.cat(txt_out), torch.cat(lab_out))

def zero_shot(img_enc, txt_enc, test_loader, device, template):
    prompts = torch.stack([tokenize(template.format(name=name))
                           for name in CLASSES]).to(device)
    correct, margins, total = 0, [], 0
    with torch.no_grad():
        text_dirs = F.normalize(txt_enc(prompts), dim=-1)
        for images, tokens, labels in test_loader:
            img = F.normalize(img_enc(images.to(device)), dim=-1)
            sims = img.matmul(text_dirs.t())
            top = sims.topk(2, dim=1).values
            margins.append(top[:, 0] - top[:, 1])
            correct += int(sims.argmax(dim=1).cpu().eq(labels).sum())
            total += len(labels)
    margins = torch.cat(margins)
    thin = int(margins.lt(CONFIG["thin_margin"]).sum())
    return dict(accuracy_pct=round(100.0 * correct / total, 2),
                mean_margin=round(float(margins.mean()), 4),
                thin_share_pct=round(100.0 * thin / total, 2))

def retrieval(img_feats, txt_feats):
    img = F.normalize(img_feats, dim=-1)
    txt = F.normalize(txt_feats, dim=-1)
    sims = img.matmul(txt.t())
    truth = torch.arange(len(img))
    def recall(matrix):
        top = matrix.topk(5, dim=1).indices
        at1 = top[:, 0].eq(truth).float().mean()
        at5 = top.eq(truth.unsqueeze(1)).any(dim=1).float().mean()
        return round(100.0 * float(at1), 2), round(100.0 * float(at5), 2)
    i2t = recall(sims)
    t2i = recall(sims.t())
    return dict(image_to_text_r1=i2t[0], image_to_text_r5=i2t[1],
                text_to_image_r1=t2i[0], text_to_image_r5=t2i[1])

def select_budget(train_set, per_class):
    by_class = {name: [] for name in range(len(CLASSES))}
    for index in range(len(train_set)):
        image, tokens, label = train_set[index]
        by_class[int(label)].append(index)
    chosen = []
    for name in range(len(CLASSES)):
        chosen = chosen + by_class[name][:per_class]
    return chosen

def train_probe(img_enc, train_set, test_feats, test_labels,
                per_class, cfg, device):
    chosen = select_budget(train_set, per_class)
    feats, labels = [], []
    with torch.no_grad():
        for index in chosen:
            image, tokens, label = train_set[index]
            feats.append(img_enc(image.unsqueeze(0).to(device)).cpu())
            labels.append(label)
    feats = torch.cat(feats).to(device)
    labels = torch.tensor(labels, device=device)
    probe = nn.Linear(cfg["embed_dim"], len(CLASSES)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg["probe_lr"])
    for epoch in range(cfg["probe_epochs"]):
        opt.zero_grad()
        loss = F.cross_entropy(probe(feats), labels)
        loss.backward(); opt.step()
    with torch.no_grad():
        pred = probe(test_feats.to(device)).argmax(dim=1).cpu()
    acc = float(pred.eq(test_labels).float().mean())
    return dict(labels_used=len(chosen),
                accuracy_pct=round(100.0 * acc, 2))

def check_board_loss():
    sim = torch.tensor([[0.80, 0.20, 0.10, 0.00],
                        [0.15, 0.75, 0.25, 0.05],
                        [0.05, 0.20, 0.70, 0.30],
                        [0.00, 0.10, 0.35, 0.65]])
    loss = float(symmetric_loss(2.0 * sim))
    assert math.isclose(loss, 0.678, abs_tol=0.002)
    return round(loss, 3)

def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert 32 * 32 * 3 == 3072 and 128 * 128 == 16384
    assert len(VOCAB) == 19 and check_board_loss() == 0.678
    train_loader, test_loader, train_set, test_set = make_data(cfg)
    img_enc = ImageEncoder(cfg["embed_dim"]).to(device)
    txt_enc = TextEncoder(len(VOCAB), cfg["text_dim"],
                          cfg["embed_dim"]).to(device)
    logit_scale = nn.Parameter(torch.tensor(cfg["init_logit_scale"],
                                            device=device))
    train_alignment(img_enc, txt_enc, logit_scale,
                    train_loader, cfg, device)
    print("trained: shared space", cfg["embed_dim"],
          "board loss check", check_board_loss())

if __name__ == "__main__":
    main()
