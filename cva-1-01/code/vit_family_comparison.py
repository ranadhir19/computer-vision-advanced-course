# CVA 1.01 Part 3 — two family members, one budget.
# GlobalViT: global attention over patches.
# WindowViT: windowed attention, shifted windows, one patch merge.
# Declared simplification: shifted layers omit the attention mask,
# so a few tokens attend across the wrapped image edges (see README).

import json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

CONFIG = dict(
    seed=20261213, train_size=10000, test_size=2000,
    patch=4, dim=64, batch=128, epochs=30,
    lr=3e-4, weight_decay=0.05, window=4,
)

def make_data(cfg):
    tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    plain = transforms.ToTensor()
    train_full = datasets.CIFAR10(root="data", train=True, download=True, transform=tf)
    test_full = datasets.CIFAR10(root="data", train=False, download=True, transform=plain)
    g = torch.Generator().manual_seed(cfg["seed"])
    train_idx = torch.randperm(len(train_full), generator=g)[: cfg["train_size"]].tolist()
    test_idx = torch.randperm(len(test_full), generator=g)[: cfg["test_size"]].tolist()
    train = Subset(train_full, train_idx)
    test = Subset(test_full, test_idx)
    return (DataLoader(train, batch_size=cfg["batch"], shuffle=True),
            DataLoader(test, batch_size=cfg["batch"]))

class PatchEmbed(nn.Module):
    def __init__(self, patch, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
    def forward(self, x):                 # x: batch, 3, 32, 32
        x = self.proj(x)                  # batch, dim, 8, 8
        return x.flatten(2).transpose(1, 2)   # batch, 64 tokens, dim

class Attention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.scale = 1.0 / math.sqrt(dim)
    def forward(self, x):
        n = x.shape[1]
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        assert scores.shape[-1] == n      # one entry per ordered token pair
        return self.out(scores.softmax(dim=-1) @ v)

class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class GlobalViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["dim"]
        self.embed = PatchEmbed(cfg["patch"], d)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.blocks = nn.Sequential(*[Block(d) for _ in range(6)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 10)
    def forward(self, x):
        x = self.embed(x) + self.pos
        x = self.blocks(x)
        return self.head(self.norm(x).mean(dim=1))

def window_partition(x, w):               # x: batch, 8, 8, dim
    b, h, wd, d = x.shape
    x = x.view(b, h // w, w, wd // w, w, d).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b * (h // w) * (wd // w), w * w, d)

def window_reverse(windows, w, h, wd):    # inverse of window_partition
    nb = (h // w) * (wd // w)
    b = windows.shape[0] // nb
    d = windows.shape[-1]
    x = windows.view(b, h // w, wd // w, w, w, d).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h, wd, d)

class WindowBlock(nn.Module):
    def __init__(self, dim, window, shift):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))
    def forward(self, x):                 # x: batch, 64 tokens, dim
        b, n, d = x.shape
        side = int(math.sqrt(n))
        grid = x.view(b, side, side, d)
        if self.shift:
            grid = torch.roll(grid, shifts=(-self.shift, -self.shift), dims=(1, 2))
        wins = window_partition(self.norm1(grid), self.window)
        wins = self.attn(wins)
        grid2 = window_reverse(wins, self.window, side, side)
        if self.shift:
            grid2 = torch.roll(grid2, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x + grid2.reshape(b, n, d)
        return x + self.mlp(self.norm2(x))

class PatchMerge(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim * 4, dim * 2)
    def forward(self, x):                 # x: batch, 64 tokens, dim
        b, n, d = x.shape
        side = int(math.sqrt(n))
        g = x.view(b, side // 2, 2, side // 2, 2, d)
        g = g.permute(0, 1, 3, 2, 4, 5).reshape(b, (side // 2) ** 2, 4 * d)
        return self.proj(g)               # batch, 16 tokens, 2 * dim

class WindowViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, w = cfg["dim"], cfg["window"]
        self.embed = PatchEmbed(cfg["patch"], d)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.stage1 = nn.Sequential(
            WindowBlock(d, w, 0), WindowBlock(d, w, w // 2),
            WindowBlock(d, w, 0), WindowBlock(d, w, w // 2))
        self.merge = PatchMerge(d)
        self.pos2 = nn.Parameter(torch.zeros(1, 16, d * 2))
        self.stage2 = nn.Sequential(Block(d * 2), Block(d * 2))
        self.norm = nn.LayerNorm(d * 2)
        self.head = nn.Linear(d * 2, 10)
    def forward(self, x):
        x = self.embed(x) + self.pos
        x = self.stage1(x)
        x = self.merge(x) + self.pos2
        x = self.stage2(x)
        return self.head(self.norm(x).mean(dim=1))

def train_one(name, model, train_loader, test_loader, cfg, device):
    torch.manual_seed(cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    model.to(device)
    epoch_times = []
    for epoch in range(cfg["epochs"]):
        model.train()
        start = time.time()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            opt.step()
        epoch_times.append(time.time() - start)
        sched.step()
    model.eval()
    correct = 0
    failures = []
    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(dim=1)
            correct += (pred == labels).sum().item()
            for j in range(labels.shape[0]):
                if pred[j] != labels[j]:
                    failures.append(dict(batch=i, row=j,
                                         true=int(labels[j]), pred=int(pred[j])))
    total = len(test_loader.dataset)
    result = dict(model=name,
                  params=sum(p.numel() for p in model.parameters()),
                  accuracy=round(100.0 * correct / total, 2),
                  sec_per_epoch=round(sum(epoch_times) / len(epoch_times), 2),
                  total_seconds=round(sum(epoch_times), 1),
                  failures=failures[:200])
    with open(f"results_{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result

def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = make_data(cfg)
    rows = []
    for name, model in [("global", GlobalViT(cfg)), ("windowed", WindowViT(cfg))]:
        rows.append(train_one(name, model, train_loader, test_loader, cfg, device))
    for r in rows:
        print(r["model"], "params", r["params"], "accuracy", r["accuracy"],
              "sec/epoch", r["sec_per_epoch"], "total", r["total_seconds"])

if __name__ == "__main__":
    main()
