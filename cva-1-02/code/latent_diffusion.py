# CVA 1.02 Part 3 — a latent diffusion model at teaching scale.
# Stage 1: a small autoencoder, trained on reconstruction, then frozen.
# Stage 2: a denoiser trained in the 256-value latent space.
# Guidance: classifier-free, swept at weights 0, 2, 4, 8.
# Audits: variety, classifier agreement (a named proxy), memorisation.

import json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

CONFIG = dict(
    seed=20261214, train_size=10000, test_size=2000,
    batch=128, ae_epochs=15, diff_epochs=40, steps=200,
    lr=2e-4, weight_decay=0.0, drop_rate=0.10,
    weights=[0.0, 2.0, 4.0, 8.0], samples_per_class=20,
)

CLASSES = ["aeroplane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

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
    train = Subset(train_full, train_idx)
    test = Subset(test_full, test_idx)
    return (DataLoader(train, batch_size=cfg["batch"], shuffle=True),
            DataLoader(test, batch_size=cfg["batch"]),
            train, test)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 4, 3, padding=1))
    def forward(self, x):            # x: batch, 3, 32, 32
        return self.net(x)           # batch, 4, 8, 8

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 64, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid())
    def forward(self, z):            # z: batch, 4, 8, 8
        return self.net(z)           # batch, 3, 32, 32

def train_autoencoder(enc, dec, loader, cfg, device):
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()),
                            lr=cfg["lr"])
    for epoch in range(cfg["ae_epochs"]):
        enc.train(); dec.train()
        for images, labels in loader:
            images = images.to(device)
            opt.zero_grad()
            loss = F.mse_loss(dec(enc(images)), images)
            loss.backward(); opt.step()
    return enc, dec

def make_schedule(steps, device):
    betas = torch.linspace(1e-4, 0.02, steps, device=device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars

def q_sample(z0, t, alpha_bars, noise):
    ab = alpha_bars[t].view(-1, 1, 1, 1)
    return ab.sqrt() * z0 + (1.0 - ab).sqrt() * noise

class Denoiser(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.time_embed = nn.Embedding(200, 64)
        self.class_embed = nn.Embedding(num_classes + 1, 64)
        self.in_conv = nn.Conv2d(4, 64, 3, padding=1)
        self.mid = nn.Sequential(
            nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1),
            nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1))
        self.out_conv = nn.Conv2d(64, 4, 3, padding=1)
    def forward(self, z, t, labels):
        h = self.in_conv(z)
        add = self.time_embed(t) + self.class_embed(labels)
        h = h + add.view(-1, 64, 1, 1)
        return self.out_conv(self.mid(h))

def train_denoiser(model, enc, loader, sched, cfg, device):
    betas, alphas, alpha_bars = sched
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    null_label = 10
    for epoch in range(cfg["diff_epochs"]):
        model.train()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                z0 = enc(images)
            t = torch.randint(0, cfg["steps"], (len(labels),), device=device)
            noise = torch.randn_like(z0)
            drop = torch.bernoulli(
                torch.full_like(labels, cfg["drop_rate"], dtype=torch.float))
            use = torch.where(drop.bool(),
                              torch.full_like(labels, null_label), labels)
            pred = model(q_sample(z0, t, alpha_bars, noise), t, use)
            opt.zero_grad()
            loss = F.mse_loss(pred, noise)
            loss.backward(); opt.step()
    return model

def guided_prediction(model, z, t, labels, weight):
    t_all = torch.full((len(labels),), t, device=z.device, dtype=torch.long)
    cond = model(z, t_all, labels)
    uncond = model(z, t_all, torch.full_like(labels, 10))
    return uncond + weight * (cond - uncond)

def sample(model, dec, sched, labels, weight, cfg, device):
    betas, alphas, alpha_bars = sched
    torch.manual_seed(cfg["seed"])
    z = torch.randn(len(labels), 4, 8, 8, device=device)
    labels = labels.to(device)
    start = time.time()
    for t in reversed(range(cfg["steps"])):
        with torch.no_grad():
            pred = guided_prediction(model, z, t, labels, weight)
        ab = alpha_bars[t]
        coef = betas[t] / (1.0 - ab).sqrt()
        mean = (z - coef * pred) / alphas[t].sqrt()
        if t == 0:
            z = mean
        else:
            z = mean + betas[t].sqrt() * torch.randn_like(z)
    with torch.no_grad():
        images = dec(z)
    return images.cpu(), round(time.time() - start, 1)

class AuditClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 8 * 8, 10))
    def forward(self, x):
        return self.net(x)

def pairwise_variety(images):
    flat = images.flatten(1).float()
    dists = torch.cdist(flat, flat)
    n = len(flat)
    return round(float(dists.sum() / (n * (n - 1))), 4)

def nearest_neighbour_distances(images, reference):
    flat = images.flatten(1).float()
    ref = reference.flatten(1).float()
    dists = torch.cdist(flat, ref)
    return dists.min(dim=1).values

def audit(samples, labels, classifier, train_images, test_images, device):
    with torch.no_grad():
        pred = classifier(samples.to(device)).argmax(dim=1).cpu()
    agreement = round(float((pred == labels).float().mean()) * 100.0, 2)
    sample_nn = nearest_neighbour_distances(samples, train_images)
    test_nn = nearest_neighbour_distances(test_images, train_images)
    floor = float(test_nn.min())
    suspects = int(sample_nn.lt(floor).sum())
    return dict(agreement_pct=agreement,
                variety=pairwise_variety(samples),
                nn_mean=round(float(sample_nn.mean()), 4),
                nn_min=round(float(sample_nn.min()), 4),
                test_nn_min=round(floor, 4),
                memorisation_suspects=suspects)

def check_board_formula():
    uncond, cond, weight = 0.20, 0.60, 2.0
    guided = uncond + weight * (cond - uncond)
    assert math.isclose(guided, 1.00, abs_tol=1e-9)
    return guided

def main():
    cfg = CONFIG
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert 32 * 32 * 3 == 3072 and 4 * 8 * 8 == 256 and 3072 // 256 == 12
    check_board_formula()
    train_loader, test_loader, train_set, test_set = make_data(cfg)
    enc, dec = Encoder().to(device), Decoder().to(device)
    train_autoencoder(enc, dec, train_loader, cfg, device)
    for p in enc.parameters():
        p.requires_grad = False
    sched = make_schedule(cfg["steps"], device)
    model = Denoiser().to(device)
    train_denoiser(model, enc, train_loader, sched, cfg, device)
    print("trained: latent 256 values, steps", cfg["steps"],
          "weights", cfg["weights"])

if __name__ == "__main__":
    main()
