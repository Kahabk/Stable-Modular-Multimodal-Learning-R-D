import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# =====================================================
# Device
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# Sobel transform (FIXED)
# =====================================================

def apply_sobel(x):
    # x: [1, H, W]
    x = x.unsqueeze(0)  # [1,1,H,W]

    sobel_x = torch.tensor(
        [[[-1, 0, 1],
          [-2, 0, 2],
          [-1, 0, 1]]],
        dtype=torch.float32,
        device=x.device
    ).unsqueeze(0)

    sobel_y = torch.tensor(
        [[[-1, -2, -1],
          [ 0,  0,  0],
          [ 1,  2,  1]]],
        dtype=torch.float32,
        device=x.device
    ).unsqueeze(0)

    gx = F.conv2d(x, sobel_x, padding=1)
    gy = F.conv2d(x, sobel_y, padding=1)

    edge = torch.sqrt(gx ** 2 + gy ** 2)
    edge = edge.squeeze(0)  # [1,H,W]

    return edge.repeat(3, 1, 1)  # [3,H,W]

# =====================================================
# Data transforms
# =====================================================

rgb = transforms.Compose([
    transforms.ToTensor()
])

gray = transforms.Compose([
    transforms.Grayscale(3),
    transforms.ToTensor()
])

sobel = transforms.Compose([
    transforms.Grayscale(1),
    transforms.ToTensor(),
    transforms.Lambda(apply_sobel)
])

def get_loader(transform):
    return DataLoader(
        datasets.CIFAR10("./data", train=True, download=True, transform=transform),
        batch_size=128,
        shuffle=True
    )

# =====================================================
# Architecture
# =====================================================

class Encoder(nn.Module):
    def __init__(self, in_ch=3, latent_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, latent_ch, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x).unsqueeze(2)  # [B,C,1,H,W]

class Cube(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.update = nn.Conv3d(ch, ch, 3, padding=1)
        self.alpha = 0.1  # 🔴 stability coefficient

    def forward(self, Z, Zs):
        return Z + self.alpha * self.update(Zs)


class Decoder(nn.Module):
    def __init__(self, latent_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1)
        )

    def forward(self, Z):
        return self.net(Z.mean(dim=2))

# =====================================================
# Utils
# =====================================================

def freeze(m):
    for p in m.parameters():
        p.requires_grad = False

# =====================================================
# Training
# =====================================================

def train(enc, cube, dec, loader, steps=800):
    opt = torch.optim.Adam(
        list(enc.parameters()) +
        list(cube.parameters()) +
        list(dec.parameters()), lr=1e-3
    )

    enc.train(); cube.train(); dec.train()
    Z = None

    for i, (x, _) in enumerate(loader):
        if i >= steps:
            break

        x = x.to(DEVICE)
        B = x.size(0)

        if Z is None or Z.size(0) != B:
            Z = torch.zeros(B, 32, 4, 32, 32, device=DEVICE)

        Zs = enc(x)
        Z = cube(Z, Zs)

        out = dec(Z)
        loss = F.mse_loss(out, x)

        opt.zero_grad()
        loss.backward()
        opt.step()

        Z = Z.detach()  # 🔴 CRITICAL

# =====================================================
# Evaluation
# =====================================================

def evaluate(enc, cube, dec, loader):
    enc.eval(); cube.eval(); dec.eval()
    total = 0

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            B = x.size(0)

            # 🔴 RESET CUBE PER BATCH
            Z = torch.zeros(B, 32, 4, 32, 32, device=DEVICE)

            Z = cube(Z, enc(x))
            out = dec(Z)

            total += F.mse_loss(out, x, reduction="sum").item()

    return total / len(loader.dataset)


# =====================================================
# Experiment
# =====================================================

cube = Cube().to(DEVICE)
dec = Decoder().to(DEVICE)

# -------- Phase 1: RGB → RGB
enc1 = Encoder().to(DEVICE)
train(enc1, cube, dec, get_loader(rgb))
mse_p1 = evaluate(enc1, cube, dec, get_loader(rgb))

# -------- Phase 2: Gray → RGB
enc2 = Encoder().to(DEVICE)
freeze(enc1)
train(enc2, cube, dec, get_loader(gray))
mse_p1_after_p2 = evaluate(enc1, cube, dec, get_loader(rgb))

# -------- Phase 3: Edge → RGB
enc3 = Encoder().to(DEVICE)
freeze(enc2)
train(enc3, cube, dec, get_loader(sobel))
mse_p1_after_p3 = evaluate(enc1, cube, dec, get_loader(rgb))

# =====================================================
# Results
# =====================================================

print("\n===== RESULTS =====")
print(f"Phase-1 initial MSE      : {mse_p1:.6f}")
print(f"After Phase-2 MSE       : {mse_p1_after_p2:.6f}")
print(f"After Phase-3 MSE       : {mse_p1_after_p3:.6f}")
print(f"Total Forgetting (Δ)    : {mse_p1_after_p3 - mse_p1:.6f}")
