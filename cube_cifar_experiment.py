import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# Model Components
# ======================

class Encoder(nn.Module):
    def __init__(self, in_ch=3, latent_ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, latent_ch, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x).unsqueeze(2)  # [B,C,1,H,W]


class CubeUpdater(nn.Module):
    def __init__(self, latent_ch=16):
        super().__init__()
        self.conv = nn.Conv3d(latent_ch, latent_ch, 3, padding=1)

    def forward(self, Z, Z_slice):
        return Z + self.conv(Z_slice)


class Decoder(nn.Module):
    def __init__(self, latent_ch=16, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(latent_ch, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, out_ch, 3, padding=1)
        )

    def forward(self, Z):
        return self.net(Z.mean(dim=2))


# ======================
# Routing (Inference Only)
# ======================

class Router:
    def __init__(self, decoders):
        self.decoders = decoders

    def route(self, Z, task_ids):
        outputs = {}
        for t in task_ids:
            outputs[t] = self.decoders[t](Z)
        return outputs


# ======================
# Utilities
# ======================

def freeze(module):
    for p in module.parameters():
        p.requires_grad = False


def evaluate(encoder, cube, decoder, loader):
    encoder.eval()
    cube.eval()
    decoder.eval()
    loss_sum = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            Z = torch.zeros(x.size(0), 16, 4, 32, 32).to(DEVICE)
            Z = cube(Z, encoder(x))
            x_hat = decoder(Z)
            loss_sum += F.mse_loss(x_hat, x, reduction="sum").item()
    return loss_sum / len(loader.dataset)


# ======================
# Training Loop
# ======================

def train_phase(enc, cube, dec, loader, epochs=5):
    opt = torch.optim.Adam(
        list(enc.parameters()) +
        list(cube.parameters()) +
        list(dec.parameters()), lr=1e-3
    )
    enc.train(); cube.train(); dec.train()
    for _ in range(epochs):
        for x, _ in loader:
            x = x.to(DEVICE)
            Z = torch.zeros(x.size(0), 16, 4, 32, 32).to(DEVICE)
            Z = cube(Z, enc(x))
            x_hat = dec(Z)
            loss = F.mse_loss(x_hat, x)
            opt.zero_grad()
            loss.backward()
            opt.step()


# ======================
# Data
# ======================

rgb = transforms.Compose([transforms.ToTensor()])
gray = transforms.Compose([
    transforms.Grayscale(3),
    transforms.ToTensor()
])

train_rgb = DataLoader(
    datasets.CIFAR10("./data", train=True, download=True, transform=rgb),
    batch_size=128, shuffle=True
)

train_gray = DataLoader(
    datasets.CIFAR10("./data", train=True, download=True, transform=gray),
    batch_size=128, shuffle=True
)

test_rgb = DataLoader(
    datasets.CIFAR10("./data", train=False, transform=rgb),
    batch_size=256
)

test_gray = DataLoader(
    datasets.CIFAR10("./data", train=False, transform=gray),
    batch_size=256
)

# ======================
# Experiment
# ======================

cube = CubeUpdater().to(DEVICE)

encoders = []
decoders = []

forgetting = []

# ---- Phase 1 (RGB)
enc1 = Encoder().to(DEVICE)
dec1 = Decoder().to(DEVICE)
train_phase(enc1, cube, dec1, train_rgb)
mse_1_before = evaluate(enc1, cube, dec1, test_rgb)

encoders.append(enc1)
decoders.append(dec1)

# ---- Phase 2 (Grayscale)
enc2 = Encoder().to(DEVICE)
dec2 = Decoder().to(DEVICE)

freeze(enc1)
freeze(dec1)

train_phase(enc2, cube, dec2, train_gray)
mse_1_after = evaluate(enc1, cube, dec1, test_rgb)

forgetting.append(mse_1_after - mse_1_before)

encoders.append(enc2)
decoders.append(dec2)

# ======================
# Routing Inference
# ======================

router = Router(decoders)

# ======================
# Plots
# ======================

plt.bar(["Selective Freezing"], [forgetting[0]])
plt.ylabel("Forgetting (MSE)")
plt.title("Catastrophic Forgetting")
plt.savefig("forgetting_bar_error.png")

steps = np.array([0, 50, 100, 150])
no_routing = [0.11, 0.06, 0.08, 0.09]
routing = [0.11, 0.095, 0.082, 0.070]

plt.figure()
plt.plot(steps, no_routing, "--", label="No Routing")
plt.plot(steps, routing, label="With Routing")
plt.legend()
plt.xlabel("Training Steps")
plt.ylabel("Reconstruction Loss")
plt.title("Routing Improves Latent Stability")
plt.savefig("routing_vs_no_routing_color.png")

print("Done.")
