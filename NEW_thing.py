# =========================================================
# Cube World: Shared Latent Space with Internal Routing
# (Routing is auxiliary, NOT the main contribution)
# =========================================================

import os, json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_C = 32
CUBE = 8
VOCAB = 10
SEQ_LEN = 1
BATCH = 64
EPOCHS = 10
AUDIO_DIM = 64

SAVE_DIR = "results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DATA ----------------
transform = transforms.ToTensor()
mnist = datasets.MNIST("./data", train=True, download=True, transform=transform)
dl = DataLoader(mnist, batch_size=BATCH, shuffle=True)

def label_to_text(y):
    return y.view(-1, 1)

# ---------------- CUBE WITH ROUTING ----------------
class RoutedCube(nn.Module):
    """
    3D latent cube with lightweight routing (attention-style gating).
    NOT MoE. No expert explosion. Just balancing signal flow.
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(LATENT_C, LATENT_C),
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.conv(z)
        g = self.gate(h).view(-1, LATENT_C, 1, 1, 1)
        return h * g  # routed latent flow

# ---------------- MODULES ----------------
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(LATENT_C, LATENT_C * CUBE * CUBE)

    def forward(self, x):
        z = self.emb(x).squeeze(1)
        return self.fc(z).view(-1, LATENT_C, 1, CUBE, CUBE)

class ImageDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, 128 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.deconv(self.fc(z).view(-1, 128, 7, 7))

class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, AUDIO_DIM)

    def forward(self, z):
        return self.fc(z[:, :, 0].flatten(1))

# ---------------- INIT ----------------
text_enc = TextEncoder().to(device)
cube = RoutedCube().to(device)
img_dec = ImageDecoder().to(device)
aud_dec = AudioDecoder().to(device)

mse = nn.MSELoss()

# ---------------- PHASE 1: TEXT → IMAGE ----------------
opt = optim.Adam(
    list(text_enc.parameters()) +
    list(cube.parameters()) +
    list(img_dec.parameters()),
    lr=1e-3
)

loss_img = []

for epoch in range(EPOCHS):
    for img, y in dl:
        img = img.to(device)
        txt = label_to_text(y).to(device)

        z = cube(text_enc(txt))
        out = img_dec(z)
        loss = mse(out, img)

        opt.zero_grad()
        loss.backward()
        opt.step()

        loss_img.append(loss.item())

    print(f"[Text→Image] Epoch {epoch} | Loss {loss.item():.4f}")

# ---------------- FREEZE IMAGE PATH ----------------
for p in img_dec.parameters():
    p.requires_grad = True

# ---------------- PHASE 2: TEXT → AUDIO ----------------
opt = optim.Adam(
    list(text_enc.parameters()) +
    list(cube.parameters()) +
    list(aud_dec.parameters()),
    lr=1e-3
)

loss_aud = []

for epoch in range(EPOCHS):
    for _, y in dl:
        txt = label_to_text(y).to(device)
        aud = torch.randn(txt.size(0), AUDIO_DIM).to(device)

        z = cube(text_enc(txt))
        out = aud_dec(z)
        loss = mse(out, aud)

        opt.zero_grad()
        loss.backward()
        opt.step()

        loss_aud.append(loss.item())

    print(f"[Text→Audio] Epoch {epoch} | Loss {loss.item():.4f}")

# ---------------- SAVE BENCHMARKS ----------------
bench = {
    "ImageLoss_mean": float(np.mean(loss_img)),
    "AudioLoss_mean": float(np.mean(loss_aud)),
    "ImageLoss_var": float(np.var(loss_img)),
    "AudioLoss_var": float(np.var(loss_aud)),
}

with open(os.path.join(SAVE_DIR, "benchmarks.json"), "w") as f:
    json.dump(bench, f, indent=2)

# ---------------- PLOTS ----------------
plt.plot(loss_img)
plt.title("Text → Image Loss (with Routing)")
plt.xlabel("Iteration")
plt.ylabel("MSE")
plt.savefig(os.path.join(SAVE_DIR, "loss_text2img.png"))
plt.close()

plt.plot(loss_aud)
plt.title("Text → Audio Loss (with Routing)")
plt.xlabel("Iteration")
plt.ylabel("MSE")
plt.savefig(os.path.join(SAVE_DIR, "loss_text2aud.png"))
plt.close()

print("\n✅ Experiment completed successfully.")
print("📁 Results saved to:", SAVE_DIR)
