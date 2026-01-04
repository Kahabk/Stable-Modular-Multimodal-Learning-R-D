# =====================================================
# MNIST NO-FREEZE (Baseline)
# =====================================================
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
LATENT_C, CUBE = 32, 16
VOCAB, AUDIO_DIM = 10, 64
BATCH, EPOCHS = 64, 5

SAVE_DIR = "experiments/mnist_no_freeze/new_run"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DATA ----------------
mnist = datasets.MNIST(
    "./data", train=True, download=True,
    transform=transforms.ToTensor()
)
dl = DataLoader(mnist, batch_size=BATCH, shuffle=True)

def label_to_text(y):
    return y.view(-1, 1)

# ---------------- MODEL ----------------
class Cube(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        )
    def forward(self, z):
        return self.net(z)

class TextEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(LATENT_C, LATENT_C * CUBE * CUBE)
    def forward(self, x):
        z = self.emb(x).squeeze(1)
        return self.fc(z).view(-1, LATENT_C, 1, CUBE, CUBE)

class ImgDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, 128 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Sigmoid()
        )
    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.deconv(self.fc(z).view(-1, 128, 7, 7))

class TxtDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, VOCAB)
    def forward(self, z):
        return self.fc(z[:, :, 0].flatten(1))

class AudDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, AUDIO_DIM)
    def forward(self, z):
        return self.fc(z[:, :, 0].flatten(1))

# ---------------- INIT ----------------
text_enc = TextEnc().to(device)
cube = Cube().to(device)
img_dec = ImgDec().to(device)
txt_dec = TxtDec().to(device)
aud_dec = AudDec().to(device)

opt = optim.SGD(
    list(text_enc.parameters()) +
    list(cube.parameters()) +
    list(img_dec.parameters()) +
    list(txt_dec.parameters()) +
    list(aud_dec.parameters()),
    lr=1e-2
)

mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()

# =====================================================
# TRAINING
# =====================================================
loss_curve = []

# ---- Phase 1: Text → Image ----
for _ in range(EPOCHS):
    for img, y in dl:
        img, y = img.to(device), label_to_text(y).to(device)
        loss = mse(img_dec(cube(text_enc(y))), img)
        opt.zero_grad(); loss.backward(); opt.step()
        loss_curve.append(loss.item())

image_mse_before = np.mean(loss_curve)

# ---- Phase 2: Text → Audio ----
for _ in range(EPOCHS):
    for _, y in dl:
        y = label_to_text(y).to(device)
        aud = torch.randn(y.size(0), AUDIO_DIM).to(device)
        loss = mse(aud_dec(cube(text_enc(y))), aud)
        opt.zero_grad(); loss.backward(); opt.step()

# ---- Phase 3: Text → Text ----
text_losses = []
for _ in range(EPOCHS):
    for _, y in dl:
        y = label_to_text(y).to(device)
        loss = ce(txt_dec(cube(text_enc(y))), y.squeeze(1))
        opt.zero_grad(); loss.backward(); opt.step()
        text_losses.append(loss.item())

# ---- Re-evaluate Image ----
recon_losses = []
for img, y in dl:
    img, y = img.to(device), label_to_text(y).to(device)
    loss = mse(img_dec(cube(text_enc(y))), img)
    recon_losses.append(loss.item())

image_mse_after = np.mean(recon_losses)

# ---------------- SAVE ----------------
bench = {
    "ImageMSE_before": float(image_mse_before),
    "ImageMSE_after": float(image_mse_after),
    "TextLoss": float(np.mean(text_losses)),
    "LossVariance": float(np.var(loss_curve)),
    "ForgettingScore": abs(image_mse_after - image_mse_before)
}

with open(f"{SAVE_DIR}/benchmarks.json", "w") as f:
    json.dump(bench, f, indent=2)

plt.plot(loss_curve)
plt.title("Training Loss (No Freeze)")
plt.savefig(f"{SAVE_DIR}/loss_curve.png")
plt.close()

print("MNIST NO-FREEZE DONE")
