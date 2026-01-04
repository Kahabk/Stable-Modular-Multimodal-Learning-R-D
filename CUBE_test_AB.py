# =========================
# CLEAN CUBE EXPERIMENT
# Text → Image (Aligned)
# =========================

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import random

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# CONFIG
# =========================
LATENT_C = 64
CUBE_SIZE = 6
SEQ_LEN = 1        # ONE token = digit
VOCAB = 10         # digits 0–9
BATCH = 64
EPOCHS = 5

# =========================
# TEXT ENCODER
# =========================
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(LATENT_C, LATENT_C * CUBE_SIZE * CUBE_SIZE)

    def forward(self, x):
        x = self.embed(x).squeeze(1)
        x = self.fc(x)
        return x.view(-1, LATENT_C, 1, CUBE_SIZE, CUBE_SIZE)

# =========================
# CUBE CORE
# =========================
class CubeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x)

# =========================
# IMAGE DECODER
# =========================
class ImageDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, 28 * 28)

    def forward(self, z):
        z = z[:, :, 0].reshape(z.size(0), -1)
        return self.fc(z).view(-1, 1, 28, 28)

# =========================
# MODEL
# =========================
class CubeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_enc = TextEncoder()
        self.cube = CubeCore()
        self.img_dec = ImageDecoder()

    def forward(self, text):
        z = self.text_enc(text)
        z = self.cube(z)
        return self.img_dec(z)

# =========================
# DATA
# =========================
mnist = datasets.MNIST(
    "./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

loader = torch.utils.data.DataLoader(
    mnist, batch_size=BATCH, shuffle=True
)

# =========================
# TRAIN
# =========================
model = CubeModel().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(EPOCHS):
    total = 0
    for img, label in loader:
        img = img.to(device)
        label = label.unsqueeze(1).to(device)  # text token

        out = model(label)
        loss = loss_fn(out, img)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total/len(loader):.4f}")

# =========================
# TEST
# =========================
import matplotlib.pyplot as plt

model.eval()
with torch.no_grad():
    for digit in range(10):
        x = torch.tensor([[digit]]).to(device)
        img = model(x).cpu().squeeze()

        plt.imshow(img, cmap="gray")
        plt.title(f"Text → Image: {digit}")
        plt.show()
