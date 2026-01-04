import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import math
import numpy as np
import random
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)

# CONFIG
# =========================
LATENT_C = 64
CUBE_SIZE = 6
SEQ_LEN = 16
VOCAB = 50
AUDIO_LEN = 400

# =========================
# ENCODERS
# =========================
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(SEQ_LEN * LATENT_C, LATENT_C * CUBE_SIZE * CUBE_SIZE)

    def forward(self, x):
        x = self.embed(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, LATENT_C, 1, CUBE_SIZE, CUBE_SIZE)


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU()
        )
        self.fc = nn.Linear(64 * 7 * 7, LATENT_C * CUBE_SIZE * CUBE_SIZE)

    def forward(self, x):
        x = self.conv(x).view(x.size(0), -1)
        x = self.fc(x)
        return x.view(-1, LATENT_C, 1, CUBE_SIZE, CUBE_SIZE)


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(AUDIO_LEN, LATENT_C * CUBE_SIZE * CUBE_SIZE)

    def forward(self, x):
        x = self.fc(x)
        return x.view(-1, LATENT_C, 1, CUBE_SIZE, CUBE_SIZE)

# =========================
# SHARED CUBE CORE
# =========================
class CubeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        )

    def forward(self, x):
        return self.core(x)

# =========================
# DECODERS
# =========================
class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, SEQ_LEN * VOCAB)

    def forward(self, x):
        x = x[:, :, 0].reshape(x.size(0), -1)
        x = self.fc(x)
        return x.view(x.size(0), SEQ_LEN, VOCAB)


class ImageDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, 28 * 28)

    def forward(self, x):
        x = x[:, :, 0].reshape(x.size(0), -1)
        return self.fc(x).view(-1, 1, 28, 28)


class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, AUDIO_LEN)

    def forward(self, x):
        x = x[:, :, 0].reshape(x.size(0), -1)
        return self.fc(x)

# =========================
# MODEL
# =========================
class CubeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_enc = TextEncoder()
        self.img_enc = ImageEncoder()
        self.aud_enc = AudioEncoder()

        self.cube = CubeCore()

        self.text_dec = TextDecoder()
        self.img_dec = ImageDecoder()
        self.aud_dec = AudioDecoder()

    def forward_text_text(self, x):
        z = self.cube(self.text_enc(x))
        return self.text_dec(z)

    def forward_text_image(self, x):
        z = self.cube(self.text_enc(x))
        return self.img_dec(z)

    def forward_text_audio(self, x):
        z = self.cube(self.text_enc(x))
        return self.aud_dec(z)

# =========================
# TRAINING UTILITIES
# =========================
def freeze(*mods):
    for m in mods:
        for p in m.parameters():
            p.requires_grad = False

def unfreeze(*mods):
    for m in mods:
        for p in m.parameters():
            p.requires_grad = True

# =========================
# DEMO TRAINING
# =========================
model = CubeModel().to(device)

criterion_text = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()

# ----- STAGE 1: Text → Text -----
unfreeze(model.text_enc, model.cube, model.text_dec)
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

for step in range(100):
    x = torch.randint(0, VOCAB, (8, SEQ_LEN)).to(device)
    y = x.clone()
    out = model.forward_text_text(x)
    loss = criterion_text(out.view(-1, VOCAB), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

freeze(model.text_enc, model.cube, model.text_dec)
print("Stage 1 done")

# ----- STAGE 2: Text → Image -----
unfreeze(model.img_dec)
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

mnist = datasets.MNIST(".", train=True, download=True,
                        transform=transforms.ToTensor())

for step in range(60000):
    img, _ = mnist[step]
    img = img.unsqueeze(0).to(device)
    x = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(device)
    out = model.forward_text_image(x)
    loss = criterion_mse(out, img)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

freeze(model.img_dec)
print("Stage 2 done")

# ----- STAGE 3: Text → Audio -----
unfreeze(model.aud_dec)
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

for step in range(1000):
    x = torch.randint(0, VOCAB, (8, SEQ_LEN)).to(device)
    t = torch.linspace(0, 1, AUDIO_LEN).to(device)
    audio = torch.sin(2 * math.pi * 5 * t).repeat(8, 1)
    out = model.forward_text_audio(x)
    loss = criterion_mse(out, audio)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Stage 3 done")

print("✅ Cube multimodal model trained successfully")
model.eval()
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)
x = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(device)
out = model.forward_text_text(x)
pred = out.argmax(dim=-1)

print("Input text:", x.cpu().tolist())
print("Predicted text:", pred.cpu().tolist())
import matplotlib.pyplot as plt

model.eval()
x = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(device)
img = model.forward_text_image(x).detach().cpu().squeeze()

plt.imshow(img, cmap="gray")
plt.title("Generated Image")
plt.show()
audio = model.forward_text_audio(x).detach().cpu()[0]

plt.plot(audio.numpy())
plt.title("Generated Audio Wave")
plt.show()
