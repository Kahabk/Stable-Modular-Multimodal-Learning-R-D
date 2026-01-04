import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import random
import math


SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)


LATENT_C = 64
CUBE = 32
SEQ_LEN = 8
VOCAB = 10          # digits 0–9
BATCH = 64
EPOCHS = 5
AUDIO_LEN = 400


transform = transforms.Compose([transforms.ToTensor()])
mnist = datasets.MNIST("./data", train=True, download=True, transform=transform)
loader = DataLoader(mnist, batch_size=BATCH, shuffle=True)

def text_from_label(labels):
    return labels.unsqueeze(1).repeat(1, SEQ_LEN)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(SEQ_LEN * LATENT_C, LATENT_C * CUBE * CUBE)

    def forward(self, x):
        x = self.embed(x).flatten(1)
        return self.fc(x).view(-1, LATENT_C, 1, CUBE, CUBE)


class CubeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        )

    def forward(self, z):
        return self.net(z)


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
        x = self.fc(z).view(-1, 128, 7, 7)
        return self.deconv(x)

class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, SEQ_LEN * VOCAB)

    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.fc(z).view(-1, SEQ_LEN, VOCAB)

class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, AUDIO_LEN)

    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.fc(z)


class CubeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_enc = TextEncoder()
        self.cube = CubeCore()
        self.img_dec = ImageDecoder()
        self.txt_dec = TextDecoder()
        self.aud_dec = AudioDecoder()

    def encode(self, x):
        return self.cube(self.text_enc(x))

    def t2i(self, x):
        return self.img_dec(self.encode(x))

    def t2t(self, x):
        return self.txt_dec(self.encode(x))

    def t2a(self, x):
        return self.aud_dec(self.encode(x))

def freeze(m):
    for p in m.parameters():
        p.requires_grad = False

def unfreeze(m):
    for p in m.parameters():
        p.requires_grad = True


model = CubeModel().to(device)
mse = nn.MSELoss()
ce = nn.CrossEntropyLoss()
print("\nTraining Text → Audio")

opt = optim.Adam(model.aud_dec.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN)).to(device)
    t = torch.linspace(0, 1, AUDIO_LEN).to(device)
    audio = torch.sin(2 * math.pi * 5 * t).repeat(BATCH, 1)
    out = model.t2a(x)
    loss = mse(out, audio)
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(f"Epoch {epoch} | Audio Loss {loss.item():.4f}")

freeze(model.aud_dec)
# ---- STAGE 2: TEXT → TEXT ----
print("\nTraining Text → Text")
unfreeze(model.txt_dec)
opt = optim.Adam(model.txt_dec.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN)).to(device)
    y = x.clone()
    out = model.t2t(x)
    loss = ce(out.view(-1, VOCAB), y.view(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(f"Epoch {epoch} | Text Loss {loss.item():.4f}")

freeze(model.txt_dec)


print("\nTraining Text → Image")
unfreeze(model.txt_dec)
opt = optim.Adam(model.parameters(), lr=2e-4)

for epoch in range(EPOCHS):
    for img, label in loader:
        img = img.to(device)
        text = text_from_label(label).to(device)

        out = model.t2i(text)
        loss = mse(out, img)

        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"Epoch {epoch} | Image Loss {loss.item():.4f}")


# ======================
# INFERENCE
# ======================
model.eval()
with torch.no_grad():
    label = torch.tensor([7], device=device)
    text = text_from_label(label)

    img = model.t2i(text).cpu().squeeze()
    txt = model.t2t(text).argmax(-1).cpu()
    aud = model.t2a(text).cpu().squeeze()

plt.imshow(img, cmap="gray")
plt.title("Generated Digit: 7")
plt.show()

plt.plot(aud.numpy())
plt.title("Generated Audio")
plt.show()

print("Generated Text:", txt.tolist())
