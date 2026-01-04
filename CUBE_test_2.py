import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import math
import numpy as np
import random

# =========================
# SEED & DEVICE
# =========================
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# CONFIG
# =========================
LATENT_C = 64
CUBE_SIZE = 8
SEQ_LEN = 16
VOCAB = 50
AUDIO_LEN = 400
EPOCHS = 10
BATCH = 8

# =========================
# ENCODERS
# =========================
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(SEQ_LEN * LATENT_C, LATENT_C * CUBE_SIZE * CUBE_SIZE)

    def forward(self, x):
        x = self.embed(x).reshape(x.size(0), -1)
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
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# DECODERS
# =========================
class TextDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, SEQ_LEN * VOCAB)

    def forward(self, z):
        z = z[:, :, 0].reshape(z.size(0), -1)
        return self.fc(z).view(z.size(0), SEQ_LEN, VOCAB)


class ImageDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, 28 * 28)

    def forward(self, z):
        z = z[:, :, 0].reshape(z.size(0), -1)
        return self.fc(z).view(-1, 1, 28, 28)


class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE_SIZE * CUBE_SIZE, AUDIO_LEN)

    def forward(self, z):
        z = z[:, :, 0].reshape(z.size(0), -1)
        return self.fc(z)


# =========================
# MODEL
# =========================
class CubeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_enc = TextEncoder()
        self.cube = CubeCore()
        self.text_dec = TextDecoder()
        self.img_dec = ImageDecoder()
        self.aud_dec = AudioDecoder()

    def text_to_text(self, x):
        return self.text_dec(self.cube(self.text_enc(x)))

    def text_to_image(self, x):
        return self.img_dec(self.cube(self.text_enc(x)))

    def text_to_audio(self, x):
        return self.aud_dec(self.cube(self.text_enc(x)))


# =========================
# FREEZE UTILITIES
# =========================
def freeze(module):
    for p in module.parameters():
        p.requires_grad = False

def unfreeze(module):
    for p in module.parameters():
        p.requires_grad = True


# =========================
# INITIALIZE
# =========================
model = CubeModel().to(device)

criterion_text = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()

# =========================
# STAGE 1: TEXT → TEXT
# =========================
print("\nTraining Text → Text")

unfreeze(model.text_enc)
unfreeze(model.cube)
unfreeze(model.text_dec)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

for epoch in range(EPOCHS):
    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN)).to(device)
    y = x.clone()
    out = model.text_to_text(x)
    loss = criterion_text(out.view(-1, VOCAB), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch} | Loss {loss.item():.4f}")

freeze(model.text_enc)
freeze(model.text_dec)
freeze(model.cube)


# =========================
# STAGE 2: TEXT → IMAGE
# =========================
print("\nTraining Text → Image")

unfreeze(model.img_dec)
optimizer = optim.Adam(model.img_dec.parameters(), lr=1e-3)

mnist = datasets.MNIST(".", train=True, download=True, transform=transforms.ToTensor())

for epoch in range(EPOCHS):
    img, _ = mnist[random.randint(0, len(mnist)-1)]
    img = img.unsqueeze(0).to(device)
    x = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(device)
    out = model.text_to_image(x)
    loss = criterion_mse(out, img)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch} | Loss {loss.item():.4f}")

freeze(model.img_dec)


# =========================
# STAGE 3: TEXT → AUDIO
# =========================
print("\nTraining Text → Audio")

unfreeze(model.aud_dec)
optimizer = optim.Adam(model.aud_dec.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN)).to(device)
    t = torch.linspace(0, 1, AUDIO_LEN).to(device)
    audio = torch.sin(2 * math.pi * 5 * t).repeat(BATCH, 1)
    out = model.text_to_audio(x)
    loss = criterion_mse(out, audio)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch} | Loss {loss.item():.4f}")

freeze(model.aud_dec)

print("\n✅ Training Complete")

# =========================
# INFERENCE & VALIDATION
# =========================
model.eval()

x = torch.randint(1, VOCAB, (1, SEQ_LEN)).to(device)

# TEXT
text_out = model.text_to_text(x).argmax(dim=-1)
print("\nInput Text:", x.cpu().tolist())
print("Generated Text:", text_out.cpu().tolist())

# IMAGE
img = model.text_to_image(x).detach().cpu().squeeze()
plt.imshow(img, cmap="gray")
plt.title("Generated Image")
plt.show()

# AUDIO
audio = model.text_to_audio(x).detach().cpu().numpy()[0]
plt.plot(audio)
plt.title("Generated Audio Wave")
plt.show()
