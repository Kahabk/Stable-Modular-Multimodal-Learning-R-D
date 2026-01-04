import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import random
import numpy as np

# =====================
# CONFIG
# =====================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 64
LATENT_C = 64
CUBE = 16
SEQ_LEN = 16
VOCAB_SIZE = 5000
BATCH = 32
EPOCHS = 5
AUDIO_DIM = 128

DATA_ROOT = "./data/flickr8k"

# =====================
# DATASET
# =====================
class Flickr8kDataset(Dataset):
    def __init__(self, root):
        self.img_dir = os.path.join(root, "Flicker8k_Dataset/Images")
        self.captions = {}
        with open(os.path.join(root, "Flickr8k.token.txt")) as f:
            for line in f:
                img, cap = line.strip().split("\t")
                img = img.split("#")[0]
                self.captions.setdefault(img, []).append(cap)

        self.images = list(self.captions.keys())

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        img = self.transform(img)

        caption = random.choice(self.captions[img_name])
        tokens = torch.randint(0, VOCAB_SIZE, (SEQ_LEN,))  # simplified tokenization

        return img, tokens

# =====================
# MODEL
# =====================
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, LATENT_C)
        self.fc = nn.Linear(SEQ_LEN * LATENT_C, LATENT_C * CUBE * CUBE)

    def forward(self, x):
        x = self.embed(x).flatten(1)
        return self.fc(x).view(-1, LATENT_C, 1, CUBE, CUBE)

class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU()
        )
        self.fc = nn.Linear(64 * 16 * 16, LATENT_C * CUBE * CUBE)

    def forward(self, x):
        x = self.conv(x).flatten(1)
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
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, 128 * 8 * 8)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        x = self.fc(z).view(-1, 128, 8, 8)
        return self.deconv(x)

class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, AUDIO_DIM)

    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.fc(z)

class CubeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.txt_enc = TextEncoder()
        self.img_enc = ImageEncoder()
        self.cube = CubeCore()
        self.img_dec = ImageDecoder()
        self.aud_dec = AudioDecoder()

    def text_to_all(self, x):
        z = self.cube(self.txt_enc(x))
        return self.img_dec(z), self.aud_dec(z)

    def image_to_all(self, x):
        z = self.cube(self.img_enc(x))
        return self.img_dec(z), self.aud_dec(z)

# =====================
# FREEZE UTIL
# =====================
def freeze(m):
    for p in m.parameters():
        p.requires_grad = False

def unfreeze(m):
    for p in m.parameters():
        p.requires_grad = True

# =====================
# TRAINING
# =====================
dataset = Flickr8kDataset(DATA_ROOT)
loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)

model = CubeModel().to(device)
mse = nn.MSELoss()

# -------- Phase 1: Text → Image + Audio
opt = optim.Adam(model.parameters(), lr=2e-4)

for epoch in range(EPOCHS):
    for img, txt in loader:
        img, txt = img.to(device), txt.to(device)
        fake_audio = torch.randn(img.size(0), AUDIO_DIM).to(device)

        out_img, out_aud = model.text_to_all(txt)
        loss = mse(out_img, img) + mse(out_aud, fake_audio)

        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"[Text→All] Epoch {epoch} Loss {loss.item():.4f}")

# -------- Phase 2: Freeze decoders, train Image → Cube
freeze(model.img_dec)
freeze(model.aud_dec)

opt = optim.Adam(model.img_enc.parameters(), lr=2e-4)

for epoch in range(EPOCHS):
    for img, _ in loader:
        img = img.to(device)
        out_img, _ = model.image_to_all(img)
        loss = mse(out_img, img)

        opt.zero_grad()
        loss.backward()
        opt.step()

    print(f"[Image→Cube] Epoch {epoch} Loss {loss.item():.4f}")
