# =====================================================
# mnist_no_freeze.py
# MNIST baseline (NO FREEZING)
# =====================================================
import os, json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_C = 32
CUBE = 8
SEQ_LEN = 1
VOCAB = 10
BATCH = 64
EPOCHS = 3
AUDIO_DIM = 64

SAVE_DIR = "experiments/mnist_no_freeze"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DATA ----------------
transform = transforms.ToTensor()
mnist = datasets.MNIST("./data", train=True, download=True, transform=transform)
dl = DataLoader(mnist, batch_size=BATCH, shuffle=True)

def label_to_text(y):
    return y.view(-1,1)

# ---------------- MODULES ----------------
class Cube(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(LATENT_C, LATENT_C, 3, padding=1)
        )
    def forward(self,z): return self.net(z)

class TextEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, LATENT_C)
        self.fc = nn.Linear(LATENT_C, LATENT_C*CUBE*CUBE)
    def forward(self,x):
        z = self.emb(x).squeeze(1)
        return self.fc(z).view(-1,LATENT_C,1,CUBE,CUBE)

class ImgDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C*CUBE*CUBE,128*7*7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128,64,4,2,1), nn.ReLU(),
            nn.ConvTranspose2d(64,1,4,2,1), nn.Sigmoid()
        )
    def forward(self,z):
        z=z[:,:,0].flatten(1)
        return self.deconv(self.fc(z).view(-1,128,7,7))

class TxtDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C*CUBE*CUBE, VOCAB)
    def forward(self,z):
        z=z[:,:,0].flatten(1)
        return self.fc(z)

class AudDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C*CUBE*CUBE, AUDIO_DIM)
    def forward(self,z):
        z=z[:,:,0].flatten(1)
        return self.fc(z)

# ---------------- INIT ----------------
text_enc = TextEnc().to(device)
cube = Cube().to(device)
img_dec = ImgDec().to(device)
txt_dec = TxtDec().to(device)
aud_dec = AudDec().to(device)

params = list(text_enc.parameters())+list(cube.parameters())+ \
         list(img_dec.parameters())+list(txt_dec.parameters())+ \
         list(aud_dec.parameters())

opt = optim.SGD(params, lr=1e-2)
mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()

bench = {}
loss_log = []

# =====================================================
# PHASE 1: TEXT -> IMAGE
# =====================================================
for _ in range(EPOCHS):
    for img,y in dl:
        img,y = img.to(device), label_to_text(y).to(device)
        z = cube(text_enc(y))
        out = img_dec(z)
        loss = mse(out,img)
        opt.zero_grad(); loss.backward(); opt.step()
        loss_log.append(loss.item())

bench["ImageMSE_before"] = float(np.mean(loss_log))

# =====================================================
# PHASE 2: TEXT -> AUDIO
# =====================================================
loss_log=[]
for _ in range(EPOCHS):
    for _,y in dl:
        y = label_to_text(y).to(device)
        aud = torch.randn(y.size(0), AUDIO_DIM).to(device)
        z = cube(text_enc(y))
        out = aud_dec(z)
        loss = mse(out,aud)
        opt.zero_grad(); loss.backward(); opt.step()
        loss_log.append(loss.item())

bench["AudioMSE"] = float(np.mean(loss_log))

# =====================================================
# PHASE 3: TEXT -> TEXT
# =====================================================
loss_log=[]
for _ in range(EPOCHS):
    for _,y in dl:
        y = label_to_text(y).to(device)
        z = cube(text_enc(y))
        out = txt_dec(z)
        loss = ce(out, y.squeeze(1))
        opt.zero_grad(); loss.backward(); opt.step()
        loss_log.append(loss.item())

bench["TextLoss"] = float(np.mean(loss_log))
bench["LossVariance"] = float(np.var(loss_log))

bench["ForgettingScore"] = 0.0  # baseline

# ---------------- SAVE ----------------
with open(SAVE_DIR+"/benchmarks.json","w") as f:
    json.dump(bench,f,indent=2)

print("MNIST NO-FREEZE DONE")
