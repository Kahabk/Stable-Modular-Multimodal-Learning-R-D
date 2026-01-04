import torch, torch.nn as nn, torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import random

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_C, CUBE = 32, 8
BATCH, EPOCHS = 64, 5
VOCAB = 10
SEQ_LEN = 1
FREEZE = True   # change to False for baseline

# ---------------- DATA ----------------
def permute(x):
    idx = torch.randperm(28*28)
    return x.view(-1)[idx].view(1,28,28)

tf_normal = transforms.ToTensor()
tf_perm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(permute)
])

mnist_A = datasets.MNIST("./data", train=True, download=True, transform=tf_normal)
mnist_B = datasets.MNIST("./data", train=True, download=True, transform=tf_perm)

dl_A = DataLoader(mnist_A, batch_size=BATCH, shuffle=True)
dl_B = DataLoader(mnist_B, batch_size=BATCH, shuffle=True)

# ---------------- MODEL ----------------
class Cube(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Conv3d(LATENT_C,LATENT_C,3,padding=1)
    def forward(self,z): return self.net(z)

class TextEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB,LATENT_C)
        self.fc = nn.Linear(LATENT_C, LATENT_C*CUBE*CUBE)
    def forward(self,x):
        z=self.emb(x).squeeze(1)
        return self.fc(z).view(-1,LATENT_C,1,CUBE,CUBE)

class ImgDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C*CUBE*CUBE,128*7*7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128,64,4,2,1),
            nn.ReLU(),
            nn.ConvTranspose2d(64,1,4,2,1),
            nn.Sigmoid()
        )
    def forward(self,z):
        z=z[:,:,0].flatten(1)
        return self.deconv(self.fc(z).view(-1,128,7,7))

def freeze(m):
    for p in m.parameters(): p.requires_grad=False

# ---------------- INIT ----------------
text_enc = TextEnc().to(device)
cube = Cube().to(device)
img_dec = ImgDec().to(device)

mse = nn.MSELoss()

# ---------------- PHASE 1 ----------------
opt = optim.Adam(
    list(cube.parameters()),
    lr=1e-3
)

for _ in range(EPOCHS):
    for img,y in dl_A:
        img,y=img.to(device),(y.view(-1,1)).to(device)
        loss=mse(img_dec(cube(text_enc(y))),img)
        opt.zero_grad(); loss.backward(); opt.step()

# eval before
before=[]
for img,y in dl_A:
    img,y=img.to(device),(y.view(-1,1)).to(device)
    before.append(mse(img_dec(cube(text_enc(y))),img).item())
ImageMSE_before=np.mean(before)

if FREEZE:
    freeze(img_dec)
    freeze(text_enc)
# ---------------- PHASE 2 (CONFLICT) ----------------
opt = optim.Adam(list(text_enc.parameters())+list(cube.parameters())+list(img_dec.parameters()), lr=1e-3)

for _ in range(EPOCHS):
    for img,y in dl_B:
        img,y=img.to(device),(y.view(-1,1)).to(device)
        loss=mse(img_dec(cube(text_enc(y))),img)
        opt.zero_grad(); loss.backward(); opt.step()

# eval after
after=[]
for img,y in dl_A:
    img,y=img.to(device),(y.view(-1,1)).to(device)
    after.append(mse(img_dec(cube(text_enc(y))),img).item())
ImageMSE_after=np.mean(after)

print({
    "FREEZE": FREEZE,
    "ImageMSE_before": ImageMSE_before,
    "ImageMSE_after": ImageMSE_after,
    "ForgettingScore": abs(ImageMSE_after-ImageMSE_before)
})
