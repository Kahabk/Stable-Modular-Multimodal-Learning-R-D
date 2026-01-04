# =====================================================
# MNIST NO-FREEZE (Baseline)
# =====================================================
import os, json, torch, torch.nn as nn, torch.optim as optim
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_C, CUBE = 32, 8
VOCAB, AUDIO_DIM = 10, 64
BATCH, EPOCHS = 64, 10

SAVE_DIR = "experiments/mnist_no_freeze"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DATA ----------------
mnist = datasets.MNIST("./data", train=True, download=True,
                       transform=transforms.ToTensor())
dl = DataLoader(mnist, batch_size=BATCH, shuffle=True)

def text(y): return y.view(-1,1)

# ---------------- MODEL ----------------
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
        z=self.emb(x).squeeze(1)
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
    def forward(self,z): return self.fc(z[:,:,0].flatten(1))

class AudDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C*CUBE*CUBE, AUDIO_DIM)
    def forward(self,z): return self.fc(z[:,:,0].flatten(1))

text_enc, cube = TextEnc().to(device), Cube().to(device)
img_dec, txt_dec, aud_dec = ImgDec().to(device), TxtDec().to(device), AudDec().to(device)

opt = optim.SGD(list(text_enc.parameters())+list(cube.parameters())+
                list(img_dec.parameters())+list(txt_dec.parameters())+
                list(aud_dec.parameters()), lr=1e-2)

mse, ce = nn.MSELoss(), nn.CrossEntropyLoss()
bench = {}

# -------- Phase 1: Text → Image --------
losses=[]
for _ in range(EPOCHS):
    for img,y in dl:
        img,y=img.to(device),text(y).to(device)
        out=img_dec(cube(text_enc(y)))
        loss=mse(out,img)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
bench["ImageMSE_before"]=float(np.mean(losses))

# -------- Phase 2: Text → Audio --------
for _ in range(EPOCHS):
    for _,y in dl:
        y=text(y).to(device)
        aud=torch.randn(y.size(0),AUDIO_DIM).to(device)
        loss=mse(aud_dec(cube(text_enc(y))),aud)
        opt.zero_grad(); loss.backward(); opt.step()

# -------- Phase 3: Text → Text --------
losses=[]
for _ in range(EPOCHS):
    for _,y in dl:
        y=text(y).to(device)
        loss=ce(txt_dec(cube(text_enc(y))), y.squeeze(1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
bench["TextLoss"]=float(np.mean(losses))
bench["LossVariance"]=float(np.var(losses))

# -------- Re-evaluate Image --------
losses=[]
for img,y in dl:
    img,y=img.to(device),text(y).to(device)
    loss=mse(img_dec(cube(text_enc(y))),img)
    losses.append(loss.item())
bench["ImageMSE_after"]=float(np.mean(losses))
bench["ForgettingScore"]=abs(
    bench["ImageMSE_after"] - bench["ImageMSE_before"]
)

with open(SAVE_DIR+"/benchmarks.json","w") as f:
    json.dump(bench,f,indent=2)

print("MNIST NO-FREEZE DONE")
