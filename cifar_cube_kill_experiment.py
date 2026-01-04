# =====================================================
# CIFAR-10 KILL EXPERIMENT (FINAL, CLEAN)
# =====================================================
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 128
EPOCHS = 3
LATENT = 256
CUBE_C = 32
CUBE_D = 4
LR = 1e-3

# ---------------- DATA ----------------
rgb_tf = transforms.ToTensor()
gray_tf = transforms.Compose([
    transforms.Grayscale(),
    transforms.ToTensor()
])

cifar_rgb = datasets.CIFAR10("./data", train=True, download=True, transform=rgb_tf)
cifar_gray = datasets.CIFAR10("./data", train=True, download=True, transform=gray_tf)

dl_rgb = DataLoader(cifar_rgb, batch_size=BATCH, shuffle=True)
dl_gray = DataLoader(cifar_gray, batch_size=BATCH, shuffle=True)

# ---------------- MODULES ----------------
class FlatEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, LATENT),
            nn.ReLU()
        )
    def forward(self,x): return self.net(x)

class FlatDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT, 3*32*32),
            nn.Sigmoid()
        )
    def forward(self,z): return self.net(z)

class CubeEncoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, CUBE_C*CUBE_D*CUBE_D)
    def forward(self,x):
        z = self.fc(x.flatten(1))
        return z.view(-1, CUBE_C, 1, CUBE_D, CUBE_D)

class CubeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(CUBE_C, CUBE_C, 3, padding=1),
            nn.ReLU(),
            nn.Conv3d(CUBE_C, CUBE_C, 3, padding=1)
        )
    def forward(self,z): return self.conv(z)

class CubeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(CUBE_C*CUBE_D*CUBE_D, 3*32*32)
    def forward(self,z):
        z = z[:,:,0].flatten(1)
        return self.fc(z)

# ---------------- TRAIN / EVAL ----------------
mse = nn.MSELoss()

def train_epoch(enc, core, dec, loader, opt, gray=False):
    enc.train(); dec.train()
    if core: core.train()

    for x,_ in loader:
        x = x.to(device)

        if gray:
            target = x.repeat(1,3,1,1)   # GRAY → RGB target
        else:
            target = x

        z = enc(x)
        if core: z = core(z)
        out = dec(z)

        loss = mse(out, target.flatten(1))
        opt.zero_grad()
        loss.backward()
        opt.step()

@torch.no_grad()
def eval_mse(enc, core, dec, loader):
    enc.eval(); dec.eval()
    if core: core.eval()
    losses=[]
    for x,_ in loader:
        x = x.to(device)
        z = enc(x)
        if core: z = core(z)
        out = dec(z)
        losses.append(mse(out, x.flatten(1)).item())
    return float(np.mean(losses))

# =====================================================
# FLAT BASELINE
# =====================================================
def run_flat():
    enc_rgb  = FlatEncoder(3*32*32).to(device)
    enc_gray = FlatEncoder(1*32*32).to(device)
    dec = FlatDecoder().to(device)

    opt = optim.Adam(
        list(enc_rgb.parameters()) +
        list(enc_gray.parameters()) +
        list(dec.parameters()), lr=LR
    )

    for _ in range(EPOCHS):
        train_epoch(enc_rgb, None, dec, dl_rgb, opt)
    before = eval_mse(enc_rgb, None, dec, dl_rgb)

    for p in enc_rgb.parameters(): p.requires_grad=False

    for _ in range(EPOCHS):
        train_epoch(enc_gray, None, dec, dl_gray, opt, gray=True)
    after = eval_mse(enc_rgb, None, dec, dl_rgb)

    return before, after

# =====================================================
# CUBE MODEL
# =====================================================
def run_cube():
    enc_rgb  = CubeEncoder(3*32*32).to(device)
    enc_gray = CubeEncoder(1*32*32).to(device)
    cube = CubeCore().to(device)
    dec = CubeDecoder().to(device)

    opt = optim.Adam(
        list(enc_rgb.parameters()) +
        list(enc_gray.parameters()) +
        list(cube.parameters()) +
        list(dec.parameters()), lr=LR
    )

    for _ in range(EPOCHS):
        train_epoch(enc_rgb, cube, dec, dl_rgb, opt)
    before = eval_mse(enc_rgb, cube, dec, dl_rgb)

    for p in enc_rgb.parameters(): p.requires_grad=False
    for p in cube.parameters(): p.requires_grad=False

    for _ in range(EPOCHS):
        train_epoch(enc_gray, cube, dec, dl_gray, opt, gray=True)
    after = eval_mse(enc_rgb, cube, dec, dl_rgb)

    return before, after

# =====================================================
# RUN
# =====================================================
fb, fa = run_flat()
cb, ca = run_cube()

print("\n===== RESULTS =====")
print(f"Flat  Before: {fb:.4f}  After: {fa:.4f}  Forgetting: {fa-fb:.4f}")
print(f"Cube  Before: {cb:.4f}  After: {ca:.4f}  Forgetting: {ca-cb:.4f}")
