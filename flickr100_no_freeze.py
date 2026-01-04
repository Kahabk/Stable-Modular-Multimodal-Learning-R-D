# =====================================================
# Flickr8k-100 NO FREEZE (Correct Baseline)
# =====================================================
import os, json, torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ---------------- CONFIG ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_C, CUBE = 32, 6
SEQ_LEN, VOCAB = 16, 5000
AUDIO_DIM = 128
BATCH, EPOCHS = 8, 5

SAVE_DIR = "experiments/flickr100_no_freeze"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- DATASET ----------------
class Flickr100(Dataset):
    def __init__(self, root="./data/flickr8k"):
        self.img_dir = os.path.join(root, "Flicker8k_Dataset")
        self.files = []
        with open(os.path.join(root, "Flickr8k.token.txt")) as f:
            for l in f:
                name = l.split("#")[0].split(".jpg")[0] + ".jpg"
                p = os.path.join(self.img_dir, name)
                if os.path.isfile(p):
                    self.files.append(name)

        self.files = list(set(self.files))[:100]

        self.tf = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(
            os.path.join(self.img_dir, self.files[i])
        ).convert("RGB")
        img = self.tf(img)
        txt = torch.randint(0, VOCAB, (SEQ_LEN,))
        aud = torch.randn(AUDIO_DIM)
        return img, txt, aud

dl = DataLoader(Flickr100(), batch_size=BATCH, shuffle=True)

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
        self.fc = nn.Linear(SEQ_LEN * LATENT_C, LATENT_C * CUBE * CUBE)
    def forward(self, x):
        z = self.emb(x).flatten(1)
        return self.fc(z).view(-1, LATENT_C, 1, CUBE, CUBE)

class ImgDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, 256 * 8 * 8)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Sigmoid()
        )
    def forward(self, z):
        z = z[:, :, 0].flatten(1)
        return self.deconv(self.fc(z).view(-1, 256, 8, 8))

class AudDec(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_C * CUBE * CUBE, AUDIO_DIM)
    def forward(self, z):
        return self.fc(z[:, :, 0].flatten(1))

# ---------------- VISUALIZATION ----------------
def save_reconstruction(text_enc, cube, img_dec, dataloader, save_path):
    text_enc.eval(); cube.eval(); img_dec.eval()
    with torch.no_grad():
        for img, txt, _ in dataloader:
            img, txt = img.to(device), txt.to(device)
            recon = img_dec(cube(text_enc(txt)))

            inp = img[0].permute(1,2,0).cpu().numpy()
            out = recon[0].permute(1,2,0).cpu().numpy()

            fig, ax = plt.subplots(1,2, figsize=(6,3))
            ax[0].imshow(inp); ax[0].set_title("Input")
            ax[1].imshow(out); ax[1].set_title("Reconstruction")
            for a in ax: a.axis("off")

            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            break

def save_inference(text_enc, cube, img_dec, save_path):
    text_enc.eval(); cube.eval(); img_dec.eval()
    with torch.no_grad():
        txt = torch.randint(0, VOCAB, (1, SEQ_LEN)).to(device)
        gen = img_dec(cube(text_enc(txt)))
        img = gen[0].permute(1,2,0).cpu().numpy()

        plt.imshow(img)
        plt.title("Text → Image Inference")
        plt.axis("off")
        plt.savefig(save_path)
        plt.close()

# ---------------- INIT ----------------
text_enc = TextEnc().to(device)
cube = Cube().to(device)
img_dec = ImgDec().to(device)
aud_dec = AudDec().to(device)

opt = optim.Adam(
    list(text_enc.parameters()) +
    list(cube.parameters()) +
    list(img_dec.parameters()) +
    list(aud_dec.parameters()),
    lr=1e-4
)

mse = nn.MSELoss()
loss_curve = []

# ---------------- PHASE 1: TEXT → IMAGE ----------------
for _ in range(EPOCHS):
    for img, txt, _ in dl:
        img, txt = img.to(device), txt.to(device)
        loss = mse(img_dec(cube(text_enc(txt))), img)
        opt.zero_grad(); loss.backward(); opt.step()
        loss_curve.append(loss.item())

img_mse_before = float(np.mean(loss_curve))

# ---------------- PHASE 2: TEXT → AUDIO ----------------
for _ in range(EPOCHS):
    for _, txt, aud in dl:
        txt, aud = txt.to(device), aud.to(device)
        loss = mse(aud_dec(cube(text_enc(txt))), aud)
        opt.zero_grad(); loss.backward(); opt.step()

# ---------------- RE-EVAL IMAGE ----------------
recon = []
for img, txt, _ in dl:
    img, txt = img.to(device), txt.to(device)
    recon.append(mse(img_dec(cube(text_enc(txt))), img).item())

img_mse_after = float(np.mean(recon))

# ---------------- SAVE ----------------
bench = {
    "ImageMSE_before": img_mse_before,
    "ImageMSE_after": img_mse_after,
    "ForgettingScore": abs(img_mse_after - img_mse_before),
    "LossVariance": float(np.var(loss_curve))
}

with open(SAVE_DIR + "/benchmarks.json", "w") as f:
    json.dump(bench, f, indent=2)

plt.plot(loss_curve)
plt.title("Loss Curve (No Freeze)")
plt.savefig(SAVE_DIR + "/loss_curve.png")
plt.close()

save_reconstruction(
    text_enc, cube, img_dec, dl,
    SAVE_DIR + "/reconstruction.png"
)

save_inference(
    text_enc, cube, img_dec,
    SAVE_DIR + "/inference.png"
)

print("FLICKR100 NO-FREEZE (CORRECT) DONE")

