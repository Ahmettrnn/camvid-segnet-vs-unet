# %% [markdown]
# # Urban Road Scene Segmentation with Convolutional Encoder-Decoders
# **CS4011 – Introduction to Deep Learning · Project 14**
#
# SegNet vs U-Net on CamVid (SegNet tutorial distribution), same resolution (352×480),
# same 11-class mapping, void pixels (label 11) ignored in training and evaluation.
#
# **Colab:** Runtime → Change runtime type → **T4 GPU**, then run all cells in order.
# Outputs (checkpoints, figures, tables) are saved to `OUT_DIR` (Google Drive by default).

# %% [markdown]
# ## 0. Setup

# %%
import os, json, time, random, subprocess, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt

IN_COLAB = 'google.colab' in str(get_ipython()) if 'get_ipython' in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT_DIR = '/content/drive/MyDrive/camvid_project'
    DATA_ROOT = '/content/SegNet-Tutorial/CamVid'
else:
    OUT_DIR = './outputs'
    DATA_ROOT = './SegNet-Tutorial/CamVid'
os.makedirs(OUT_DIR, exist_ok=True)

# Download CamVid (SegNet tutorial distribution) – only the CamVid folder (~100 MB)
if not os.path.isdir(DATA_ROOT):
    repo = os.path.dirname(DATA_ROOT)
    subprocess.run(['git', 'clone', '-q', '--depth', '1', '--filter=blob:none', '--sparse',
                    'https://github.com/alexgkendall/SegNet-Tutorial', repo], check=True)
    subprocess.run(['git', '-C', repo, 'sparse-checkout', 'set', 'CamVid'], check=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', DEVICE)

# %% [markdown]
# ## 1. Shared configuration (identical for both models)

# %%
CFG = dict(
    height=352, width=480,     # 360 is not divisible by 2^5 (SegNet) / 2^4 (U-Net) -> 352
    num_classes=11, void=11,
    batch_size=4, epochs=60, lr=1e-3, weight_decay=1e-4,
    use_class_weights=False,   # experiment: True = median-frequency balancing
    seed=42, num_workers=2,
)
CLASSES = ['Sky', 'Building', 'Pole', 'Road', 'Pavement', 'Tree',
           'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist']
PALETTE = np.array([[128,128,128],[128,0,0],[192,192,128],[128,64,128],[60,40,222],
                    [128,128,0],[192,128,128],[64,64,128],[64,0,128],[64,64,0],
                    [0,128,192],[0,0,0]], dtype=np.uint8)   # last = void (black)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed(CFG['seed'])
json.dump(CFG, open(f'{OUT_DIR}/config.json', 'w'), indent=2)

# %% [markdown]
# ## 2. Dataset & preprocessing
# Supplied splits are kept as they are (train / val / test txt files).

# %%
def read_split(split):
    pairs = []
    for line in open(f'{DATA_ROOT}/{split}.txt'):
        img, ann = line.split()
        pairs.append((f'{DATA_ROOT}/{split}/{os.path.basename(img)}',
                      f'{DATA_ROOT}/{split}annot/{os.path.basename(ann)}'))
    return pairs

def to_tensor(img):                      # PIL RGB -> normalized CHW float tensor
    a = (np.asarray(img, dtype=np.float32) / 255. - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())

class CamVid(Dataset):
    def __init__(self, split, augment=False):
        self.pairs, self.augment = read_split(split), augment
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = Image.open(ip).convert('RGB').resize((CFG['width'], CFG['height']), Image.BILINEAR)
        msk = Image.open(mp).resize((CFG['width'], CFG['height']), Image.NEAREST)
        img, msk = np.asarray(img), np.asarray(msk).copy()
        if self.augment:
            if random.random() < 0.5:                       # horizontal flip (image + mask)
                img, msk = img[:, ::-1], msk[:, ::-1]
            if random.random() < 0.5:                       # brightness / contrast jitter
                a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return to_tensor(img), torch.from_numpy(msk.astype(np.int64).copy()), os.path.basename(ip)

train_ds, val_ds, test_ds = CamVid('train', True), CamVid('val'), CamVid('test')
print('train/val/test:', len(train_ds), len(val_ds), len(test_ds))
mk = lambda ds, sh: DataLoader(ds, batch_size=CFG['batch_size'], shuffle=sh,
                               num_workers=CFG['num_workers'], pin_memory=True)
train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

# %% [markdown]
# ### Class distribution (for the Dataset slide) and median-frequency weights

# %%
def class_pixel_counts(split):
    counts = np.zeros(CFG['num_classes'] + 1, np.int64)
    for _, mp in read_split(split):
        counts += np.bincount(np.asarray(Image.open(mp)).ravel(), minlength=CFG['num_classes'] + 1)[:CFG['num_classes'] + 1]
    return counts

counts = class_pixel_counts('train')
freq = counts[:11] / counts[:11].sum()
median_freq_w = np.median(freq) / freq
print('void share in train: %.2f%%' % (100 * counts[11] / counts.sum()))

plt.figure(figsize=(9, 3.5))
plt.bar(CLASSES, 100 * freq, color=PALETTE[:11] / 255.)
plt.ylabel('% of labelled pixels'); plt.xticks(rotation=40, ha='right')
plt.title('CamVid train – class pixel distribution'); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/class_distribution.png', dpi=150); plt.show()

def colorize(m): return PALETTE[np.asarray(m)]
def denorm(t): return np.clip((t.permute(1, 2, 0).cpu().numpy() * STD + MEAN), 0, 1)

fig, ax = plt.subplots(2, 4, figsize=(14, 5))
for k in range(4):
    x, y, n = CamVid('train')[k * 80]
    ax[0, k].imshow(denorm(x)); ax[0, k].set_title(n, fontsize=8)
    ax[1, k].imshow(colorize(y))
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/samples.png', dpi=150); plt.show()

# %% [markdown]
# ## 3. Models
# **SegNet**: VGG16-BN encoder (13 conv layers, 5 pooling stages). Max-pooling *indices* are stored
# and reused by `MaxUnpool2d` in the decoder (no skip feature maps, memory-efficient).
#
# **U-Net**: 4-level encoder–decoder; encoder *feature maps* are concatenated to the decoder
# (skip connections), which helps recover fine detail and boundaries.

# %%
def cbr(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

class SegNet(nn.Module):
    CFG_ENC = [[64, 64], [128, 128], [256, 256, 256], [512, 512, 512], [512, 512, 512]]
    def __init__(self, n_classes=11, pretrained=False):
        super().__init__()
        self.enc, c = nn.ModuleList(), 3
        for stage in self.CFG_ENC:
            layers = []
            for o in stage: layers += cbr(c, o); c = o
            self.enc.append(nn.Sequential(*layers))
        # decoder mirrors the encoder (deepest stage first); channel path of each stage:
        CFG_DEC = [[512, 512, 512, 512], [512, 512, 512, 256], [256, 256, 256, 128],
                   [128, 128, 64], [64, 64]]
        self.dec = nn.ModuleList()
        for path in CFG_DEC:
            layers = []
            for i, o in zip(path[:-1], path[1:]): layers += cbr(i, o)
            self.dec.append(nn.Sequential(*layers))
        self.classifier = nn.Conv2d(64, n_classes, 1)
        self.pool = nn.MaxPool2d(2, 2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(2, 2)
        if pretrained: self._load_vgg16_bn()

    def _load_vgg16_bn(self):                                   # optional transfer learning
        from torchvision.models import vgg16_bn, VGG16_BN_Weights
        src = [m for m in vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features
               if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        dst = [m for m in self.enc.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        for s, d in zip(src, dst): d.load_state_dict(s.state_dict(), strict=False)

    def forward(self, x):
        idx, sizes = [], []
        for e in self.enc:
            x = e(x); sizes.append(x.size()); x, i = self.pool(x); idx.append(i)
        for d, i, s in zip(self.dec, idx[::-1], sizes[::-1]):
            x = d(self.unpool(x, i, output_size=s))
        return self.classifier(x)

class UNet(nn.Module):
    def __init__(self, n_classes=11, base=64):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.downs, c = nn.ModuleList(), 3
        for o in ch:
            self.downs.append(nn.Sequential(*cbr(c, o), *cbr(o, o))); c = o
        self.ups, self.up_convs = nn.ModuleList(), nn.ModuleList()
        for o in ch[-2::-1]:
            self.ups.append(nn.ConvTranspose2d(c, o, 2, stride=2))
            self.up_convs.append(nn.Sequential(*cbr(2 * o, o), *cbr(o, o))); c = o
        self.classifier = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        skips = []
        for k, d in enumerate(self.downs):
            x = d(x)
            if k < len(self.downs) - 1: skips.append(x); x = F.max_pool2d(x, 2)
        for up, uc, s in zip(self.ups, self.up_convs, skips[::-1]):
            x = uc(torch.cat([up(x), s], dim=1))
        return self.classifier(x)

def n_params(m): return sum(p.numel() for p in m.parameters()) / 1e6
for M in (SegNet, UNet):
    m = M(); out = m(torch.zeros(1, 3, CFG['height'], CFG['width']))
    print(f'{M.__name__}: {n_params(m):.1f} M params, output {tuple(out.shape)}')

# %% [markdown]
# ## 4. Metrics: confusion matrix → per-class IoU, mIoU, pixel accuracy (void ignored)

# %%
def update_cm(cm, pred, target, n=11, void=11):
    keep = target != void
    cm += torch.bincount(target[keep] * n + pred[keep], minlength=n * n).reshape(n, n).cpu()
    return cm

def scores(cm):
    cm = cm.double()
    tp = cm.diag(); iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
    return dict(iou=iou.numpy(), miou=iou.mean().item(),
                pixel_acc=(tp.sum() / cm.sum()).item(),
                class_acc=(tp / cm.sum(1).clamp(min=1)).mean().item())

# %% [markdown]
# ## 5. Training loop (shared by both models)

# %%
def run_epoch(model, dl, crit, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    cm, tot, n = torch.zeros(11, 11, dtype=torch.long), 0., 0
    with torch.set_grad_enabled(train):
        for x, y, _ in dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, enabled=DEVICE == 'cuda'):
                logits = model(x); loss = crit(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); n += x.size(0)
            cm = update_cm(cm, logits.argmax(1), y)
    s = scores(cm); s['loss'] = tot / n
    return s

def train_model(name, model):
    set_seed(CFG['seed'])
    model = model.to(DEVICE)
    w = torch.tensor(median_freq_w, dtype=torch.float32, device=DEVICE) if CFG['use_class_weights'] else None
    crit = nn.CrossEntropyLoss(weight=w, ignore_index=CFG['void'])
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG['epochs'])
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    hist, best = {k: [] for k in ['train_loss', 'val_loss', 'train_miou', 'val_miou']}, -1
    for ep in range(1, CFG['epochs'] + 1):
        t0 = time.time()
        tr = run_epoch(model, train_dl, crit, opt, scaler)
        va = run_epoch(model, val_dl, crit)
        sched.step()
        for k, v in [('train_loss', tr['loss']), ('val_loss', va['loss']),
                     ('train_miou', tr['miou']), ('val_miou', va['miou'])]: hist[k].append(v)
        if va['miou'] > best:
            best = va['miou']; torch.save(model.state_dict(), f'{OUT_DIR}/{name}_best.pt')
        print(f'{name} ep {ep:3d} | loss {tr["loss"]:.3f}/{va["loss"]:.3f} | '
              f'mIoU {tr["miou"]:.3f}/{va["miou"]:.3f} | best {best:.3f} | {time.time()-t0:.0f}s')
        json.dump(hist, open(f'{OUT_DIR}/{name}_history.json', 'w'))
    return hist

# %% [markdown]
# ## 6. Train SegNet (Person A) and U-Net (Person B)
# Each takes roughly 40–70 min on a T4. You can run them in two separate Colab sessions;
# both write to the same Drive folder.

# %%
TRAIN_SEGNET = True
if TRAIN_SEGNET: hist_segnet = train_model('segnet', SegNet(pretrained=False))

# %%
TRAIN_UNET = True
if TRAIN_UNET: hist_unet = train_model('unet', UNet())

# %% [markdown]
# ## 7. Training / validation curves

# %%
H = {n: json.load(open(f'{OUT_DIR}/{n}_history.json')) for n in ['segnet', 'unet']}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for n, h in H.items():
    ax[0].plot(h['train_loss'], label=f'{n} train'); ax[0].plot(h['val_loss'], '--', label=f'{n} val')
    ax[1].plot(h['train_miou'], label=f'{n} train'); ax[1].plot(h['val_miou'], '--', label=f'{n} val')
ax[0].set(title='Loss', xlabel='epoch'); ax[1].set(title='mIoU', xlabel='epoch')
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/curves.png', dpi=150); plt.show()

# %% [markdown]
# ## 8. Test-set evaluation (best checkpoint by val mIoU)

# %%
def load(name):
    m = SegNet() if name == 'segnet' else UNet()
    m.load_state_dict(torch.load(f'{OUT_DIR}/{name}_best.pt', map_location=DEVICE))
    return m.to(DEVICE).eval()

@torch.no_grad()
def evaluate(model):
    cm, per_img, t = torch.zeros(11, 11, dtype=torch.long), [], 0.
    for x, y, names in test_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        if DEVICE == 'cuda': torch.cuda.synchronize()
        t0 = time.time(); p = model(x).argmax(1)
        if DEVICE == 'cuda': torch.cuda.synchronize()
        t += time.time() - t0
        cm = update_cm(cm, p, y)
        for k in range(len(names)):
            c = update_cm(torch.zeros(11, 11, dtype=torch.long), p[k:k+1], y[k:k+1])
            present = (c.sum(1) > 0)
            per_img.append((names[k], scores(c)['iou'][present.numpy()].mean()))
    s = scores(cm); s['cm'] = cm.numpy(); s['per_img'] = per_img
    s['ms_per_img'] = 1000 * t / len(test_ds)
    return s

models = {n: load(n) for n in ['segnet', 'unet']}
R = {n: evaluate(m) for n, m in models.items()}

rows = [['Class', 'SegNet IoU', 'U-Net IoU']] + \
       [[c, f'{R["segnet"]["iou"][k]:.3f}', f'{R["unet"]["iou"][k]:.3f}'] for k, c in enumerate(CLASSES)] + \
       [['mIoU', f'{R["segnet"]["miou"]:.3f}', f'{R["unet"]["miou"]:.3f}'],
        ['Pixel accuracy', f'{R["segnet"]["pixel_acc"]:.3f}', f'{R["unet"]["pixel_acc"]:.3f}'],
        ['Mean class accuracy', f'{R["segnet"]["class_acc"]:.3f}', f'{R["unet"]["class_acc"]:.3f}'],
        ['Params (M)', f'{n_params(models["segnet"]):.1f}', f'{n_params(models["unet"]):.1f}'],
        ['Inference (ms/img)', f'{R["segnet"]["ms_per_img"]:.1f}', f'{R["unet"]["ms_per_img"]:.1f}']]
csv.writer(open(f'{OUT_DIR}/results_table.csv', 'w', newline='')).writerows(rows)
for r in rows: print(f'{r[0]:<22}{r[1]:>12}{r[2]:>12}')

x = np.arange(11)
plt.figure(figsize=(11, 4))
plt.bar(x - .2, R['segnet']['iou'], .4, label=f'SegNet (mIoU {R["segnet"]["miou"]:.3f})')
plt.bar(x + .2, R['unet']['iou'], .4, label=f'U-Net (mIoU {R["unet"]["miou"]:.3f})')
plt.xticks(x, CLASSES, rotation=40, ha='right'); plt.ylabel('IoU'); plt.legend(); plt.grid(axis='y', alpha=.3)
plt.title('Per-class IoU on CamVid test'); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/per_class_iou.png', dpi=150); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
for a, n in zip(ax, ['segnet', 'unet']):
    cmn = R[n]['cm'] / np.maximum(R[n]['cm'].sum(1, keepdims=True), 1)
    a.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    a.set_xticks(x); a.set_yticks(x); a.set_xticklabels(CLASSES, rotation=60, ha='right'); a.set_yticklabels(CLASSES)
    for i in range(11):
        for j in range(11):
            a.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=6,
                   color='white' if cmn[i, j] > .5 else 'black')
    a.set(title=f'{n} – row-normalised confusion matrix', xlabel='Predicted', ylabel='True')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/confusion_matrices.png', dpi=150); plt.show()

# %% [markdown]
# ## 9. Error analysis
# ### 9a. Best and worst test images (by per-image mIoU of U-Net), both models side by side

# %%
@torch.no_grad()
def predict(model, x): return model(x.unsqueeze(0).to(DEVICE)).argmax(1)[0].cpu().numpy()

name_to_idx = {os.path.basename(p[0]): i for i, p in enumerate(test_ds.pairs)}
ranked = sorted(R['unet']['per_img'], key=lambda t: t[1])
picks = [('worst', n, s) for n, s in ranked[:3]] + [('best', n, s) for n, s in ranked[-3:]]

fig, ax = plt.subplots(len(picks), 4, figsize=(16, 3 * len(picks)))
for r, (tag, n, s) in enumerate(picks):
    xx, yy, _ = test_ds[name_to_idx[n]]
    for c, (img, t) in enumerate([(denorm(xx), f'{tag}: {n}'), (colorize(yy), 'ground truth'),
                                  (colorize(predict(models['segnet'], xx)), 'SegNet'),
                                  (colorize(predict(models['unet'], xx)), f'U-Net (img mIoU {s:.2f})')]):
        ax[r, c].imshow(img); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis('off')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/best_worst_examples.png', dpi=120); plt.show()

# %% [markdown]
# ### 9b. Errors near object boundaries
# Pixels within `BAND` px of a label boundary vs. interior pixels.

# %%
BAND = 3
@torch.no_grad()
def boundary_accuracy(model):
    acc = {'boundary': [0, 0], 'interior': [0, 0]}
    for x, y, _ in test_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        p = model(x).argmax(1)
        yf = y.float().unsqueeze(1)
        mx = F.max_pool2d(yf, 2 * BAND + 1, 1, BAND); mn = -F.max_pool2d(-yf, 2 * BAND + 1, 1, BAND)
        edge = (mx != mn).squeeze(1); valid = y != CFG['void']
        for k, m in [('boundary', edge & valid), ('interior', ~edge & valid)]:
            acc[k][0] += (p[m] == y[m]).sum().item(); acc[k][1] += m.sum().item()
    return {k: v[0] / v[1] for k, v in acc.items()}

BA = {n: boundary_accuracy(m) for n, m in models.items()}
for n, b in BA.items(): print(f'{n}: boundary acc {b["boundary"]:.3f} | interior acc {b["interior"]:.3f}')
json.dump({'boundary': BA, 'miou': {n: R[n]['miou'] for n in R}}, open(f'{OUT_DIR}/summary.json', 'w'), indent=2)

# %% [markdown]
# ### 9c. Error map on one challenging image (red = wrong pixel, void excluded)

# %%
n = ranked[0][0]; xx, yy, _ = test_ds[name_to_idx[n]]; yy = yy.numpy()
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].imshow(denorm(xx)); ax[0].set_title(n)
for a, m in zip(ax[1:], ['segnet', 'unet']):
    p = predict(models[m], xx); err = (p != yy) & (yy != 11)
    over = denorm(xx).copy(); over[err] = [1, 0, 0]
    a.imshow(over); a.set_title(f'{m} errors ({100*err.mean():.1f}% of pixels)')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/error_map.png', dpi=120); plt.show()
