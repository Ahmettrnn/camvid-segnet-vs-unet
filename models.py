"""SegNet and U-Net definitions (same code as in the notebook)."""
import torch, torch.nn as nn, torch.nn.functional as F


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
