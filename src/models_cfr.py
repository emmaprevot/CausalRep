# src/models_cfr.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleImageEncoder(nn.Module):
    def __init__(self, in_ch=1, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, feat), nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

class TabularEncoder(nn.Module):
    def __init__(self, in_dim=8, feat=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, feat), nn.ReLU(), nn.Linear(feat, feat))
    def forward(self, x):
        return self.net(x)

class CFRNet(nn.Module):
    """
    Minimal CFR/TARNet-style architecture: shared encoder -> two heads y0,y1
    Optional simple IPM regularizer hook available (MMD or maximum mean discrepancy).
    """
    def __init__(self, img_ch=1, img_feat=128, tab_dim=8, tab_feat=64, hidden=128):
        super().__init__()
        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat=img_feat)
        self.tab_enc = TabularEncoder(in_dim=tab_dim, feat=tab_feat)
        # fused representation
        self.fuse = nn.Sequential(nn.Linear(img_feat + tab_feat, hidden), nn.ReLU())
        # two heads
        self.head0 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.head1 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, img, tab):
        h_img = self.img_enc(img)
        h_tab = self.tab_enc(tab)
        h = torch.cat([h_img, h_tab], dim=1)
        h = self.fuse(h)
        y0 = self.head0(h).squeeze(-1)
        y1 = self.head1(h).squeeze(-1)
        return y0, y1, h