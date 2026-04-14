# src/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# GRL
class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None

class GRL(nn.Module):
    def __init__(self, lambd=1.0):
        super().__init__()
        self.lambd = lambd
    def forward(self, x):
        return GradientReversalFunction.apply(x, float(self.lambd))

# Encoders / heads / fusion / struct map
class SimpleImageEncoder(nn.Module):
    def __init__(self, in_ch=1, feat_dim=512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch,32,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,128,3,stride=2,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, feat_dim)
    def forward(self, x):
        h = self.conv(x).view(x.size(0), -1)
        return self.fc(h)

class TabularEncoder(nn.Module):
    def __init__(self, input_dim, feat_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, feat_dim)
        )
    def forward(self, x):
        return self.net(x)

class ModalityHeads(nn.Module):
    def __init__(self, in_dim, z_dim=64):
        super().__init__()
        self.up = nn.Linear(in_dim, z_dim)
        self.disease = nn.Linear(in_dim, z_dim)
        self.obs = nn.Linear(in_dim, z_dim)
    def forward(self, h):
        return self.up(h), self.disease(h), self.obs(h)

class FusionMLP(nn.Module):
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, out_dim)
        )
    def forward(self, x): return self.net(x)

class StructMapG(nn.Module):
    def __init__(self, d_up, d_disease, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_up, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d_disease)
        )
    def forward(self, z_up):
        return self.net(z_up)

class FactorizedRepModel(nn.Module):
    def __init__(self, tab_in=None, img_ch=1,
                 feat_img=512, feat_tab=128, z_dim=64, num_sites=4):
        """
        Factorized representation: we keep z_up, z_disease, z_obs each of size z_dim.
        Outcome head now conditions on both z_disease and z_up (concatenated).
        """
        super().__init__()
        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat_dim=feat_img) if img_ch else None
        self.tab_enc = TabularEncoder(tab_in, feat_dim=feat_tab) if tab_in else None
        # per-modality heads produce contributions sized z_dim (we keep same interface)
        self.img_heads = ModalityHeads(feat_img, z_dim=z_dim) if self.img_enc else None
        self.tab_heads = ModalityHeads(feat_tab, z_dim=z_dim) if self.tab_enc else None
        n_modal = (1 if self.img_enc else 0) + (1 if self.tab_enc else 0)
        fuse_in = z_dim * n_modal
        self.fuse_up = FusionMLP(fuse_in, out_dim=z_dim)
        self.fuse_disease = FusionMLP(fuse_in, out_dim=z_dim)
        self.fuse_obs = FusionMLP(fuse_in, out_dim=z_dim)

        # structural map g: z_up -> z_disease_pred
        self.g = StructMapG(d_up=z_dim, d_disease=z_dim, hidden=128)

        # Outcome head now receives [z_disease; z_up] concatenated -> size 2*z_dim
        self.z_dim = z_dim
        self.outcome_head = nn.Sequential(
            nn.Linear(2 * self.z_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # site head uses z_obs as before
        self.site_head = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU(), nn.Linear(64, num_sites))
        self.grl = GRL(lambd=1.0)

        # Aux head for upstream reconstruction (predict U from z_up)
        self.d_up = z_dim  
        self.z_up_head = nn.Linear(self.z_dim, self.d_up)

    def forward(self, img=None, tab=None, grl_lambda=1.0):
        contributions = {'up': [], 'disease': [], 'obs': []}
        if self.img_enc and img is not None:
            h_img = self.img_enc(img)
            u,d,o = self.img_heads(h_img)
            contributions['up'].append(u); contributions['disease'].append(d); contributions['obs'].append(o)
        if self.tab_enc and tab is not None:
            h_tab = self.tab_enc(tab)
            u,d,o = self.tab_heads(h_tab)
            contributions['up'].append(u); contributions['disease'].append(d); contributions['obs'].append(o)

        # fuse per-block contributions
        if len(contributions['up']) == 0:
            raise ValueError("No modality contributions found in FactorizedRepModel forward()")
        z_up = self.fuse_up(torch.cat(contributions['up'], dim=1))
        z_disease = self.fuse_disease(torch.cat(contributions['disease'], dim=1))
        z_obs = self.fuse_obs(torch.cat(contributions['obs'], dim=1))

        # concatenate z_disease and z_up so outcome is conditional on both
        z_cat = torch.cat([z_disease, z_up], dim=1)
        y_hat = self.outcome_head(z_cat).squeeze(-1)

        site_obs_logits = self.site_head(z_obs)
        self.grl.lambd = grl_lambda
        site_dis_logits = self.site_head(self.grl(z_disease))
        z_disease_pred = self.g(z_up)
        return dict(z_up=z_up, z_disease=z_disease, z_obs=z_obs,
                    y_hat=y_hat, site_obs_logits=site_obs_logits,
                    site_dis_logits=site_dis_logits, z_disease_pred=z_disease_pred)


def orthogonality_loss(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """
    Penalize cross-covariance between two latent blocks.
    z_a: (B, D1)
    z_b: (B, D2)
    """
    # center
    z_a = z_a - z_a.mean(dim=0, keepdim=True)
    z_b = z_b - z_b.mean(dim=0, keepdim=True)
    # cross-covariance
    cov = (z_a.T @ z_b) / (z_a.size(0) - 1)
    return torch.norm(cov, p='fro') ** 2

# -----------------------
# Monolithic baseline model 
# -----------------------
class MonolithicRepModel(nn.Module):
    """
    Monolithic baseline: total_z = 3 * z_block. We slice into z_up | z_disease | z_obs.
    Outcome head now conditions on [z_disease, z_up] concatenated (2 * z_block).
    """
    def __init__(self, tab_in=None, img_ch=1, feat_img=512, feat_tab=128, z_block_dim=64, num_sites=4):
        super().__init__()
        # Encoders (reuse)
        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat_dim=feat_img) if img_ch else None
        self.tab_enc = TabularEncoder(tab_in, feat_dim=feat_tab) if tab_in else None

        # single-head modality contribution to full z
        self.z_block = z_block_dim
        self.total_z = 3 * z_block_dim
        if self.img_enc:
            self.img_to_z = nn.Linear(feat_img, self.total_z)
        else:
            self.img_to_z = None
        if self.tab_enc:
            self.tab_to_z = nn.Linear(feat_tab, self.total_z)
        else:
            self.tab_to_z = None

        # small fusion MLP if both modalities present
        fuse_in = 0
        if self.img_enc: fuse_in += self.total_z
        if self.tab_enc: fuse_in += self.total_z
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, self.total_z),
            nn.ReLU(),
            nn.Linear(self.total_z, self.total_z)
        )

        # Outcome head now takes concatenation of z_disease and z_up (2 * z_block)
        self.outcome_head = nn.Sequential(
            nn.Linear(2 * self.z_block, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        # site head uses z_obs
        self.site_head = nn.Sequential(nn.Linear(self.z_block, 128), nn.ReLU(), nn.Linear(128, num_sites))
        self.grl = GRL(lambd=1.0)

        self.z_dim = z_block_dim   

        # structural g from z_up slice -> z_disease slice, for fair comparison
        self.g = StructMapG(d_up=z_block_dim, d_disease=z_block_dim, hidden=128)

    def forward(self, img=None, tab=None, grl_lambda=1.0):
        contributions = []
        if self.img_enc and img is not None:
            h_img = self.img_enc(img)               # feat_img
            z_img = self.img_to_z(h_img)            # total_z
            contributions.append(z_img)
        if self.tab_enc and tab is not None:
            h_tab = self.tab_enc(tab)
            z_tab = self.tab_to_z(h_tab)
            contributions.append(z_tab)
        # concat and fuse
        if len(contributions) == 0:
            raise ValueError("MonolithicRepModel expects at least one modality input.")
        if len(contributions) == 1:
            z_total = contributions[0]
        else:
            z_total = self.fuse(torch.cat(contributions, dim=1))

        # split the total z into virtual blocks so we can compute analogous diagnostics:
        # first z_block -> z_up, next z_block -> z_disease, last z_block -> z_obs
        z_up = z_total[:, :self.z_block]
        z_disease = z_total[:, self.z_block:2*self.z_block]
        z_obs = z_total[:, 2*self.z_block:3*self.z_block]

        # condition outcome on both z_disease and z_up
        z_cat = torch.cat([z_disease, z_up], dim=1)   # (B, 2*z_block)
        y_hat = self.outcome_head(z_cat).squeeze(-1)

        site_obs_logits = self.site_head(z_obs)
        # adversarial site from z_disease via GRL (like factorized model)
        self.grl.lambd = grl_lambda
        site_dis_logits = self.site_head(self.grl(z_disease))

        # g maps from z_up -> z_disease_pred (for counterfactuals)
        z_disease_pred = self.g(z_up)

        return dict(z_up=z_up, z_disease=z_disease, z_obs=z_obs,
                    y_hat=y_hat,
                    site_obs_logits=site_obs_logits,
                    site_dis_logits=site_dis_logits,
                    z_disease_pred=z_disease_pred)