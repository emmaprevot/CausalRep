# src/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ====================== GRL (kept for site adversarial) ======================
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


# ====================== Encoders ======================
class SimpleImageEncoder(nn.Module):
    def __init__(self, in_ch=1, feat_dim=512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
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
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Linear(256, feat_dim)
        )

    def forward(self, x):
        return self.net(x)


# ====================== Simplified Heads & Fusion (only up + disease) ======================
class ModalityHeads(nn.Module):
    """Per-modality heads: only z_up and z_disease (z_obs removed)"""
    def __init__(self, in_dim, z_dim=64):
        super().__init__()
        self.up = nn.Linear(in_dim, z_dim)
        self.disease = nn.Linear(in_dim, z_dim)

    def forward(self, h):
        return self.up(h), self.disease(h)


class FusionMLP(nn.Module):
    def __init__(self, in_dim, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, x):
        return self.net(x)


class StructMapG(nn.Module):
    """Causal structural map: z_up → z_disease"""
    def __init__(self, d_up, d_disease, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_up, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d_disease)
        )

    def forward(self, z_up):
        return self.net(z_up)


# ====================== Main Models ======================
class FactorizedRepModel(nn.Module):
    """
    Final version: only z_up (intervenable patient factors) and z_disease (downstream effect).
    Outcome prediction uses ONLY z_disease (SDNet-style pure downstream).
    """
    def __init__(self, tab_in=None, img_ch=1,
                 feat_img=512, feat_tab=128, z_dim=64, num_sites=4):
        super().__init__()

        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat_dim=feat_img) if img_ch else None
        self.tab_enc = TabularEncoder(tab_in, feat_dim=feat_tab) if tab_in else None

        self.img_heads = ModalityHeads(feat_img, z_dim=z_dim) if self.img_enc else None
        self.tab_heads = ModalityHeads(feat_tab, z_dim=z_dim) if self.tab_enc else None

        n_modal = (1 if self.img_enc else 0) + (1 if self.tab_enc else 0)
        fuse_in = z_dim * n_modal

        self.fuse_up = FusionMLP(fuse_in, out_dim=z_dim)
        self.fuse_disease = FusionMLP(fuse_in, out_dim=z_dim)

        # causal map
        self.g = StructMapG(d_up=z_dim, d_disease=z_dim, hidden=128)

        # Outcome prediction uses ONLY z_disease (pure downstream)
        self.z_dim = z_dim
        self.outcome_head = nn.Sequential(
            nn.Linear(self.z_dim, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Site adversarial (kept on z_disease for invariance)
        self.site_head = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU(), nn.Linear(64, num_sites))
        self.grl = GRL(lambd=1.0)

        # Aux upstream reconstruction head (optional, for debugging)
        self.z_up_head = nn.Linear(z_dim, z_dim)

    def forward(self, img=None, tab=None, grl_lambda=1.0):
        up_contrib = []
        disease_contrib = []

        if self.img_enc and img is not None:
            h_img = self.img_enc(img)
            u, d = self.img_heads(h_img)
            up_contrib.append(u)
            disease_contrib.append(d)

        if self.tab_enc and tab is not None:
            h_tab = self.tab_enc(tab)
            u, d = self.tab_heads(h_tab)
            up_contrib.append(u)
            disease_contrib.append(d)

        if not up_contrib:
            raise ValueError("No modality contributions")

        z_up = self.fuse_up(torch.cat(up_contrib, dim=1))
        z_disease = self.fuse_disease(torch.cat(disease_contrib, dim=1))

        # causal prediction
        z_disease_pred = self.g(z_up)

        # outcome = ONLY z_disease
        y_hat = self.outcome_head(z_disease).squeeze(-1)

        # site adversarial (on z_disease)
        site_obs_logits = self.site_head(z_disease)
        self.grl.lambd = grl_lambda
        site_dis_logits = self.site_head(self.grl(z_disease))

        return dict(
            z_up=z_up,
            z_disease=z_disease,
            y_hat=y_hat,
            site_obs_logits=site_obs_logits,
            site_dis_logits=site_dis_logits,
            z_disease_pred=z_disease_pred
        )


class MonolithicRepModel(nn.Module):
    """
    Monolithic baseline with same semantics: total_z sliced into z_up | z_disease.
    Outcome uses ONLY z_disease.
    """
    def __init__(self, tab_in=None, img_ch=1,
                 feat_img=512, feat_tab=128, z_block_dim=64, num_sites=4):
        super().__init__()

        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat_dim=feat_img) if img_ch else None
        self.tab_enc = TabularEncoder(tab_in, feat_dim=feat_tab) if tab_in else None

        self.z_block = z_block_dim
        self.total_z = 2 * z_block_dim   # only up + disease

        if self.img_enc:
            self.img_to_z = nn.Linear(feat_img, self.total_z)
        if self.tab_enc:
            self.tab_to_z = nn.Linear(feat_tab, self.total_z)

        fuse_in = 0
        if self.img_enc: fuse_in += self.total_z
        if self.tab_enc: fuse_in += self.total_z
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, self.total_z),
            nn.ReLU(),
            nn.Linear(self.total_z, self.total_z)
        )

        self.g = StructMapG(d_up=z_block_dim, d_disease=z_block_dim, hidden=128)

        # outcome = ONLY z_disease slice
        self.outcome_head = nn.Sequential(
            nn.Linear(self.z_block, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.site_head = nn.Sequential(nn.Linear(self.z_block, 64), nn.ReLU(), nn.Linear(64, num_sites))
        self.grl = GRL(lambd=1.0)

        self.z_up_head = nn.Linear(self.z_block, self.z_block)  # aux

    def forward(self, img=None, tab=None, grl_lambda=1.0):
        contributions = []
        if self.img_enc and img is not None:
            h_img = self.img_enc(img)
            contributions.append(self.img_to_z(h_img))
        if self.tab_enc and tab is not None:
            h_tab = self.tab_enc(tab)
            contributions.append(self.tab_to_z(h_tab))

        if not contributions:
            raise ValueError("No modality contributions")

        z_total = self.fuse(torch.cat(contributions, dim=1) if len(contributions) > 1 else contributions[0])

        z_up = z_total[:, :self.z_block]
        z_disease = z_total[:, self.z_block:2*self.z_block]

        z_disease_pred = self.g(z_up)
        y_hat = self.outcome_head(z_disease).squeeze(-1)

        site_obs_logits = self.site_head(z_disease)
        self.grl.lambd = grl_lambda
        site_dis_logits = self.site_head(self.grl(z_disease))

        return dict(
            z_up=z_up,
            z_disease=z_disease,
            y_hat=y_hat,
            site_obs_logits=site_obs_logits,
            site_dis_logits=site_dis_logits,
            z_disease_pred=z_disease_pred
        )


class StandardMultiModalModel(nn.Module):
    def __init__(self, tab_in=None, img_ch=1,
                 feat_img=512, feat_tab=128, z_dim=64, num_sites=4):
        super().__init__()

        self.img_enc = SimpleImageEncoder(in_ch=img_ch, feat_dim=feat_img) if img_ch else None
        self.tab_enc = TabularEncoder(tab_in, feat_dim=feat_tab) if tab_in else None

        # NEW: project each modality to z_dim before fusion (fair & standard practice)
        self.img_proj = nn.Linear(feat_img, z_dim) if self.img_enc else None
        self.tab_proj = nn.Linear(feat_tab, z_dim) if self.tab_enc else None

        # Now fuse_in is correct: z_dim per modality
        n_modal = (1 if self.img_enc else 0) + (1 if self.tab_enc else 0)
        fuse_in = z_dim * n_modal
        self.fuse = FusionMLP(fuse_in, out_dim=z_dim)

        self.outcome_head = nn.Sequential(
            nn.Linear(z_dim, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )

        self.site_head = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU(), nn.Linear(64, num_sites))
        self.grl = GRL(lambd=1.0)

        self.z_dim = z_dim

    def forward(self, img=None, tab=None, grl_lambda=1.0):
        contrib = []
        if self.img_enc and img is not None:
            h = self.img_enc(img)
            contrib.append(self.img_proj(h))          # project to z_dim
        if self.tab_enc and tab is not None:
            h = self.tab_enc(tab)
            contrib.append(self.tab_proj(h))          # project to z_dim

        if not contrib:
            raise ValueError("No modality input")

        phi = self.fuse(torch.cat(contrib, dim=1))   # now concat is z_dim * n_modal

        y_hat = self.outcome_head(phi).squeeze(-1)

        site_obs_logits = self.site_head(phi)
        self.grl.lambd = grl_lambda
        site_dis_logits = self.site_head(self.grl(phi))

        return dict(
            z_up=phi,           # dummy
            z_disease=phi,
            y_hat=y_hat,
            site_obs_logits=site_obs_logits,
            site_dis_logits=site_dis_logits,
            z_disease_pred=phi
        )
    
# ====================== Losses ======================
def orthogonality_loss(z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """Penalise cross-covariance between z_up and z_disease"""
    z_a = z_a - z_a.mean(dim=0, keepdim=True)
    z_b = z_b - z_b.mean(dim=0, keepdim=True)
    cov = (z_a.T @ z_b) / (z_a.size(0) - 1)
    return torch.norm(cov, p='fro') ** 2