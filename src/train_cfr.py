# src/train_cfr.py
import argparse, os, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from src.data.variant_mnist import VariantMNIST, ToyVariantMNISTLoader
from src.models_cfr import CFRNet
import numpy as np

def train(cfg):
    device = cfg['device']
    print("Loading dataset...")
    ds = VariantMNIST(
        root=cfg.get('data_root', 'data'),
        split='train',
        n_samples=int(cfg.get('n_train', 2000)),
        rng_seed=int(cfg.get('seed', 42)),
        d_up=int(cfg.get('d_up', 4)),
        upstream_dim=int(cfg.get('upstream_dim', 0)),
        alpha=float(cfg.get('alpha', cfg.get('treatment_alpha', 1.0))),
        noise_std=float(cfg.get('noise_std', 0.1)),
        hetero_ite=bool(cfg.get('hetero_ite', False))
    )

    # IMPORTANT: include_treatment=True and use_flat_tab=False
    train_ds = ToyVariantMNISTLoader(
        ds,
        use_flat_tab=False,
        include_treatment=True
    )

    loader = DataLoader(
        train_ds,
        batch_size=cfg.get('batch_size', 128),
        shuffle=True,
        num_workers=0
    )
    model = CFRNet(img_ch=3,
                   img_feat=int(cfg.get('img_feat', 128)),
                   tab_dim=ds.U.shape[1] + 1,
                   tab_feat=int(cfg.get('tab_feat', 64))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    best_loss = 1e9
    os.makedirs(cfg['ckpt_dir'], exist_ok=True)
    print("Starting training...")
    for epoch in range(cfg['epochs']):
        model.train()
        losses = []
        for batch in loader:
            img, tab, y, site, U, T, ite = batch
            img = img.to(device); tab = tab.to(device); y = y.to(device); T = T.to(device)
            # forward
            y0, y1, h = model(img, tab)
            # factual loss: select head based on T
            y_pred = torch.where(T.view(-1,1)==1.0, y1.unsqueeze(-1), y0.unsqueeze(-1)).squeeze(-1)
            loss = F.mse_loss(y_pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        mean_loss = float(np.mean(losses))
        print(f"Epoch {epoch} loss {mean_loss:.4f}")
        # save checkpoint
        ckpt = {'model_state': model.state_dict(), 'cfg': cfg}
        torch.save(ckpt, os.path.join(cfg['ckpt_dir'], f'cfr_epoch{epoch}.pth'))
    print("Training finished")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--ckpt_dir', default='ckpts/cfr')
    parser.add_argument('--n_train', type=int, default=2000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--img_feat', type=int, default=128)
    parser.add_argument('--tab_feat', type=int, default=64)
    parser.add_argument('--upstream_dim', type=int, default=0)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--noise_std', type=float, default=0.1)
    args = parser.parse_args()
    cfg = vars(args)
    train(cfg)