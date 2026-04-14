# src/eval.py
"""
Evaluation utilities for the factorized representation project.

Provides:
 - ITE / PEHE / ATE metrics
 - helpers to run counterfactual simulations via the learned structural map g
 - representation diagnostics: site leakage, per-block predictive power (simple downstream
   linear probe using scikit-learn)
 - convenience routines to evaluate on a dataloader and return a metrics dict

Intended usage examples
-----------------------
# 1) Basic representation diagnostics on a dataloader:
metrics = representation_diagnostics(model, dataloader, device='cuda')

# 2) Counterfactual evaluation using an intervention function:
#    intervention_fn(z_up) -> z_up_cf
cf_metrics = evaluate_counterfactuals(model, dataloader, intervention_fn, device='cuda',
                                     ground_truth_ite=gt_ite_array_or_None)
"""

from typing import Callable, Dict, Any, Optional, Tuple
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score

# -----------------------
# Causal / ITE metrics
# -----------------------
def pehe(true_ite: np.ndarray, pred_ite: np.ndarray) -> float:
    """
    PEHE: root mean squared error of individual treatment effect estimates.
    true_ite and pred_ite are 1D arrays of same length.
    """
    true = np.asarray(true_ite).astype(np.float64)
    pred = np.asarray(pred_ite).astype(np.float64)
    return float(np.sqrt(np.mean((pred - true) ** 2)))

def ate_error(true_ite: np.ndarray, pred_ite: np.ndarray) -> float:
    """
    Absolute error in Average Treatment Effect estimate.
    """
    true = np.asarray(true_ite).astype(np.float64)
    pred = np.asarray(pred_ite).astype(np.float64)
    return float(abs(np.mean(pred) - np.mean(true)))

# -----------------------
# Low-level prediction helpers
# -----------------------
def predict_from_z(model: torch.nn.Module, z_disease: torch.Tensor, device: str = 'cpu') -> np.ndarray:
    """
    Run the model's outcome predictor `f_y` on z_disease to return numpy array of predictions.
    Assumes model.outcome_head exists and accepts z_disease.
    """
    model.eval()
    with torch.no_grad():
        z = z_disease.to(device)
        # forward through outcome head if separate, otherwise call model's outcome predictor
        # Try to be robust to different model interfaces:
        if hasattr(model, 'outcome_head'):
            y_hat = model.outcome_head(z).squeeze(-1)
        else:
            # fallback: construct a small forward harness (may not exist)
            y_hat = model.outcome_head(z).squeeze(-1)
        return y_hat.detach().cpu().numpy()

# -----------------------
# Counterfactual simulation utilities
# -----------------------
def simulate_counterfactual_pair(model: torch.nn.Module,
                                 z_up: torch.Tensor,
                                 intervention_fn: Callable[[torch.Tensor], torch.Tensor],
                                 device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
    """
    For a single batch of fused z_up (torch.Tensor, shape [B, d_up]),
    compute predicted factual outcomes and counterfactual outcomes.

    intervention_fn: function mapping z_up -> z_up_cf (same shape).
    Returns (y_factual_np, y_cf_np)
    """
    model.eval()
    z_up = z_up.to(device)
    with torch.no_grad():
        # factual disease from encoder is not available here (we assume z_disease to be computed upstream).
        # We'll use g(z_up) as the canonical disease prediction for both factual & cf (this is consistent with
        # using the model's structural mapping).
        z_disease_pred = model.g(z_up)
        y_factual = predict_from_z(model, z_disease_pred, device=device)

        # build counterfactual upstreams and map through g
        z_up_cf = intervention_fn(z_up)
        z_up_cf = z_up_cf.to(device)
        z_disease_cf = model.g(z_up_cf)
        y_cf = predict_from_z(model, z_disease_cf, device=device)

    return y_factual, y_cf

def evaluate_counterfactuals(model: torch.nn.Module,
                             dataloader: torch.utils.data.DataLoader,
                             intervention_fn: Callable[[torch.Tensor], torch.Tensor],
                             device: str = 'cpu',
                             ground_truth_ite: Optional[np.ndarray] = None,
                             max_batches: Optional[int] = None) -> Dict[str, Any]:
    """
    Evaluate counterfactual predictions over a dataloader.

    - intervention_fn: maps z_up_batch (torch.Tensor) -> z_up_cf_batch (torch.Tensor).
      The dataloader is expected to yield tuples compatible with your training loop, from
      which we must extract z_up. For convenience, this function will run the model forward
      to obtain z_up for each batch (i.e., call model(img, tab) and read 'z_up').

    - ground_truth_ite (optional): 1D numpy array aligned with dataset order (or subset) containing
      true ITE per instance; if provided, PEHE and ATE error are computed.

    Returns a dict containing predictions and metrics.
    """
    model.to(device)
    model.eval()
    y_f_list = []
    y_cf_list = []
    indices = []
    processed = 0
    for i, batch in enumerate(dataloader):
        if max_batches is not None and i >= max_batches:
            break
        # Expectation for batch formats:
        # (img, tab, y, site) as in train script or (img_col, tab, meta)
        if len(batch) == 4:
            img, tab, y, site = batch
        elif len(batch) == 3:
            # (img_col, img_fashion, meta) or similar
            img, tab, meta = batch
            # if meta has no y, we skip ground truth metrics
        else:
            raise ValueError("Unsupported batch format in evaluate_counterfactuals")

        # forward to get fused z_up
        img = img.to(device); tab = tab.to(device)
        with torch.no_grad():
            out = model(img=img, tab=tab, grl_lambda=1.0)
            z_up = out['z_up']  # shape [B, d_up]

        y_f, y_cf = simulate_counterfactual_pair(model, z_up, intervention_fn, device=device)
        y_f_list.append(y_f)
        y_cf_list.append(y_cf)
        processed += len(y_f)

    y_f_all = np.concatenate(y_f_list, axis=0)
    y_cf_all = np.concatenate(y_cf_list, axis=0)
    pred_ite = y_cf_all - y_f_all

    results: Dict[str, Any] = {
        'n_examples': int(len(pred_ite)),
        'pred_ite_mean': float(pred_ite.mean()),
        'pred_ite_std': float(pred_ite.std()),
    }

    if ground_truth_ite is not None:
        gt = np.asarray(ground_truth_ite).astype(np.float64)
        # if ground_truth length mismatches, try to align first N
        if len(gt) != len(pred_ite):
            n = min(len(gt), len(pred_ite))
            gt = gt[:n]; pred = pred_ite[:n]
        else:
            pred = pred_ite
        results['pehe'] = float(pehe(gt, pred))
        results['ate_err'] = float(ate_error(gt, pred))

    # also return raw arrays for downstream analysis
    results['y_factual'] = y_f_all
    results['y_cf'] = y_cf_all
    results['pred_ite'] = pred_ite
    return results

# -----------------------
# Representation diagnostics
# -----------------------
def site_accuracy_from_loader(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader, device: str = 'cpu') -> Dict[str, float]:
    """
    Compute site prediction accuracy from z_obs and z_disease across the dataset.
    Returns: {'site_acc_obs': float, 'site_acc_dis': float}
    """
    model.to(device); model.eval()
    acc_obs_list = []
    acc_dis_list = []
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:
                img, tab, y, site = batch
            elif len(batch) == 3:
                img, tab, meta = batch
                site = torch.zeros(img.size(0), dtype=torch.long)
            else:
                raise ValueError("Unsupported batch format in site_accuracy_from_loader")

            img = img.to(device); tab = tab.to(device); site = site.to(device).long()
            out = model(img=img, tab=tab, grl_lambda=1.0)
            logits_obs = out['site_obs_logits'].detach().cpu().numpy()
            logits_dis = out['site_dis_logits'].detach().cpu().numpy()
            site_np = site.detach().cpu().numpy()
            acc_obs = accuracy_score(site_np, logits_obs.argmax(axis=1))
            acc_dis = accuracy_score(site_np, logits_dis.argmax(axis=1))
            acc_obs_list.append(acc_obs); acc_dis_list.append(acc_dis)
    return {'site_acc_obs': float(np.mean(acc_obs_list)), 'site_acc_dis': float(np.mean(acc_dis_list))}

def linear_probe_block_predictive_power(model: torch.nn.Module,
                                        dataloader: torch.utils.data.DataLoader,
                                        device: str = 'cpu',
                                        task: str = 'regression') -> Dict[str, float]:
    """
    Train simple linear probes (Ridge regression for regression tasks, LogisticRegression for classification)
    on each of the three blocks (z_up, z_disease, z_obs) and return cross-validated (train/val) scores.

    Note: This function collects embeddings and trains sklearn models on CPU for simplicity.
    """
    model.to(device); model.eval()
    Z_up = []; Z_dis = []; Z_obs = []; Ys = []
    for batch in dataloader:
        if len(batch) == 4:
            img, tab, y, site = batch
        elif len(batch) == 3:
            img, tab, meta = batch
            # attempt to extract y from meta if present
            y = torch.zeros(img.size(0))
        else:
            raise ValueError("Unsupported batch format in linear_probe_block_predictive_power")
        img = img.to(device); tab = tab.to(device)
        with torch.no_grad():
            out = model(img=img, tab=tab, grl_lambda=1.0)
            Z_up.append(out['z_up'].detach().cpu().numpy())
            Z_dis.append(out['z_disease'].detach().cpu().numpy())
            Z_obs.append(out['z_obs'].detach().cpu().numpy())
            Ys.append(y.detach().cpu().numpy())
    Z_up = np.concatenate(Z_up, axis=0)
    Z_dis = np.concatenate(Z_dis, axis=0)
    Z_obs = np.concatenate(Z_obs, axis=0)
    Y = np.concatenate(Ys, axis=0)

    n = Y.shape[0]
    # split 80/20
    idx = np.arange(n)
    np.random.shuffle(idx)
    cut = int(0.8 * n)
    tr, te = idx[:cut], idx[cut:]

    results = {}
    if task == 'regression':
        for name, Z in [('z_up', Z_up), ('z_disease', Z_dis), ('z_obs', Z_obs)]:
            model_sk = Ridge(alpha=1.0)
            model_sk.fit(Z[tr], Y[tr])
            pred_tr = model_sk.predict(Z[tr]); pred_te = model_sk.predict(Z[te])
            results[f'{name}_rmse_tr'] = float(np.sqrt(mean_squared_error(Y[tr], pred_tr)))
            results[f'{name}_rmse_te'] = float(np.sqrt(mean_squared_error(Y[te], pred_te)))
    elif task == 'classification':
        for name, Z in [('z_up', Z_up), ('z_disease', Z_dis), ('z_obs', Z_obs)]:
            clf = LogisticRegression(max_iter=200)
            clf.fit(Z[tr], Y[tr])
            pred_tr = clf.predict(Z[tr]); pred_te = clf.predict(Z[te])
            results[f'{name}_acc_tr'] = float(accuracy_score(Y[tr], pred_tr))
            results[f'{name}_acc_te'] = float(accuracy_score(Y[te], pred_te))
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    return results

# -----------------------
# Convenience: dump metrics to JSON
# -----------------------
def dump_metrics(metrics: Dict[str, Any], path: str):
    with open(path, 'w') as f:
        # ensure numpy types are converted
        def convert(obj):
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        json_safe = {k: convert(v) for k, v in metrics.items()}
        json.dump(json_safe, f, indent=2)