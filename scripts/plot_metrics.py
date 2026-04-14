import json
import os
import matplotlib.pyplot as plt

CKPT_DIR = "ckpts"

metric_files = sorted(
    f for f in os.listdir(CKPT_DIR) if f.startswith("metrics_epoch")
)
assert len(metric_files) > 0, "No metrics files found."

epochs = []
val_site_obs = []
val_site_dis = []
val_loss = []

for mf in metric_files:
    with open(os.path.join(CKPT_DIR, mf), "r") as f:
        m = json.load(f)
    epochs.append(m["epoch"])
    val_site_obs.append(m["val_site_acc_obs"])
    val_site_dis.append(m["val_site_acc_dis"])
    val_loss.append(m["val_loss_out"])

# ---- Plot 1: site leakage ----
plt.figure()
plt.plot(epochs, val_site_obs, marker="o", label="site acc from z_obs")
plt.plot(epochs, val_site_dis, marker="o", label="site acc from z_disease")
plt.axhline(1.0 / 4, linestyle="--", label="chance", alpha=0.5)  # 4 sites
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Site leakage diagnostic")
plt.legend()
plt.tight_layout()
plt.show()

# ---- Plot 2: outcome loss ----
plt.figure()
plt.plot(epochs, val_loss, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Validation outcome loss")
plt.title("Outcome prediction from z_disease")
plt.tight_layout()
plt.show()