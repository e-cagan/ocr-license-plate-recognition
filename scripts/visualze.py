import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CSV_PATH = "results/results.csv"
OUT_PATH = "results/plots.png"

df = pd.read_csv(CSV_PATH)

fig, axs = plt.subplots(2, 2, figsize=(14, 10))
axs = axs.ravel()

# 1) Train & Val Loss
axs[0].plot(df["epoch"], df["train/box_loss"], label="train/box_loss")
axs[0].plot(df["epoch"], df["val/box_loss"], label="val/box_loss")
axs[0].plot(df["epoch"], df["train/cls_loss"], label="train/cls_loss")
axs[0].plot(df["epoch"], df["val/cls_loss"], label="val/cls_loss")
axs[0].set_title("Loss curves")
axs[0].set_xlabel("Epoch")
axs[0].set_ylabel("Loss")
axs[0].legend()
axs[0].grid(True)

# 2) Precision & Recall
axs[1].plot(df["epoch"], df["metrics/precision(B)"], label="Precision")
axs[1].plot(df["epoch"], df["metrics/recall(B)"], label="Recall")
axs[1].set_title("Precision & Recall")
axs[1].set_xlabel("Epoch")
axs[1].set_ylabel("Score")
axs[1].legend()
axs[1].grid(True)

# 3) mAP@50 and mAP@50-95
axs[2].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP50")
axs[2].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP50-95")
axs[2].set_title("mAP curves")
axs[2].set_xlabel("Epoch")
axs[2].set_ylabel("Score")
axs[2].legend()
axs[2].grid(True)

# 4) Total loss (train vs val)
axs[3].plot(df["epoch"], df["train/box_loss"]+df["train/cls_loss"]+df["train/dfl_loss"], label="train/total")
axs[3].plot(df["epoch"], df["val/box_loss"]+df["val/cls_loss"]+df["val/dfl_loss"], label="val/total")
axs[3].set_title("Total Loss")
axs[3].set_xlabel("Epoch")
axs[3].set_ylabel("Loss")
axs[3].legend()
axs[3].grid(True)

plt.tight_layout()
Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT_PATH, dpi=300)
plt.close()

print(f"Saved -> {OUT_PATH}")
