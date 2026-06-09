"""
从 TensorBoard event files 中提取训练指标，保存为 CSV 和生成可视化图
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# 设置中文字体
plt.rcParams['font.family'] = ['Arial Unicode MS', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

LOG_DIR = "outputs/logs"
OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 找到最大的event file (主训练run)
event_files = sorted(
    [os.path.join(LOG_DIR, f) for f in os.listdir(LOG_DIR) if f.startswith("events")],
    key=os.path.getsize,
    reverse=True
)

print(f"Found {len(event_files)} event files")
for ef in event_files:
    print(f"  {ef} ({os.path.getsize(ef)} bytes)")

# 使用最大的event file
ea = EventAccumulator(event_files[0])
ea.Reload()

# 查看所有可用的标签
print("\nAvailable scalar tags:")
for tag in ea.Tags()["scalars"]:
    print(f"  {tag}")

# 提取所有指标
metrics = {}
for tag in ea.Tags()["scalars"]:
    events = ea.Scalars(tag)
    metrics[tag] = {
        "steps": [e.step for e in events],
        "values": [e.value for e in events],
    }

# 保存为 CSV
csv_path = os.path.join(OUTPUT_DIR, "training_metrics.csv")
all_steps = metrics["train/loss"]["steps"]
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    header = ["epoch"] + list(metrics.keys())
    writer.writerow(header)
    for i, step in enumerate(all_steps):
        row = [step]
        for tag in metrics.keys():
            if i < len(metrics[tag]["values"]):
                row.append(f"{metrics[tag]['values'][i]:.6f}")
            else:
                row.append("")
        writer.writerow(row)

print(f"\nMetrics saved to {csv_path}")

# ===================== 绘图 =====================

# 图1: 训练/验证总Loss曲线
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
epochs_t = metrics["train/loss"]["steps"]
train_loss = metrics["train/loss"]["values"]
val_loss = metrics["val/loss"]["values"]

ax.plot(epochs_t, train_loss, 'b-', linewidth=2, label='Train Loss', alpha=0.8)
ax.plot(epochs_t, val_loss, 'r-', linewidth=2, label='Val Loss', alpha=0.8)
ax.set_xlabel('Epoch', fontsize=14)
ax.set_ylabel('Total Loss', fontsize=14)
ax.set_title('Training and Validation Loss Curve', fontsize=16)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: loss_curve.png")

# 图2: 重建损失 + KL损失 分开看
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# 重建损失
ax1.plot(epochs_t, metrics["train/recon_loss"]["values"], 'b-', linewidth=2, label='Train Recon Loss', alpha=0.8)
ax1.plot(epochs_t, metrics["val/recon_loss"]["values"], 'r-', linewidth=2, label='Val Recon Loss', alpha=0.8)
ax1.set_xlabel('Epoch', fontsize=14)
ax1.set_ylabel('Reconstruction Loss (Weighted MSE)', fontsize=14)
ax1.set_title('Reconstruction Loss', fontsize=16)
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')

# KL损失
ax2.plot(epochs_t, metrics["train/kl_loss"]["values"], 'g-', linewidth=2, label='Train KL Loss', alpha=0.8)
ax2.plot(epochs_t, metrics["val/kl_loss"]["values"], 'm-', linewidth=2, label='Val KL Loss', alpha=0.8)
ax2.set_xlabel('Epoch', fontsize=14)
ax2.set_ylabel('KL Divergence', fontsize=14)
ax2.set_title('KL Divergence Loss', fontsize=16)
ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "recon_kl_loss.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: recon_kl_loss.png")

# 图3: Beta schedule + Learning rate
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.plot(metrics["params/beta"]["steps"], metrics["params/beta"]["values"], 'k-', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=14)
ax1.set_ylabel('Beta (KL Weight)', fontsize=14)
ax1.set_title('Beta Warmup Schedule', fontsize=16)
ax1.grid(True, alpha=0.3)

ax2.plot(metrics["params/lr"]["steps"], metrics["params/lr"]["values"], 'k-', linewidth=2)
ax2.set_xlabel('Epoch', fontsize=14)
ax2.set_ylabel('Learning Rate', fontsize=14)
ax2.set_title('Cosine Annealing LR Schedule', fontsize=16)
ax2.grid(True, alpha=0.3)
ax2.set_yscale('log')

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "schedule.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: schedule.png")

# 图4: 综合概览图
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 左上: Total loss
axes[0, 0].plot(epochs_t, train_loss, 'b-', linewidth=2, label='Train', alpha=0.8)
axes[0, 0].plot(epochs_t, val_loss, 'r-', linewidth=2, label='Val', alpha=0.8)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Total Loss')
axes[0, 0].set_title('(a) Total Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_yscale('log')

# 右上: Recon loss
axes[0, 1].plot(epochs_t, metrics["train/recon_loss"]["values"], 'b-', linewidth=2, label='Train', alpha=0.8)
axes[0, 1].plot(epochs_t, metrics["val/recon_loss"]["values"], 'r-', linewidth=2, label='Val', alpha=0.8)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Recon Loss')
axes[0, 1].set_title('(b) Reconstruction Loss (Weighted MSE)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_yscale('log')

# 左下: KL loss
axes[1, 0].plot(epochs_t, metrics["train/kl_loss"]["values"], 'g-', linewidth=2, label='Train KL', alpha=0.8)
axes[1, 0].plot(epochs_t, metrics["val/kl_loss"]["values"], 'm-', linewidth=2, label='Val KL', alpha=0.8)
# 叠加 beta
ax_beta = axes[1, 0].twinx()
ax_beta.plot(metrics["params/beta"]["steps"], metrics["params/beta"]["values"], 'k--', linewidth=1.5, label='Beta', alpha=0.5)
ax_beta.set_ylabel('Beta', color='gray')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('KL Divergence')
axes[1, 0].set_title('(c) KL Divergence + Beta Schedule')
axes[1, 0].legend(loc='upper left')
ax_beta.legend(loc='upper right')
axes[1, 0].grid(True, alpha=0.3)

# 右下: Learning rate
axes[1, 1].plot(metrics["params/lr"]["steps"], metrics["params/lr"]["values"], 'k-', linewidth=2)
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Learning Rate')
axes[1, 1].set_title('(d) Cosine Annealing LR')
axes[1, 1].grid(True, alpha=0.3)

fig.suptitle('CVAE Training Overview (80 Epochs)', fontsize=18, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "training_overview.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: training_overview.png")

# 打印关键数值
print("\n" + "=" * 60)
print("Training Summary")
print("=" * 60)
print(f"Total epochs: {len(epochs_t)}")
print(f"Initial train loss: {train_loss[0]:.6f}")
print(f"Final train loss:   {train_loss[-1]:.6f}")
print(f"Initial val loss:   {val_loss[0]:.6f}")
print(f"Final val loss:     {val_loss[-1]:.6f}")
print(f"Best val loss:      {min(val_loss):.6f} (epoch {epochs_t[np.argmin(val_loss)]})")
print(f"Final recon loss:   {metrics['train/recon_loss']['values'][-1]:.6f}")
print(f"Final KL loss:      {metrics['train/kl_loss']['values'][-1]:.2f}")
print(f"Final beta:         {metrics['params/beta']['values'][-1]:.6f}")
print(f"Final LR:           {metrics['params/lr']['values'][-1]:.2e}")
print("=" * 60)
