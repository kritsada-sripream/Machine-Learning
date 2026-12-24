# step3_plot_results.py
# ขั้นตอนสร้างกราฟประเมินผลและแสดงพฤติกรรมของแต่ละกลุ่ม
# วางโค้ด Step 4 ลงด้านล่างนี้ได้เลยครับ

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"

CLUSTER_NAMES = {
    0: "C0: Normal Routine (581d)",
    1: "C1: Heavy Laundry (210d)",
    2: "C2: Heavy Cooking (170d)",
    3: "C3: High 24h / Night (43d)",
    4: "C4: Low / Eco Usage (414d)",
}

# โหลดไฟล์ผลลัพธ์จาก Step 3
elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))
clusters = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
centers = pd.read_csv(os.path.join(OUT_DIR, "cluster_centers.csv"))

# 1. กราฟ Elbow Method และ Silhouette Score
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(elbow["k"], elbow["inertia"], marker="o", linewidth=2, color="#1f77b4")
axes[0].axvline(5, color="red", linestyle="--", label="Selected k = 5")
axes[0].set_title("Elbow Method (Inertia vs k)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(elbow["k"], elbow["silhouette"], marker="s", linewidth=2, color="#2ca02c")
axes[1].axvline(5, color="red", linestyle="--", label="Selected k = 5 (0.2345)")
axes[1].axvline(2, color="orange", linestyle=":", label="Coarse k = 2 (0.2701)")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "elbow_silhouette.png"), dpi=150)
plt.close()

# 2. กราฟการกระจายตัว 2 มิติด้วย PCA (เทียบ k = 5 และ k = 2)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for c in sorted(clusters["cluster_k5"].unique()):
    sub = clusters[clusters["cluster_k5"] == c]
    axes[0].scatter(sub["pc1"], sub["pc2"], s=18, alpha=0.7, label=CLUSTER_NAMES[c])
axes[0].set_title("2D PCA Clusters (k = 5 Behavioral Groups)")
axes[0].set_xlabel("Principal Component 1 (47.1%)")
axes[0].set_ylabel("Principal Component 2 (13.9%)")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8.5)

k2_names = {0: "High Usage Days (605d)", 1: "Low Usage Days (813d)"}
for c in sorted(clusters["cluster_k2"].unique()):
    sub = clusters[clusters["cluster_k2"] == c]
    axes[1].scatter(sub["pc1"], sub["pc2"], s=18, alpha=0.7, label=k2_names[c])
axes[1].set_title("2D PCA Clusters (k = 2 High vs Low)")
axes[1].set_xlabel("Principal Component 1 (47.1%)")
axes[1].set_ylabel("Principal Component 2 (13.9%)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pca_clusters.png"), dpi=150)
plt.close()

# 3. กราฟเปรียบเทียบพฤติกรรม 4 ช่วงเวลา และ 3 เครื่องใช้ไฟฟ้าหลักของทั้ง 5 กลุ่ม
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

time_cols = ["morning_power", "day_power", "evening_power", "night_power"]
time_labels = ["Morning\n(06-11)", "Day\n(12-17)", "Evening\n(18-22)", "Night\n(23-05)"]
for _, row in centers.iterrows():
    c = int(row["cluster"])
    axes[0].plot(time_labels, [row[col] for col in time_cols], marker="o", linewidth=2, label=CLUSTER_NAMES[c])
axes[0].set_title("Daily Power Profile by Time of Day (kW)")
axes[0].set_ylabel("Average Active Power (kW)")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8.5)

sub_cols = ["kitchen_wh", "laundry_wh", "ac_heater_wh"]
sub_labels = ["Kitchen\n(Sub 1)", "Laundry\n(Sub 2)", "AC & Water Heater\n(Sub 3)"]
x = np.arange(len(sub_labels))
width = 0.16
for i, (_, row) in enumerate(centers.iterrows()):
    c = int(row["cluster"])
    axes[1].bar(x + (i - 2) * width, [row[col] for col in sub_cols], width=width, label=CLUSTER_NAMES[c])
axes[1].set_xticks(x)
axes[1].set_xticklabels(sub_labels)
axes[1].set_title("Daily Appliance Energy by Sub-Metering (Wh)")
axes[1].set_ylabel("Energy per Day (Wh)")
axes[1].grid(True, axis="y", alpha=0.3)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cluster_profiles.png"), dpi=150)
plt.close()

print("สร้างกราฟสำเร็จครบทั้ง 3 ไฟล์ในโฟลเดอร์ results/:")
print("  1) results/elbow_silhouette.png")
print("  2) results/pca_clusters.png")
print("  3) results/cluster_profiles.png")