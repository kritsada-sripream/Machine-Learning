# step2_k_mean.py
# ขั้นตอนการจัดกลุ่มพฤติกรรมการใช้ไฟฟ้าด้วย K-Means (อ้างอิงวิธีจาก k_mean.py)
# วางโค้ด Step 3 ลงด้านล่างนี้ได้เลยครับ

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 5
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "power_features.csv"))
    # แยกเฉพาะคอลัมน์ตัวเลข 7 ตัว (ไม่เอาคอลัมน์อ้างอิง date และ day_type)
    feature_cols = [c for c in df.columns if c not in ["date", "day_type"]]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("ใช้คุณลักษณะทั้งหมด", len(feature_cols), "ตัว:", feature_cols)

    # 3.1 ปรับสเกลข้อมูลให้ mean = 0, std = 1 (StandardScaler)
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # 3.2 หาจำนวนกลุ่มที่เหมาะสมด้วย Elbow method + Silhouette (k = 2..10)
    print("\n--- Elbow method & Silhouette Score ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # 3.3 เทรน K-Means ที่ k = 5 (แยกพฤติกรรมเชิงลึก 5 รูปแบบ) และ k = 2 (วันใช้ไฟสูง vs ต่ำ)
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km5 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k5 = km5.fit_predict(X)

    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    # 3.4 ลดมิติจาก 7 มิติ เหลือ 2 มิติด้วย PCA เพื่อใช้พล็อตกราฟ
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("สัดส่วนความแปรปรวนที่ PCA อธิบายได้ (PC1, PC2):", pca.explained_variance_ratio_.round(3))

    # บันทึกผลการจัดกลุ่มของแต่ละวัน
    result = df[["date", "day_type"]].copy()
    result["cluster_k5"] = cluster_k5
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # บันทึกจุดศูนย์กลางกลุ่ม (แปลงสเกลกลับเป็นหน่วยจริง kW และ Wh)
    centers = scaler.inverse_transform(km5.cluster_centers_)
    centers = pd.DataFrame(centers, columns=feature_cols).round(2)
    centers.insert(0, "cluster", range(K_MAIN))
    centers["days_count"] = pd.Series(cluster_k5).value_counts().sort_index().values
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nจำนวนวันในแต่ละกลุ่ม (k=5):")
    print(result["cluster_k5"].value_counts().sort_index())
    print("\nค่าเฉลี่ยพฤติกรรมของแต่ละกลุ่ม (หน่วยจริง kW / Wh):")
    print(centers.to_string(index=False))
    print("\nบันทึกไฟล์สำเร็จ -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")