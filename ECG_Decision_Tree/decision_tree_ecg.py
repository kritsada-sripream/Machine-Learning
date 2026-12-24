import os
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# ค่าพารามิเตอร์สำหรับปรับจูนโมเดล (Hyperparameters)
TEST_SIZE = 0.2
RANDOM_STATE = 42
CRITERION = "gini"          # เลือกได้ระหว่าง "gini" หรือ "entropy"
MAX_DEPTH = 5               # ความลึกสูงสุดของต้นไม้ (None = ไม่จำกัดความลึก)
MIN_SAMPLES_SPLIT = 2       # จำนวนข้อมูลขั้นต่ำในการแตกกิ่ง
MIN_SAMPLES_LEAF = 1        # จำนวนข้อมูลขั้นต่ำในใบสุดท้าย

# ดาวน์โหลดชุดข้อมูล ECG จาก Kaggle
path = kagglehub.dataset_download("akki2703/ecg-of-cardiac-ailments-dataset")
print("Path to dataset files:", path)
print("Files in folder:", os.listdir(path))

# โหลดไฟล์ CSV และแยกคุณลักษณะ (X) กับป้ายกำกับ (y)
csv_path = os.path.join(path, "ECGCvdata.csv")
df = pd.read_csv(csv_path)

X = df.drop(columns=["RECORD", "ECG_signal"])
y = df["ECG_signal"]

# แบ่งข้อมูลสำหรับฝึกสอน (Train) และทดสอบ (Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# สร้าง Pipeline เตรียมข้อมูลและฝึกโมเดล Decision Tree
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    DecisionTreeClassifier(
        criterion=CRITERION,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
    ),
)
model.fit(X_train, y_train)

# ประเมินประสิทธิภาพของแบบจำลอง
y_pred = model.predict(X_test)
print(f"\nTrain Accuracy: {model.score(X_train, y_train):.4f}")
print(f"Test Accuracy:  {model.score(X_test, y_test):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# แสดงและบันทึกกราฟ Confusion Matrix
script_dir = os.path.dirname(os.path.abspath(__file__))
fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues", ax=ax_cm)
ax_cm.set_title("ECG Cardiac Ailments Classification (Decision Tree)")
fig_cm.tight_layout()
fig_cm.savefig(os.path.join(script_dir, "confusion_matrix.png"), dpi=150)

# แสดงและบันทึกโครงสร้างต้นไม้ตัดสินใจ (แสดง 3 ชั้นแรกให้อ่านง่าย)
tree_clf = model.named_steps["decisiontreeclassifier"]
fig_tree, ax_tree = plt.subplots(figsize=(16, 8))
plot_tree(
    tree_clf,
    max_depth=3,
    feature_names=X.columns,
    class_names=tree_clf.classes_,
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax_tree,
)
ax_tree.set_title("Decision Tree Structure (Top 3 Levels)")
fig_tree.tight_layout()
fig_tree.savefig(os.path.join(script_dir, "decision_tree.png"), dpi=150)

plt.show()
