# การจำแนกภาวะความผิดปกติของคลื่นไฟฟ้าหัวใจด้วย Decision Tree (ECG Cardiac Ailments Classification)

รายวิชา **04-624-201 Machine Learning (ใบงานที่ 3)**  
เรื่อง: อธิบายการทำงานและการโปรแกรมสำหรับการจำแนก (Classification) ด้วยโมเดล Decision Tree

---

## 1. ความสำคัญของการจำแนกประเภทข้อมูล (Importance of Classification)
การจำแนกประเภท (Classification) เป็นการเรียนรู้แบบมีผู้สอน (Supervised Learning) ที่ฝึกแบบจำลองจากข้อมูลที่มีป้ายกำกับ (Labeled Data) เพื่อทำนายกลุ่มหรือสถานะของข้อมูลใหม่ นิยมประยุกต์ใช้กับข้อมูลสัญญาณและระบบวิศวกรรมดังนี้:
- **สัญญาณคลื่นไฟฟ้าสมอง (EEG):** จำแนกสภาวะอารมณ์ ความเครียด หรือตรวจจับคลื่นสมองผิดปกติ เช่น โรคลมชัก
- **สัญญาณคลื่นไฟฟ้าหัวใจ (ECG):** คัดกรองจังหวะการเต้นของหัวใจปกติและภาวะหัวใจเต้นผิดจังหวะชนิดต่างๆ (โครงงานนี้)
- **ข้อมูลเครื่องจักร:** ตรวจจับอาการผิดปกติของมอเตอร์หรือแบริ่งเพื่อวางแผนซ่อมบำรุงล่วงหน้า
- **ข้อมูลการใช้พลังงานไฟฟ้า:** จำแนกประเภทพฤติกรรมการใช้โหลดไฟฟ้าเพื่อบริหารจัดการพลังงาน

**กระบวนการเรียนรู้และการประเมินผล:** โมเดล Decision Tree เรียนรู้เงื่อนไขการตัดสินใจแบบลำดับขั้น (If-Else Rules) โดยเลือกคุณลักษณะที่ลดค่าความไม่บริสุทธิ์ของข้อมูล (Gini Impurity หรือ Entropy) ได้ดีที่สุดในแต่ละชั้น จากนั้นประเมินผลบนข้อมูลชุดทดสอบ (Test Set) ด้วยค่า **Accuracy, Precision, Recall, F1-score** และ **Confusion Matrix**

---

## 2. ชุดข้อมูลและการเตรียมข้อมูล (Dataset & Preprocessing)
- **ชุดข้อมูล:** [ECG of Cardiac Ailments Dataset (Kaggle)](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset)
- **ขนาดข้อมูล:** `1,200` แถว × `56` คอลัมน์ (แบ่งเป็น 4 กลุ่มอาการ กลุ่มละ `300` แถวเท่ากัน)
  - `AFF` : Atrial Fibrillation (ภาวะหัวใจห้องบนสั่นพลิ้ว)
  - `ARR` : Cardiac Arrhythmia (ภาวะหัวใจเต้นผิดจังหวะ)
  - `CHF` : Congestive Heart Failure (ภาวะหัวใจล้มเหลว)
  - `NSR` : Normal Sinus Rhythm (คลื่นหัวใจปกติ)
- **ขั้นตอนการเตรียมข้อมูล:**
  1. ตัดคอลัมน์รหัสลำดับ `RECORD` ออก และใช้คุณลักษณะสัญญาณ ECG จำนวน `54` ตัวเป็น `X` ส่วน `ECG_signal` เป็น `y`
  2. แบ่งข้อมูล Train `80%` (`960` แถว) และ Test `20%` (`240` แถว) แบบรักษาสัดส่วนคลาส (`stratify=y`)
  3. จัดการค่าว่างด้วยค่ามัธยฐาน (`SimpleImputer(strategy="median")`) และปรับมาตราส่วนข้อมูลด้วย `StandardScaler` ผ่าน `Pipeline`

---

## 3. ผังงานขั้นตอนการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A["เริ่มต้น (Start)"] --> B["ดาวน์โหลดและโหลดชุดข้อมูล ECGCvdata.csv จาก Kaggle"]
    B --> C["แยกคุณลักษณะ X (54 Features) และป้ายกำกับ y (ECG_signal)"]
    C --> D["แบ่งข้อมูล Train 80% / Test 20% (Stratified Split)"]
    D --> E["เตรียมข้อมูลใน Pipeline: SimpleImputer (Median) + StandardScaler"]
    E --> F["ฝึกแบบจำลอง DecisionTreeClassifier (criterion='gini', max_depth=5)"]
    F --> G["ทำนายผลบนชุดข้อมูล Test และคำนวณ Accuracy, Precision, Recall, F1-score"]
    G --> H["บันทึกกราฟ Confusion Matrix และแผนภาพ Decision Tree"]
    H --> I["สิ้นสุด (End)"]
```

---

## 4. วิธีการติดตั้งและใช้งาน (How to Run)

```bash
pip install -r requirements.txt
python decision_tree_ecg.py
```

### โครงสร้างไฟล์ใน Repository
- `decision_tree_ecg.py` — โค้ดหลักสำหรับดาวน์โหลดข้อมูล เตรียมข้อมูล ฝึกโมเดล Decision Tree และแสดงผล
- `confusion_matrix.png` — ตาราง Confusion Matrix บนชุดข้อมูลทดสอบ
- `decision_tree.png` — แผนภาพโครงสร้างเงื่อนไขการตัดสินใจของโมเดล (3 ชั้นแรก)
- `requirements.txt` — รายชื่อไลบรารีที่ใช้

---

## 5. ผลการทดลองและสรุปผล (Results & Discussion)

- **Train Accuracy:** `96.67%`
- **Test Accuracy:** `95.42%`

| กลุ่มอาการ (Class) | Precision | Recall | F1-score | จำนวนข้อมูลทดสอบ (Support) |
| :---: | :---: | :---: | :---: | :---: |
| **AFF** | 0.92 | 0.93 | 0.93 | 60 |
| **ARR** | 0.98 | 0.98 | 0.98 | 60 |
| **CHF** | 0.92 | 0.90 | 0.91 | 60 |
| **NSR** | 1.00 | 1.00 | 1.00 | 60 |
| **Macro / Weighted Avg** | **0.95** | **0.95** | **0.95** | **240** |

### ตาราง Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### โครงสร้างต้นไม้ตัดสินใจ (Top 3 Levels)
![Decision Tree Structure](decision_tree.png)

### วิเคราะห์และสรุปผล
- **ประสิทธิภาพ:** โมเดล Decision Tree (`max_depth=5`) จำแนกคลื่นหัวใจทั้ง 4 กลุ่มได้แม่นยำถึง `95.42%` โดยสามารถแยกคลื่นหัวใจปกติ (`NSR`) ได้ถูกต้อง `100%` และมีเพียงความสับสนเล็กน้อยระหว่างกลุ่ม `AFF` และ `CHF`
- **ข้อจำกัด:** หากไม่กำหนดความลึกสูงสุด (`max_depth=None`) ต้นไม้จะแตกกิ่งจนจำข้อมูลฝึกสอนได้ `100%` (Overfitting) และไวต่อสัญญาณรบกวน การจำกัดความลึกที่ `max_depth=5` ช่วยให้โมเดลกะทัดรัดและแม่นยำบนข้อมูลใหม่มากขึ้น
- **การประยุกต์ใช้งาน:** สามารถนำไปใช้เป็นระบบคัดกรองเบื้องต้น (Pre-screening) ในอุปกรณ์วัดคลื่นหัวใจอัจฉริยะ เพื่อแจ้งเตือนผู้ที่มีความเสี่ยงภาวะหัวใจเต้นผิดจังหวะก่อนส่งต่อให้แพทย์วินิจฉัย
