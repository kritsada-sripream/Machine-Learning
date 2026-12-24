# step1_prepare_data.py
# ขั้นตอนเตรียมข้อมูลการใช้ไฟฟ้า (Household Power Consumption)
# วางหรือพิมพ์โค้ดจากแต่ละ Step ลงด้านล่างนี้ได้เลยครับ

import os
import pandas as pd

DATA_FILE = "household_power_consumption.txt"
OUT_DIR = "results"

# 1. โหลดข้อมูลดิบ และแปลง ? เป็น NaN
print("1) กำลังโหลดข้อมูล...")
df = pd.read_csv(DATA_FILE, sep=";", na_values="?", low_memory=False)
print("   ก่อนลบค่าว่าง:", df.shape)

# 2. ลบแถวที่มีค่าว่าง (Null / NaN) ออกทั้งหมดให้เหลือ 0
df = df.dropna().copy()
print("   หลังลบค่าว่าง:", df.shape)
print("   จำนวนค่า Null ที่เหลือทั้งหมด:", df.isna().sum().sum())

# 3. แปลงวันที่ และดึงชั่วโมง (0-23) เพื่อแยกช่วงเวลาของวัน
print("\n2) กำลังสรุปพฤติกรรมการใช้ไฟฟ้ารายวัน...")
df["date_dt"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
df["hour"] = df["Time"].str.slice(0, 2).astype(int)

# แยกกำลังไฟฟ้า (kW) ตาม 4 ช่วงเวลาของวัน
df["morning_power"] = df["Global_active_power"].where(df["hour"].between(6, 11))
df["day_power"] = df["Global_active_power"].where(df["hour"].between(12, 17))
df["evening_power"] = df["Global_active_power"].where(df["hour"].between(18, 22))
df["night_power"] = df["Global_active_power"].where((df["hour"] >= 23) | (df["hour"] <= 5))

# 4. รวมข้อมูลรายนาที ให้เป็น 1 แถวต่อ 1 วัน
daily = df.groupby("date_dt").agg(
    n_minutes=("Global_active_power", "count"),
    morning_power=("morning_power", "mean"),
    day_power=("day_power", "mean"),
    evening_power=("evening_power", "mean"),
    night_power=("night_power", "mean"),
    kitchen_wh=("Sub_metering_1", "sum"),
    laundry_wh=("Sub_metering_2", "sum"),
    ac_heater_wh=("Sub_metering_3", "sum"),
).reset_index()

# คัดเฉพาะวันที่มีข้อมูลบันทึกเกือบครบวัน (>= 1,300 นาที จาก 1,440 นาที) และไม่มีค่าว่าง
daily = daily[daily["n_minutes"] >= 1300].dropna().reset_index(drop=True)

# สร้างคอลัมน์อ้างอิง date และ day_type (คล้ายกับ file, label ใน k_mean.py)
daily["date"] = daily["date_dt"].dt.strftime("%Y-%m-%d")
daily["day_type"] = daily["date_dt"].dt.day_of_week.map(
    lambda d: "Weekend" if d >= 5 else "Weekday"
)

# จัดเรียงคอลัมน์และบันทึกไฟล์ CSV ลงในโฟลเดอร์ results/
cols = [
    "date", "day_type",
    "morning_power", "day_power", "evening_power", "night_power",
    "kitchen_wh", "laundry_wh", "ac_heater_wh",
]
features_df = daily[cols]

os.makedirs(OUT_DIR, exist_ok=True)
out_path = os.path.join(OUT_DIR, "power_features.csv")
features_df.to_csv(out_path, index=False)

print("   จำนวนวันที่สมบูรณ์:", len(features_df), "วัน")
print("   ค่า Null ในตารางสุดท้าย:", features_df.isna().sum().sum())
print("\nตัวอย่างตารางคุณลักษณะรายวัน (5 วันแรก):")
print(features_df.head())
print("\nบันทึกไฟล์สำเร็จ ->", out_path)