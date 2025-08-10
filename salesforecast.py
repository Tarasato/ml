import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

#clear screen
print("\033c")

#อ่านข้อมูลจากไฟล์
df = pd.read_csv('sales_forecast.csv')

#แสดงข้อมูลเบื้องต้น
#print(df.head())

#แสดงข้อมูลสถิติของยอดขาย
#print(df.describe())

#ทำความสะอาดข้อมูล
#ตรวจวัดค่าว่าง
print(df.isnull().sum())
print('')

#ตัดค่าว่างออก
df_clean = df.dropna()

#แสดงข้อมูลหลังจากทำความสะอาด
print(df_clean.head())

#แปลงข้อมูลให้อยู่ในรูปที่เหมาะสม
X = df[['Sales']].values
df['Promotion'] = df['Promotion'].map({'Yes': 1, 'No': 0})

#ตรวจสอบรูปแบบของข้อมูล
print('')
print(X[:5]) # 5
print('')

#วิเคราะห์ข้อมูลด้วย K-Means เพื่อจัดกลุ่มข้อมูล
#กำหนดจำนวนกลุ่ม clusters
kmeans = KMeans(n_clusters=2)

#ฝึกโมเดลด้วยข้อมูลยอดขาย
kmeans.fit(X)

#ทำนายกลุ่มของข้อมูล
clusters = kmeans.predict(X)

#เพิ่มคอลัมน์กลุ่มเข้าไปใน DataFrame
df['Cluster'] = clusters

#แสดงข้อมูลพร้อมกลุ่มที่ได้จาก K-Means
print(df.head())
print('')

#แสดงผลการจัดกลุ่มของข้อมูล
plt.scatter(df['Month'], df['Sales'], c=df['Cluster'], cmap='viridis')
plt.xlabel('Month')
plt.ylabel('Sales')
plt.title('Sales Clustering')
#plt.show()

#พยากรณ์ยอดขาย
#สร้างตัวแปรพีเจอร์ใหม่จากกลุ่มที่ได้
df['Previous_Sales'] = df['Sales'].shift(1) #ยอดขายก่อนหน้า

#ลบแถวที่มีค่าว่าง
df = df.dropna()

#แยกฟีเจอร์และผลลัพธ์สำหรับพยากรณ์
X = df[['Promotion', 'Competitor_Sales', 'Previous_Sales']]
y = df['Sales']

#แบ่งข้อมูลสำหรับการฝึกและทดสอบโมเดล
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#สร้างโมเดล Linear Regression
model = LinearRegression()

#ฝึกโมเดล
model.fit(X_train, y_train)

#ทำนายยอดขาย
y_pred = model.predict(X_test)

#แสดงผลการทำนาย
print('ยอดขายที่ทำนาย:',y_pred,)
plt.show()