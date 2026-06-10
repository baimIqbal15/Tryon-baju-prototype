import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import os

# ==========================================
# CONFIGURASI HALAMAN WEB STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Virtual Fitting Room",
    page_icon="👕",
    layout="centered"
)

st.title("Virtual Fitting Room - Multi Product (Prototype)")
st.write("Silakan pilih katalog pakaian di menu sebelah kiri dan aktifkan kamera untuk mencoba.")

# ==========================================
# SIDEBAR - KONTROL & PILIHAN KATALOG
# ==========================================
st.sidebar.header("⚙️ Kontrol & Katalog")

# 1. MENU DROPDOWN UNTUK MEMILIH BAJU
pilihan_baju = st.sidebar.selectbox(
    "Pilih Pakaian Yang Ingin Dicoba:",
    ("Kaos Rainbow Dash", "Kaos Polos A1", "Jaket Bomber T-GO")
)

# Tentukan nama file berdasarkan pilihan di web
if pilihan_baju == "Kaos Rainbow Dash":
    nama_file_baju = "baju1.png"
elif pilihan_baju == "Kaos Polos A1":
    nama_file_baju = "baju2.png"
else:
    nama_file_baju = "baju3.png"

st.sidebar.markdown("---")
# 2. TOMBOL ON/OFF KAMERA
run_camera = st.sidebar.checkbox("📸 Aktifkan Kamera", value=False)

# ==========================================
# FUNGSI PENEMPEL GAMBAR (ALPHA BLENDING) - ANTI CRASH
# ==========================================
def tempel_baju(frame, baju_img, x, y, w, h):
    try:
        baju_resized = cv2.resize(baju_img, (w, h))
        
        # 1. Hitung batas aman di dalam layar kamera
        y1, y2 = max(0, y), min(frame.shape[0], y + h)
        x1, x2 = max(0, x), min(frame.shape[1], x + w)
        
        # 2. Potong aset baju jika koordinatnya keluar dari layar
        baju_y1 = max(0, -y)
        baju_y2 = baju_y1 + (y2 - y1)
        baju_x1 = max(0, -x)
        baju_x2 = baju_x1 + (x2 - x1)
        
        # 3. Proses penempelan (Alpha Blending)
        baju_rgb = baju_resized[baju_y1:baju_y2, baju_x1:baju_x2, 0:3]
        alpha_mask = baju_resized[baju_y1:baju_y2, baju_x1:baju_x2, 3] / 255.0
        
        bg_roi = frame[y1:y2, x1:x2]
        
        for c in range(0, 3):
            bg_roi[:, :, c] = (alpha_mask * baju_rgb[:, :, c] + 
                               (1.0 - alpha_mask) * bg_roi[:, :, c])
            
        frame[y1:y2, x1:x2] = bg_roi
    except Exception as e:
        pass
    return frame

# ==========================================
# LOGIKA UTAMA MEDIAPIPE & KAMERA
# ==========================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Load Aset Baju secara dinamis berdasarkan pilihan user
img_baju = None
if os.path.exists(nama_file_baju):
    img_baju = cv2.imread(nama_file_baju, cv2.IMREAD_UNCHANGED)
else:
    st.error(f"❌ File '{nama_file_baju}' tidak ditemukan di folder project! Pastikan file sudah ada.")

# Wadah Video di Streamlit
FRAME_WINDOW = st.image([])

if run_camera and img_baju is not None:
    cap = cv2.VideoCapture(0)
    st.success(f"⚡ Mencoba: {pilihan_baju}")
    
    while run_camera:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        tinggi_frame, lebar_frame, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            titik_bahu_kiri = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            titik_bahu_kanan = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            
            x_kiri = int(titik_bahu_kiri.x * lebar_frame)
            y_kiri = int(titik_bahu_kiri.y * tinggi_frame)
            x_kanan = int(titik_bahu_kanan.x * lebar_frame)
            y_kanan = int(titik_bahu_kanan.y * tinggi_frame)
            
            # Nilai kalibrasi standar ukuran baju
            lebar_baju = int(abs(x_kiri - x_kanan) * 2.0)
            
            if lebar_baju > 20: 
                rasio_asli = img_baju.shape[0] / img_baju.shape[1]
                tinggi_baju = int(lebar_baju * rasio_asli)
                
                x_tengah = int((x_kiri + x_kanan) / 2)
                posisi_x = int(x_tengah - (lebar_baju / 2))
                posisi_y = int(min(y_kiri, y_kanan) - 60) 
                
                frame = tempel_baju(frame, img_baju, posisi_x, posisi_y, lebar_baju, tinggi_baju)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame_rgb)
        
    cap.release()
else:
    if img_baju is not None:
        st.info("💡 Silakan centang 'Aktifkan Kamera' di sidebar untuk mulai mencoba pakaian yang dipilih.")