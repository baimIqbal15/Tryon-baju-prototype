import cv2
import mediapipe as mp
import numpy as np

# ==========================================
# FUNGSI PENEMPEL GAMBAR TRANSPARAN (ANTI-CRASH)
# ==========================================
def tempel_baju(frame, baju_img, x, y, w, h):
    try:
        # Ubah ukuran baju sesuai lebar bahu
        baju_resized = cv2.resize(baju_img, (w, h))
        
        # Ekstrak channel transparansi (Alpha)
        baju_rgb = baju_resized[:, :, 0:3]
        alpha_mask = baju_resized[:, :, 3] / 255.0
        
        # Tentukan koordinat batas penempelan di layar
        y1, y2 = y, y + h
        x1, x2 = x, x + w
        
        # Ekstrak area background dari frame kamera
        bg_roi = frame[y1:y2, x1:x2]
        
        # Gabungkan background dan baju menggunakan rumus Alpha Blending
        for c in range(0, 3):
            bg_roi[:, :, c] = (alpha_mask * baju_rgb[:, :, c] + 
                               (1.0 - alpha_mask) * bg_roi[:, :, c])
            
        frame[y1:y2, x1:x2] = bg_roi
    except Exception as e:
        # Jika baju keluar dari batas layar kamera, abaikan agar program tidak crash
        pass
    
    return frame

# ==========================================
# INISIALISASI MESIN UTAMA
# ==========================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# BACA GAMBAR BAJU TRANSPARAN (cv2.IMREAD_UNCHANGED sangat penting untuk PNG)
try:
    img_baju = cv2.imread("baju.png", cv2.IMREAD_UNCHANGED)
    if img_baju is None:
        raise ValueError("Gambar tidak ditemukan!")
except Exception as e:
    print("\n[ERROR] Pastikan file 'baju.png' ada di folder yang sama!\n")
    exit()

cap = cv2.VideoCapture(0)

print("Kamera aktif. Silakan berdiri dan paskan bahu ke layar.")
print("Tekan 'q' untuk keluar.")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    tinggi_frame, lebar_frame, _ = frame.shape
    
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        
        # 1. AMBIL KOORDINAT TITIK BAHU (Nilai asli MediaPipe adalah 0.0 - 1.0)
        titik_bahu_kiri = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        titik_bahu_kanan = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        
        # 2. KONVERSI KE PIKSEL LAYAR (Kalikan dengan lebar dan tinggi resolusi kamera)
        x_kiri = int(titik_bahu_kiri.x * lebar_frame)
        y_kiri = int(titik_bahu_kiri.y * tinggi_frame)
        
        x_kanan = int(titik_bahu_kanan.x * lebar_frame)
        y_kanan = int(titik_bahu_kanan.y * tinggi_frame)
        
        # 3. HITUNG SKALA BAJU
        # Lebar baju = Jarak antara bahu kanan dan kiri, dikali 1.5 agar sedikit lebih lebar dari badan
        lebar_baju = int(abs(x_kiri - x_kanan) * 2.2)
        
        # Mencegah error jika bahu terlalu berdekatan (misal saat menyamping)
        if lebar_baju > 20: 
            # Hitung tinggi baju secara proporsional agar gambar tidak gepeng
            rasio_asli = img_baju.shape[0] / img_baju.shape[1]
            tinggi_baju = int(lebar_baju * rasio_asli)
            
            # 4. TENTUKAN POSISI JANGKAR (ANCHOR)
            # Titik tengah antara kedua bahu
            x_tengah = int((x_kiri + x_kanan) / 2)
            
            # Tentukan posisi mulai menempel (pojok kiri atas baju)
            # Y digeser sedikit ke atas (-20) agar kerah baju pas di leher
            posisi_x = int(x_tengah - (lebar_baju / 2))
            posisi_y = int(min(y_kiri, y_kanan) - 80) 
            
            # 5. EKSEKUSI PENEMPELAN
            frame = tempel_baju(frame, img_baju, posisi_x, posisi_y, lebar_baju, tinggi_baju)

    cv2.imshow('Virtual Fitting Room - V1', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()