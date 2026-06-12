import streamlit as st
import cv2
import numpy as np
import joblib

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)

# ======================
# LOAD MODEL
# ======================

model = joblib.load("glcm_model.pkl")
scaler = joblib.load("scaler.pkl")
accuracy = joblib.load("accuracy.pkl")

# ======================
# FEATURE EXTRACTION
# ======================

def extract_features(img):

    img = cv2.resize(img, (256, 256))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    glcm = graycomatrix(
        gray,
        distances=[1,2,3],
        angles=[0,np.pi/4,np.pi/2],
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, 'contrast').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    energy = graycoprops(glcm, 'energy').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mean_h = np.mean(hsv[:,:,0])
    mean_s = np.mean(hsv[:,:,1])
    mean_v = np.mean(hsv[:,:,2])

    mean_r = np.mean(img[:,:,2])
    mean_g = np.mean(img[:,:,1])
    mean_b = np.mean(img[:,:,0])

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method='uniform'
    )

    hist,_ = np.histogram(
        lbp.ravel(),
        bins=10,
        range=(0,10)
    )

    hist = hist.astype(float)
    hist = hist/(hist.sum()+1e-6)

    fitur = [
        contrast,
        correlation,
        energy,
        homogeneity,

        mean_h,
        mean_s,
        mean_v,

        mean_r,
        mean_g,
        mean_b
    ]

    fitur.extend(hist)

    return np.array(fitur).reshape(1,-1)

# ======================
# UI
# ======================

st.set_page_config(
    page_title="Deteksi Penyakit Daun Padi",
    page_icon="🌾"
)

st.title("🌾 Deteksi Penyakit Daun Padi")

st.write("""
Aplikasi klasifikasi penyakit daun padi menggunakan:

- Gray Level Co-occurrence Matrix (GLCM)
- Local Binary Pattern (LBP)
- RGB & HSV Feature Extraction
- Random Forest
""")

st.success(
    f"Akurasi Model : {accuracy*100:.2f}%"
)

uploaded_file = st.file_uploader(
    "Upload Gambar Daun Padi",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        img_rgb,
        caption="Gambar Daun Padi",
        use_container_width=True
    )

    fitur = extract_features(img)

    fitur = scaler.transform(fitur)

    hasil = model.predict(fitur)

    st.subheader("Hasil Prediksi")

    st.success(
        f"Penyakit Terdeteksi : {hasil[0]}"
    )

    if hasil[0] == "Brown_spot":
        st.warning("""
Brown Spot adalah penyakit yang disebabkan oleh jamur Bipolaris oryzae.
Gejalanya berupa bercak coklat pada daun dan dapat menurunkan hasil panen.
""")

    elif hasil[0] == "Leaf_smut":
        st.warning("""
Leaf Smut ditandai munculnya bercak hitam kecil pada daun padi.
Penyakit ini disebabkan oleh jamur Entyloma oryzae.
""")

    elif hasil[0] == "Bacterial_leaf_blight":
        st.warning("""
Bacterial Leaf Blight merupakan penyakit bakteri yang menyebabkan daun
menguning, layu, dan akhirnya mengering.
""")