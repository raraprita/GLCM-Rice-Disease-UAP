import os
import cv2
import joblib
import numpy as np

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

dataset_path = "rice_leaf_diseases"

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

    return fitur


# ======================
# LOAD ORIGINAL DATA
# ======================

images = []
labels = []

for label in os.listdir(dataset_path):

    folder = os.path.join(dataset_path, label)

    if not os.path.isdir(folder):
        continue

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        img = cv2.imread(path)

        if img is None:
            continue

        images.append(img)
        labels.append(label)

# ======================
# SPLIT DULU
# ======================

X_train_img, X_test_img, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

# ======================
# AUGMENTASI TRAIN SAJA
# ======================

train_features = []
train_labels = []

for img, label in zip(X_train_img, y_train):

    train_features.append(
        extract_features(img)
    )
    train_labels.append(label)

    flip_h = cv2.flip(img,1)

    train_features.append(
        extract_features(flip_h)
    )
    train_labels.append(label)

    rotate = cv2.rotate(
        img,
        cv2.ROTATE_90_CLOCKWISE
    )

    train_features.append(
        extract_features(rotate)
    )
    train_labels.append(label)

# ======================
# TEST TANPA AUGMENTASI
# ======================

test_features = []

for img in X_test_img:

    test_features.append(
        extract_features(img)
    )

X_train = np.array(train_features)
X_test = np.array(test_features)

y_train = np.array(train_labels)
y_test = np.array(y_test)

# ======================
# SCALER
# ======================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ======================
# RANDOM FOREST
# ======================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    pred
)

print(f"\nAkurasi Model : {accuracy*100:.2f}%")

joblib.dump(model, "glcm_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(accuracy, "accuracy.pkl")

print("Model berhasil disimpan!")