"""
=====================================================================
  HỆ THỐNG NHẬN DIỆN MÓN ĂN CANTEEN ĐẠI HỌC – TRAIN CNN
  Chạy trên Google Colab, dataset từ Google Drive
=====================================================================
Cấu trúc dataset mong đợi:
  dataset/
    train/
      com_trang/
      dau_hu_sot_ca/
      ca_hu_kho/
      thit_kho_trung/
      thit_kho/
      canh_chua_co_ca/
      canh_chua_khong_ca/
      suon_nuong/
      canh_rau/
      rau_xao/
      trung_chien/
    val/
      ...
    test/
      ...
"""
DATASET_DIR = 'TRAY FOOD AI'   # <── đổi nếu cần

# ─────────────────────────────────────────────
# BƯỚC 1: Import thư viện
# ─────────────────────────────────────────────
import os, shutil, json, unicodedata

os.environ.setdefault('MPLCONFIGDIR', os.path.join(os.getcwd(), '.matplotlib_cache'))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))

# ─────────────────────────────────────────────
# BƯỚC 2: Cấu hình
# ─────────────────────────────────────────────
IMG_SIZE    = 128          # 128×128 như sơ đồ CNN trong slide
BATCH_SIZE  = 32
EPOCHS      = 50
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.2

TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VAL_DIR   = os.path.join(DATASET_DIR, 'val')
TEST_DIR  = os.path.join(DATASET_DIR, 'test')

# Bảng giá (VNĐ) – theo slide Image 3
PRICE_TABLE = {
    'com_trang'         : 10_000,
    'Cơm'              : 10_000,
    'dau_hu_sot_ca'     : 25_000,
    'Đậu hũ sốt cà': 25_000,
    'ca_hu_kho'         : 30_000,
    'Cá hú kho'       : 30_000,
    'thit_kho_trung'    : 30_000,
    'Thịt kho trứng' : 30_000,
    'thit_kho'          : 25_000,
    'Thịt kho'         : 25_000,
    'canh_chua_co_ca'   : 25_000,
    'Canh chua có cá' : 25_000,
    'canh_chua_khong_ca': 10_000,
    'Canh chua không cá': 10_000,
    'suon_nuong'        : 30_000,
    'Sườn nướng'  : 30_000,
    'canh_rau'          :  7_000,
    'Canh rau muống'  :  7_000,
    'Canh rau cải thảo':  7_000,
    'rau_xao'           : 10_000,
    'Rau xào Lagim'    : 10_000,
    'Rau xào củ sắn': 10_000,
    'Rau xào đậu que': 10_000,
    'Rau xào đậu đũa': 10_000,
    'trung_chien'       : 25_000,
    'Trứng chiên'    : 25_000,
    'Trứng chiên thịt': 25_000,
}

# Chuẩn hóa tất cả các key trong PRICE_TABLE về dạng NFC để tránh lỗi so khớp Unicode trên macOS (NFD vs NFC)
PRICE_TABLE = {unicodedata.normalize('NFC', k): v for k, v in PRICE_TABLE.items()}


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp', '.tif', '.tiff')


def count_images(directory: str) -> int:
    if not os.path.isdir(directory):
        return 0
    total = 0
    for root, _, files in os.walk(directory):
        total += sum(name.lower().endswith(IMAGE_EXTENSIONS) for name in files)
    return total

# ─────────────────────────────────────────────
# BƯỚC 3: Data Augmentation & Generator
# ─────────────────────────────────────────────
has_val_data = count_images(VAL_DIR) > 0

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.2,
    brightness_range=[0.8, 1.2],
    shear_range=0.1,
    validation_split=0.0 if has_val_data else VALIDATION_SPLIT,
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.0 if has_val_data else VALIDATION_SPLIT,
)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    subset=None if has_val_data else 'training',
    seed=42,
)

val_source_dir = VAL_DIR if has_val_data else TRAIN_DIR
if not has_val_data:
    print(f"Không có ảnh trong {VAL_DIR}/, tự tách {VALIDATION_SPLIT:.0%} từ train/ làm validation.")

val_gen = val_datagen.flow_from_directory(
    val_source_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    subset=None if has_val_data else 'validation',
    seed=42,
)

NUM_CLASSES = train_gen.num_classes
CLASS_NAMES = list(train_gen.class_indices.keys())
print(f"\nSố lớp: {NUM_CLASSES}")
print(f"Các món: {CLASS_NAMES}")

# Lưu class_indices để dùng khi inference
with open('class_indices.json', 'w', encoding='utf-8') as f:
    json.dump(train_gen.class_indices, f, ensure_ascii=False, indent=2)
print("Đã lưu class_indices.json")

# ─────────────────────────────────────────────
# BƯỚC 4: Xây dựng CNN (bám sát sơ đồ slide)
#
# Kiến trúc:   Input IMG_SIZE×IMG_SIZE×3
#   Conv(32) → MaxPool
#   Conv(64) → MaxPool
#   Conv(128) → MaxPool
#   Conv(256) → MaxPool
#   GlobalAveragePooling2D
#   Dense(256) → Softmax(NUM_CLASSES)
# ─────────────────────────────────────────────
def build_cnn(num_classes, input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, 3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, padding='same', activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model

model = build_cnn(NUM_CLASSES, input_shape=(IMG_SIZE, IMG_SIZE, 3))
model.summary()

# ─────────────────────────────────────────────
# BƯỚC 5: Compile
# ─────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

# ─────────────────────────────────────────────
# BƯỚC 6: Callbacks
# ─────────────────────────────────────────────
os.makedirs('checkpoints', exist_ok=True)

callbacks = [
    ModelCheckpoint(
        filepath='checkpoints/best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    ),
]

# ─────────────────────────────────────────────
# BƯỚC 7: Train
# ─────────────────────────────────────────────
print("\n========== BẮT ĐẦU TRAIN ==========")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks,
)

# Lưu model cuối
model.save('canteen_cnn_final.keras')
print("Đã lưu model: canteen_cnn_final.keras")

# ─────────────────────────────────────────────
# BƯỚC 8: Vẽ đồ thị Loss / Accuracy
# ─────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history['accuracy'],     label='Train Acc')
    axes[0].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history.history['loss'],     label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()
    print("Đã lưu biểu đồ: training_history.png")

plot_history(history)

# ─────────────────────────────────────────────
# BƯỚC 9: Đánh giá trên tập Test
# ─────────────────────────────────────────────
if count_images(TEST_DIR) > 0:
    test_gen = val_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False,
    )
    best_model = keras.models.load_model('checkpoints/best_model.keras')
    test_loss, test_acc = best_model.evaluate(test_gen, verbose=1)
    print(f"\nTest Loss    : {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    # Kiểm tra data leakage giữa train và test bằng hash nội dung file.
    import hashlib
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score,
    )
    import seaborn as sns

    def md5_file(path: str) -> str:
        with open(path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()

    train_hash = set()
    for root, _, files in os.walk(TRAIN_DIR):
        for file_name in files:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                train_hash.add(md5_file(os.path.join(root, file_name)))

    duplicates = []
    for root, _, files in os.walk(TEST_DIR):
        for file_name in files:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                file_hash = md5_file(os.path.join(root, file_name))
                if file_hash in train_hash:
                    duplicates.append(file_name)

    print(f"Leakage samples: {len(duplicates)}")
    if len(duplicates) == 0:
        print("No data leakage detected.")
    else:
        print("Potential data leakage detected.")
        print("Duplicate files:", duplicates[:20])

    preds = best_model.predict(test_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes

    print(classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()

    print("\n===== MODEL PERFORMANCE =====")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, average='weighted', zero_division=0))
    print("Recall   :", recall_score(y_true, y_pred, average='weighted', zero_division=0))
    print("F1 Score :", f1_score(y_true, y_pred, average='weighted', zero_division=0))
else:
    print("Không tìm thấy ảnh trong thư mục test/, bỏ qua bước đánh giá test và metric.")

# ─────────────────────────────────────────────
# BƯỚC 10: Hàm nhận diện + tính tiền một khay
# ─────────────────────────────────────────────
def predict_tray(image_paths: list[str],
                 model_path: str = 'checkpoints/best_model.keras') -> None:
    """
    Nhận danh sách đường dẫn ảnh đã crop từ khay cơm,
    nhận diện từng món và in kết quả + tổng tiền.

    Parameters
    ----------
    image_paths : list[str]
        Danh sách file ảnh (đã crop từng ô thức ăn).
    model_path  : str
        Đường dẫn tới file model đã lưu.
    """
    # Load model + class map
    loaded_model = keras.models.load_model(model_path)
    with open('class_indices.json', 'r', encoding='utf-8') as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}

    print("\n" + "="*55)
    print("  KẾT QUẢ NHẬN DIỆN MÓN ĂN & TÍNH TIỀN")
    print("="*55)
    print(f"{'STT':<5} {'Tên món':<28} {'Giá':>10}")
    print("-"*55)

    total = 0
    for idx, img_path in enumerate(image_paths):
        # Đọc & tiền xử lý (Sử dụng keras.utils để load ảnh dạng RGB chuẩn, tránh lỗi kênh màu và scale chia 255 hai lần nếu là file PNG)
        img = keras.utils.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = keras.utils.img_to_array(img) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        # Dự đoán
        preds      = loaded_model.predict(img_batch, verbose=0)[0]
        class_idx  = int(np.argmax(preds))
        confidence = float(preds[class_idx])
        dish_name  = idx_to_class[class_idx]

        # Chuẩn hóa tên món ăn sang dạng NFC trước khi tra cứu giá
        normalized_dish_name = unicodedata.normalize('NFC', dish_name)
        price = PRICE_TABLE.get(normalized_dish_name, 0)
        total += price

        print(f"{idx:<5} {dish_name:<28} {price:>8,}đ  (conf={confidence:.2f})")

    print("-"*55)
    print(f"{'TỔNG TIỀN':<33} {total:>8,}đ")
    print("="*55)


# ─────────────────────────────────────────────
# BƯỚC 11: Demo crop + predict (tuỳ chọn)
# ─────────────────────────────────────────────
def demo_crop_and_predict(tray_image_path: str,
                          crop_coords: list[tuple],
                          output_dir: str = 'cropped_dishes') -> None:
    """
    Crop từng món từ ảnh khay gốc, lưu vào thư mục riêng,
    rồi gọi predict_tray để in kết quả.

    Parameters
    ----------
    tray_image_path : str
        Đường dẫn ảnh khay cơm gốc.
    crop_coords : list of (x, y, w, h)
        Toạ độ crop cho từng món (numpy slicing: img[y:y+h, x:x+w]).
    output_dir : str
        Thư mục lưu ảnh đã crop.
    """
    os.makedirs(output_dir, exist_ok=True)
    img = mpimg.imread(tray_image_path)

    saved_paths = []
    for i, (x, y, w, h) in enumerate(crop_coords):
        cropped   = img[y:y+h, x:x+w]
        save_path = os.path.join(output_dir, f'dish_{i+1}.jpg')
        plt.imsave(save_path, cropped)
        print(f"Đã lưu ảnh đã cắt thành công: {save_path}")
        saved_paths.append(save_path)

    # Hiển thị ảnh gốc và các ảnh đã crop
    n = len(saved_paths)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4))
    axes[0].imshow(img);  axes[0].set_title("Ảnh gốc");  axes[0].axis('off')
    for j, p in enumerate(saved_paths):
        crop_img = mpimg.imread(p)
        axes[j+1].imshow(crop_img)
        axes[j+1].set_title(f"Ảnh đã cắt {j+1}")
        axes[j+1].axis('off')
    plt.tight_layout()
    plt.show()

    # Nhận diện & tính tiền
    predict_tray(saved_paths)


# ─────────────────────────────────────────────
# VÍ DỤ SỬ DỤNG
# ─────────────────────────────────────────────
# Sau khi train xong, gọi:
#
#   demo_crop_and_predict(
#       tray_image_path='/content/drive/MyDrive/test_tray.jpg',
#       crop_coords=[
#           (50,  40, 300, 280),   # món 1
#           (370, 40, 300, 280),   # món 2
#           (50, 340, 300, 280),   # món 3
#       ]
#   )
#
# hoặc nếu đã có ảnh crop sẵn:
#
#   predict_tray(['dish1.jpg', 'dish2.jpg', 'dish3.jpg'])
