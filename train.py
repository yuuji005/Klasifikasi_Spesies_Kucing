import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
DATASET_DIR = "dataset"
MODEL_SAVE_PATH = "cat_model.h5"

def build_model(num_classes):
    # Memuat pre-trained MobileNetV2 tanpa lapisan fully-connected teratas (top layer)
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=IMG_SIZE + (3,)
    )
    
    # Membekukan bobot base model
    base_model.trainable = False
    
    # Menambahkan custom layer untuk klasifikasi spesies kucing
    # MobileNetV2 mengharapkan input pixel dalam range [-1, 1]
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Menyusun model akhir
    model = Model(inputs=inputs, outputs=predictions)
    
    # Compile model
    model.compile(
        optimizer='adam', 
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']
    )
    
    return model

def main():
    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir = os.path.join(DATASET_DIR, "val")
    test_dir = os.path.join(DATASET_DIR, "test")
    
    if not os.path.exists(train_dir):
        print(f"Folder dataset belum siap di {DATASET_DIR}. Silakan jalankan split_dataset.py terlebih dahulu.")
        return

    # Menggunakan ImageDataGenerator untuk menghindari bug path Unicode di Windows
    datagen = ImageDataGenerator()

    print("Memuat dataset training...")
    train_dataset = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        shuffle=True
    )
    
    print("Memuat dataset validasi...")
    val_dataset = datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        shuffle=True
    )

    print("Memuat dataset testing...")
    test_dataset = datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        shuffle=False
    )

    class_indices = train_dataset.class_indices
    # Menyortir nama kelas berdasarkan indeksnya
    class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    num_classes = len(class_names)
    print(f"Ditemukan {num_classes} kelas/spesies kucing.")
    
    # Menyimpan class names untuk digunakan di web app
    with open('class_names.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(class_names))
    print("Class names tersimpan di 'class_names.txt'")
    
    # Membangun model
    print("Membangun model MobileNetV2...")
    model = build_model(num_classes)
    model.summary()
    
    # Melatih model
    print(f"\nMemulai training selama {EPOCHS} epoch...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS
    )
    
    # Mengevaluasi model
    print("\nMengevaluasi model pada set test...")
    loss, accuracy = model.evaluate(test_dataset)
    print(f"Akurasi Test: {accuracy*100:.2f}%")
    
    # Menyimpan model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel berhasil disimpan di {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
