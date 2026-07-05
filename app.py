import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

# Konfigurasi Upload
UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 # Maksimal ukuran 5MB

# Buat folder upload jika belum ada
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Path model dan class names
MODEL_PATH = 'cat_model.h5'
CLASS_NAMES_PATH = 'class_names.txt'

model = None
class_names = []
load_error = None

def load_model_and_classes():
    global model, class_names, load_error
    if os.path.exists(MODEL_PATH):
        try:
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Model berhasil dimuat.")
        except Exception as e:
            load_error = f"Gagal memuat model {MODEL_PATH}: {e}"
            print(load_error)
    else:
        load_error = f"File model {MODEL_PATH} tidak ditemukan."
            
    if os.path.exists(CLASS_NAMES_PATH):
        try:
            with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
                class_names = [line.strip() for line in f.readlines()]
        except Exception as e:
            load_error = f"Gagal membaca class names: {e}"
    else:
        load_error = f"File {CLASS_NAMES_PATH} tidak ditemukan."
            
load_model_and_classes()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(request.url)
        
    file = request.files['file']
    
    if file.filename == '':
        return redirect(request.url)
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Mengecek apakah model tersedia (sudah ditraining)
        if model is None or not class_names:
            error_msg = load_error if load_error else "Model belum dilatih atau class_names.txt kosong. Silakan jalankan train.py terlebih dahulu."
            return render_template(
                'result.html', 
                filename=filename, 
                error=error_msg
            )
            
        try:
            # Preprocessing gambar untuk model
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array_expanded = np.expand_dims(img_array, axis=0)
            
            # Model sudah memiliki layer preprocessing bawaan, sehingga cukup lempar raw array [0,255]
            predictions = model.predict(img_array_expanded)
            predicted_class_idx = np.argmax(predictions, axis=1)[0]
            confidence = predictions[0][predicted_class_idx] * 100
            
            predicted_species = class_names[predicted_class_idx]
            
            # Formatting nama spesies
            formatted_species = predicted_species.replace('_', ' ').title()
            
            return render_template(
                'result.html',
                filename=filename,
                prediction=formatted_species,
                confidence=f"{confidence:.2f}%"
            )
            
        except Exception as e:
            return render_template(
                'result.html', 
                filename=filename, 
                error=f"Terjadi kesalahan saat memprediksi: {str(e)}"
            )
            
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
