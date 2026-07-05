import os
import shutil
import random

def split_data(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Membagi dataset menjadi train, val, dan test set.
    """
    assert train_ratio + val_ratio + test_ratio == 1.0, "Total rasio harus 1.0"
    
    # Pastikan direktori output sudah ada, jika belum buat
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(output_dir, split)
        if not os.path.exists(split_dir):
            os.makedirs(split_dir)
            
    print(f"Mengambil gambar dari {source_dir}...")
    
    # Membaca daftar spesies (folder) di dalam direktori sumber
    species_list = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    for species in species_list:
        species_dir = os.path.join(source_dir, species)
        images = [f for f in os.listdir(species_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        
        # Mengacak urutan gambar
        random.shuffle(images)
        
        # Menghitung jumlah gambar untuk masing-masing set
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train+n_val]
        test_images = images[n_train+n_val:]
        
        # Membuat folder spesies di masing-masing folder split
        for split, split_images in zip(['train', 'val', 'test'], [train_images, val_images, test_images]):
            target_species_dir = os.path.join(output_dir, split, species)
            if not os.path.exists(target_species_dir):
                os.makedirs(target_species_dir)
                
            for img in split_images:
                src_path = os.path.join(species_dir, img)
                dst_path = os.path.join(target_species_dir, img)
                shutil.copy2(src_path, dst_path)
                
        print(f"Spesies {species}: {n_total} gambar ({len(train_images)} train, {len(val_images)} val, {len(test_images)} test)")
        
    print(f"\nPembagian dataset selesai! Tersimpan di folder '{output_dir}'.")

if __name__ == "__main__":
    SOURCE_DIRECTORY = os.path.join("cat-breeds", "cat-breeds")
    OUTPUT_DIRECTORY = "dataset"
    
    # Set seed untuk reproduktibilitas
    random.seed(42)
    
    if os.path.exists(SOURCE_DIRECTORY):
        split_data(SOURCE_DIRECTORY, OUTPUT_DIRECTORY)
    else:
        print(f"Folder sumber {SOURCE_DIRECTORY} tidak ditemukan!")
