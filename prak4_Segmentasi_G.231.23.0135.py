import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# 1. Pengaturan Folder Input dan Output
input_dir = "dataset"
output_dir = "Hasil praktikum"

# Otomatis membuat folder 'Hasil praktikum' jika belum ada
os.makedirs(output_dir, exist_ok=True)

# Format gambar yang didukung
valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

if not os.path.exists(input_dir):
    print(f"Error: Folder '{input_dir}' tidak ditemukan.")
    print("Silakan buat folder 'dataset' sejajar dengan script ini dan masukkan file gambar dari GitHub.")
else:
    # Membaca seluruh file gambar di dalam folder dataset
    images = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]

    if not images:
        print(f"Error: Tidak ditemukan file gambar yang valid di dalam folder '{input_dir}'.")
    else:
        print(f"Berhasil menemukan {len(images)} gambar. Memulai proses...\n")

        for image_name in images:
            print(f"-> Memproses: {image_name}")
            image_path = os.path.join(input_dir, image_name)
            
            # Load gambar asli
            img = cv2.imread(image_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # -------------------------------------------------------------------------
            # LANGKAH TAMBAHAN: Smoothing (Gaussian Blur)
            # -------------------------------------------------------------------------
            # Menerapkan Gaussian Blur untuk mengurangi noise pada gambar grayscale
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            # -------------------------------------------------------------------------
            # METODE 1: Thresholding Segmentation (Otsu Thresholding)
            # -------------------------------------------------------------------------
            _, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # -------------------------------------------------------------------------
            # METODE 2: Clustering Segmentation (K-Means Clustering)
            # -------------------------------------------------------------------------
            Z = img.reshape((-1, 3)).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
            K = 3  
            _, labels, centers = cv2.kmeans(Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            centers = np.uint8(centers)
            seg_kmeans = centers[labels.flatten()].reshape(img.shape)
            seg_kmeans_rgb = cv2.cvtColor(seg_kmeans, cv2.COLOR_BGR2RGB)

            # -------------------------------------------------------------------------
            # METODE 3: Edge-based Segmentation (Canny Edge + Contours)
            # -------------------------------------------------------------------------
            # Menggunakan hasil 'blur' yang sudah dibuat di atas untuk deteksi tepi yang lebih bersih
            edges = cv2.Canny(blur, 30, 150)
            dilated = cv2.dilate(edges, (1, 1), iterations=2)
            contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            seg_edge_rgb = img_rgb.copy()
            cv2.drawContours(seg_edge_rgb, contours, -1, (0, 255, 0), 2)
            seg_edge_bgr = cv2.cvtColor(seg_edge_rgb, cv2.COLOR_RGB2BGR)

            # -------------------------------------------------------------------------
            # METODE 4: Region-based Segmentation (Watershed Algorithm)
            # -------------------------------------------------------------------------
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            kernel = np.ones((3, 3), np.uint8)
            opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            _, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            unknown = cv2.subtract(sure_bg, sure_fg)
            
            _, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0
            
            img_watershed = img.copy()
            markers = cv2.watershed(img_watershed, markers)
            img_watershed[markers == -1] = [0, 0, 255] # Garis batas merah
            seg_watershed_rgb = cv2.cvtColor(img_watershed, cv2.COLOR_BGR2RGB)

            # -------------------------------------------------------------------------
            # PROSES PENYIMPANAN OTOMATIS
            # -------------------------------------------------------------------------
            base_name = os.path.splitext(image_name)[0]
            
            # 1. Simpan hasil potongan gambar per proses (termasuk hasil smoothing)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_0_smoothed.jpg"), blur)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_1_thresholding.jpg"), th_otsu)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_2_clustering.jpg"), seg_kmeans)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_3_edge_based.jpg"), seg_edge_bgr)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_4_region_based.jpg"), img_watershed)

            # 2. Membuat Grid Plot Ringkasan 2x3 Menggunakan Matplotlib
            plt.figure(figsize=(18, 12))

            # Kolom 1 - Baris 1: Original Image
            plt.subplot(2, 3, 1)
            plt.imshow(img_rgb)
            plt.title(f"Original ({image_name})")
            plt.axis("off")

            # Kolom 2 - Baris 1: Smoothed Image (Request Tambahan Anda)
            plt.subplot(2, 3, 2)
            plt.imshow(blur, cmap='gray')
            plt.title('1. Smoothed Grayscale Image')
            plt.axis('off')

            # Kolom 3 - Baris 1: Thresholding
            plt.subplot(2, 3, 3)
            plt.imshow(th_otsu, cmap="gray")
            plt.title("2. Thresholding (Otsu)")
            plt.axis("off")

            # Kolom 1 - Baris 2: Clustering
            plt.subplot(2, 3, 4)
            plt.imshow(seg_kmeans_rgb)
            plt.title("3. Clustering (K-Means)")
            plt.axis("off")

            # Kolom 2 - Baris 2: Edge-based
            plt.subplot(2, 3, 5)
            plt.imshow(seg_edge_rgb)
            plt.title("4. Edge-based (Contours)")
            plt.axis("off")

            # Kolom 3 - Baris 2: Region-based
            plt.subplot(2, 3, 6)
            plt.imshow(seg_watershed_rgb)
            plt.title("5. Region-based (Watershed)")
            plt.axis("off")

            plt.tight_layout()
            
            # 3. Simpan gambar ringkasan grid komplit ke folder output
            grid_save_path = os.path.join(output_dir, f"{base_name}_perbandingan_grid.png")
            plt.savefig(grid_save_path, dpi=300)
            plt.close() 
            
            print(f"   [SUKSES] Hasil pemrosesan & grid plot disimpan di '{output_dir}/'")

        print("\nSemua proses selesai! Silakan periksa folder 'Hasil praktikum'.")