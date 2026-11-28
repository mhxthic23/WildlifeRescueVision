"""
Script untuk mengompres datasets/processed menjadi colab_dataset_m43.zip
untuk diunggah ke Google Drive / Google Colab untuk training M4.3.
"""
from __future__ import annotations
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "datasets" / "processed"
OUTPUT_ZIP = ROOT / "outputs" / "colab_dataset_m43"

def main():
    print("=" * 60)
    print("M4.3: Menyiapkan ZIP Dataset untuk Google Colab")
    print("=" * 60)
    if not PROCESSED_DIR.is_dir():
        raise SystemExit(f"Direktori {PROCESSED_DIR} tidak ditemukan.")
    
    print(f"Sumber dataset: {PROCESSED_DIR}")
    print(f"Target archive: {OUTPUT_ZIP}.zip")
    print("Mengompresi dataset (proses ini memerlukan waktu 1-2 menit)...")
    
    start_time = time.time()
    zip_path = shutil.make_archive(
        base_name=str(OUTPUT_ZIP),
        format="zip",
        root_dir=str(PROCESSED_DIR)
    )
    elapsed = time.time() - start_time
    size_mb = Path(zip_path).stat().st_size / (1024 * 1024)
    print(f"[OK] Selesai dalam {elapsed:.1f} detik.")
    print(f"[OK] File dibuat: {zip_path} ({size_mb:.2f} MB)")
    print("=" * 60)
    print("File ZIP siap diunggah ke Google Drive untuk diekstrak di Colab.")

if __name__ == "__main__":
    main()
