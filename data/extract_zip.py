import zipfile

zip_path = "data/data_object_image_2.zip"
extract_path = "kitti"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

print("Ekstraksi selesai.")