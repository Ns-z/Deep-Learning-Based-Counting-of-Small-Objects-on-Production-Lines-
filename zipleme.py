#----------------------------------------------
#--- Author         : Enes Gazioglu
#--- Date           : 05.06.2024
#----------------------------------------------


import os
import shutil
import random
from zipfile import ZipFile


def split_and_zip_data(datapath, zip_name):
    # Hedef klasörlerin oluşturulması
    target_folders = ['train', 'validation', 'test']
    for folder in target_folders:
        folder_path = os.path.join(datapath, folder)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

    # Veri dosyalarını al
    data_files = os.listdir(datapath)
    xml_files = [file for file in data_files if file.endswith('.xml')]

    # Rastgele sırala
    random.shuffle(xml_files)

    # Veri kümesini üçe ayır
    total_files = len(xml_files)
    train_split = int(0.7 * total_files)
    validation_split = int(0.2 * total_files)

    # XML dosyalarını gruplara ayır
    train_xml = xml_files[:train_split]
    validation_xml = xml_files[train_split:train_split + validation_split]
    test_xml = xml_files[train_split + validation_split:]

    # XML dosyalarına karşılık gelen fotoğrafları bul
    train_images = [file.replace('.xml', '.jpg') for file in train_xml]
    validation_images = [file.replace('.xml', '.jpg') for file in validation_xml]
    test_images = [file.replace('.xml', '.jpg') for file in test_xml]

    # Grupları ilgili klasörlere kopyala
    for xml_file, img_file in zip(train_xml, train_images):
        shutil.copy(os.path.join(datapath, xml_file), os.path.join(datapath, 'train', xml_file))
        shutil.copy(os.path.join(datapath, img_file), os.path.join(datapath, 'train', img_file))

    for xml_file, img_file in zip(validation_xml, validation_images):
        shutil.copy(os.path.join(datapath, xml_file), os.path.join(datapath, 'validation', xml_file))
        shutil.copy(os.path.join(datapath, img_file), os.path.join(datapath, 'validation', img_file))

    for xml_file, img_file in zip(test_xml, test_images):
        shutil.copy(os.path.join(datapath, xml_file), os.path.join(datapath, 'test', xml_file))
        shutil.copy(os.path.join(datapath, img_file), os.path.join(datapath, 'test', img_file))

    # Tüm klasörleri tek bir zip dosyasına sıkıştır
    with ZipFile(os.path.join(datapath, zip_name), 'w') as zipf:
        for folder in target_folders:
            folder_path = os.path.join(datapath, folder)
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    zipf.write(os.path.join(root, file), os.path.relpath(os.path.join(root, file), datapath))

    # Oluşturulan klasörleri sil
    for folder in target_folders:
        folder_path = os.path.join(datapath, folder)
        shutil.rmtree(folder_path)

# Fonksiyonu kullanarak veri bölme ve sıkıştırma işlemini gerçekleştirme
#datapath = "/home/enesg/Desktop/denemeler/output_frames/autolabel_results"
#zip_name = "bolt.zip"
#split_and_zip_data(datapath, zip_name)
