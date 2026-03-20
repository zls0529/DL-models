import os
import pandas as pd
import xml.etree.ElementTree as ET

# Load the CSV file
csv_file_path = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\metadata_converted.csv'
df = pd.read_csv(csv_file_path)


# Function to create XML for each image
def create_xml(row, output_folder):
    annotation = ET.Element("annotation")

    folder = ET.SubElement(annotation, "folder")
    folder.text = "VOC2007"

    filename = ET.SubElement(annotation, "filename")
    filename.text = row['img_name']

    source = ET.SubElement(annotation, "source")
    database = ET.SubElement(source, "database")
    database.text = "The VOC2007 Database"
    annotation_source = ET.SubElement(source, "annotation")
    annotation_source.text = "PASCAL VOC2007"
    image = ET.SubElement(source, "image")
    image.text = "flickr"
    flickrid = ET.SubElement(source, "flickrid")
    flickrid.text = "341012865"

    owner = ET.SubElement(annotation, "owner")
    flickrid_owner = ET.SubElement(owner, "flickrid")
    flickrid_owner.text = "zls"
    name = ET.SubElement(owner, "name")
    name.text = "lung_nodule"

    size = ET.SubElement(annotation, "size")
    width = ET.SubElement(size, "width")
    width.text = "1024"
    height = ET.SubElement(size, "height")
    height.text = "1024"
    depth = ET.SubElement(size, "depth")
    depth.text = "1"

    segmented = ET.SubElement(annotation, "segmented")
    segmented.text = "0"

    if row['label'] != 0:
        object_elem = ET.SubElement(annotation, "object")
        name = ET.SubElement(object_elem, "name")
        name.text = "nodule"
        pose = ET.SubElement(object_elem, "pose")
        pose.text = "Frontal"
        truncated = ET.SubElement(object_elem, "truncated")
        truncated.text = "0"
        difficult = ET.SubElement(object_elem, "difficult")
        difficult.text = "0"

        bndbox = ET.SubElement(object_elem, "bndbox")
        xmin = ET.SubElement(bndbox, "xmin")
        xmin.text = str(row['xmin'])
        ymin = ET.SubElement(bndbox, "ymin")
        ymin.text = str(row['ymin'])
        xmax = ET.SubElement(bndbox, "xmax")
        xmax.text = str(row['xmax'])
        ymax = ET.SubElement(bndbox, "ymax")
        ymax.text = str(row['ymax'])

    tree = ET.ElementTree(annotation)
    output_path = os.path.join(output_folder, os.path.splitext(row['img_name'])[0] + '.xml')
    tree.write(output_path)


# Define output folder
output_folder = r'C:\Users\Administrator\Desktop\faster-rcnn-pytorch-master\VOCdevkit\VOC2007\Annotations'
os.makedirs(output_folder, exist_ok=True)

# Create XML files for each row in the dataframe
for index, row in df.iterrows():
    create_xml(row, output_folder)

print(f"XML files have been created in the folder: {output_folder}")
