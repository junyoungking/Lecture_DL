import os
import xml.etree.ElementTree as ET

# 클래스 매핑
CLASS_MAP = {
    'without_mask': 0,
    'with_mask': 1,
    'mask_weared_incorrect': 2
}

def convert_bbox_to_yolo(bbox, img_width, img_height):
    xmin, ymin, xmax, ymax = bbox
    x_center = (xmin + xmax) / 2 / img_width
    y_center = (ymin + ymax) / 2 / img_height
    width = (xmax - xmin) / img_width
    height = (ymax - ymin) / img_height
    return x_center, y_center, width, height

def convert_voc_to_yolo(annotation_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    xml_files = [f for f in os.listdir(annotation_dir) if f.endswith('.xml')]

    for xml_file in xml_files:
        xml_path = os.path.join(annotation_dir, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        image_width = int(root.find('size/width').text)
        image_height = int(root.find('size/height').text)

        yolo_lines = []

        for obj in root.findall('object'):
            class_name = obj.find('name').text
            if class_name not in CLASS_MAP:
                continue

            class_id = CLASS_MAP[class_name]
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)

            x_center, y_center, width, height = convert_bbox_to_yolo(
                (xmin, ymin, xmax, ymax), image_width, image_height
            )

            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            yolo_lines.append(yolo_line)

        # 저장
        txt_filename = os.path.splitext(xml_file)[0] + ".txt"
        txt_path = os.path.join(output_dir, txt_filename)
        with open(txt_path, "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"변환 완료: {len(xml_files)}개 파일이 {output_dir}에 저장되었습니다.")

# 예시 사용
if __name__ == "__main__":
    convert_voc_to_yolo(
        annotation_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\annotations",
        output_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\annotations_yolo"
    )
    convert_voc_to_yolo(
        annotation_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\test_annotations",
        output_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\test_annotations_yolo"
    )
    convert_voc_to_yolo(
        annotation_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\val_annotations",
        output_dir=r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\val_annotations_yolo"
    )

