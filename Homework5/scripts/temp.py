import os

bad_files = []
label_dir = r"C:\Users\kojy1\PycharmProjects\PythonProject\Homework5\data\mask_archive\val_labels"

for file in os.listdir(label_dir):
    if file.endswith(".txt"):
        with open(os.path.join(label_dir, file), "r") as f:
            lines = f.readlines()
            if not lines:
                bad_files.append(file)
            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    bad_files.append(file)
                    break

print("비어있거나 잘못된 라벨 파일:", set(bad_files))