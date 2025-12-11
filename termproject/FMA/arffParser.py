import os
import arff
import pandas as pd

# 🔧 경로 설정
input_folder = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_features"       # ARFF 형식 .csv 파일이 있는 폴더
output_folder = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_features_arffConverted" # 변환된 CSV 파일 저장 폴더
os.makedirs(output_folder, exist_ok=True)


def convert_arff_csv(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
        decoder = arff.load(f)
        headers = [attr[0] for attr in decoder['attributes']]
        df = pd.DataFrame(decoder['data'], columns=headers)
        df.to_csv(output_path, index=False)


for file in os.listdir(input_folder):
    if file.lower().endswith(".csv"):  # .arff 확장자가 아니라 .csv지만 내부는 ARFF
        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, file.replace(".csv", "_converted.csv"))

        try:
            convert_arff_csv(input_path, output_path)
            print(f" 변환 완료: {file}")
        except Exception as e:
            print(f" 변환 실패: {file} — {e}")
