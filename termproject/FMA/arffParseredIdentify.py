import os
import pandas as pd


input_folder = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_features_arffConverted"  # ARFF → CSV로만 변환된 파일들
output_folder = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_features_arffConverted_Identified"  # 최종 출력 경로
deam_feature_path = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/DEAM/features/features/7.csv"  # DEAM 기준 feature 구조

os.makedirs(output_folder, exist_ok=True)


deam_features = pd.read_csv(deam_feature_path, sep=";").columns.tolist()


def convert_arff_to_deam_csv(input_file, output_file, feature_list):
    try:
        df = pd.read_csv(input_file)

        # 1. frameTime 제거
        df = df.drop(columns=["frameTime"], errors="ignore")

        # 2. 문자열 → float 강제 변환, 완전 결측 행 제거
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")

        # 3. 평균 벡터로 변환 (1곡 = 1행)
        df_mean = df.mean().to_frame().T.fillna(0)

        # 4. DEAM feature 순서/구조에 맞추기
        aligned = pd.DataFrame()
        for f in feature_list:
            aligned[f] = df_mean[f] if f in df_mean.columns else None

        # 5. 저장
        aligned.to_csv(output_file, index=False)
        return True
    except Exception as e:
        print(f"변환 실패: {input_file} — {e}")
        return False

# 전체 반복 처리
for file in os.listdir(input_folder):
    if file.endswith(".csv"):
        input_path = os.path.join(input_folder, file)
        output_name = file.replace(".csv", "_fma.csv")
        output_path = os.path.join(output_folder, output_name)

        success = convert_arff_to_deam_csv(input_path, output_path, deam_features)
        if success:
            print(f"변환 완료: {output_name}")