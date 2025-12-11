import os
import pandas as pd
import joblib


input_folder = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_features_arffConverted_Identified"
output_csv = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_labeled_results.csv"
os.makedirs(os.path.dirname(output_csv), exist_ok=True)


model_arousal = joblib.load("/Users/dgo/Desktop/CODING/DeepLearning/Team6/rf_arousal.pkl")
model_valence = joblib.load("/Users/dgo/Desktop/CODING/DeepLearning/Team6/rf_valence.pkl")
features = model_arousal.feature_names_in_

results = []
errors = []

#  라벨링 예측 반복
for filename in os.listdir(input_folder):
    if filename.endswith("_fma.csv"):
        try:
            file_path = os.path.join(input_folder, filename)
            df = pd.read_csv(file_path)

            #  feature 정렬 + NaN 처리
            df = df[features].apply(pd.to_numeric, errors="coerce").fillna(0)

            # 예측
            arousal = float(model_arousal.predict(df)[0])
            valence = float(model_valence.predict(df)[0])

            results.append({
                "id": filename.replace("_fma.csv", ""),
                "arousal": arousal,
                "valence": valence
            })
        except Exception as e:
            errors.append({"file": filename, "error": str(e)})
            print(f"오류 - {filename}: {e}")

pd.DataFrame(results).to_csv(output_csv, index=False)
if errors:
    pd.DataFrame(errors).to_csv(output_csv.replace(".csv", "_errors.csv"), index=False)

print(f 완료: {len(results)}곡 라벨링 성공 / {len(errors)}곡 실패")