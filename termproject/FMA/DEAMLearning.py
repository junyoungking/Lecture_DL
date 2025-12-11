import os
import pandas as pd
from tqdm import tqdm
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import numpy as np

# 1. 경로 설정
feature_dir = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/DEAM/features/features"
label_csv_1 = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/DEAM/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv"
label_csv_2 = "/Users/dgo/Desktop/CODING/DeepLearning/Team6/DEAM/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_2000_2058.csv"

# 2. 라벨 로딩 및 정리
df1 = pd.read_csv(label_csv_1)
df2 = pd.read_csv(label_csv_2)

# 컬럼 이름 앞뒤 공백 제거
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

# 병합
labels_df = pd.concat([df1, df2], ignore_index=True)

# song_id를 4자리 문자열로 변환 (0001 ~ 2058)
labels_df["song_id"] = labels_df["song_id"].astype(str).str.zfill(4)

# 필요한 컬럼만 추출
labels_dict = labels_df.set_index("song_id")[["arousal_mean", "valence_mean"]].to_dict("index")

# 3. 특징 불러오기 및 라벨 병합
samples = []

for song_id in tqdm(labels_dict.keys(), desc=" 특징 불러오는 중"):
    feature_path = os.path.join(feature_dir, f"{song_id}.csv")
    if not os.path.exists(feature_path):
        continue

    try:
        df = pd.read_csv(feature_path, sep=';').dropna()

        if "frameTime" in df.columns:
            df = df.drop(columns=["frameTime"])

        # 평균값 기반 가로 벡터로 정리
        df_mean = df.mean().to_frame().T
        df_mean["song_id"] = song_id
        df_mean["arousal"] = labels_dict[song_id]["arousal_mean"]
        df_mean["valence"] = labels_dict[song_id]["valence_mean"]
        samples.append(df_mean)

    except Exception as e:
        print(f" 에러 발생 - {song_id}: {e}")

# 4. 데이터프레임 결합
data = pd.concat(samples, ignore_index=True)
X = data.drop(columns=["song_id", "arousal", "valence"])
y_arousal = data["arousal"]
y_valence = data["valence"]

# 5. Arousal 모델 학습 및 평가
X_train, X_test, yA_train, yA_test = train_test_split(X, y_arousal, test_size=0.2, random_state=42)
model_arousal = RandomForestRegressor(n_estimators=100).fit(X_train, yA_train)
predA = model_arousal.predict(X_test)
rmse_arousal = np.sqrt(mean_squared_error(yA_test, predA))
print(f"[Arousal] R²: {r2_score(yA_test, predA):.3f}, RMSE: {rmse_arousal:.3f}")

# 6. Valence 모델 학습 및 평가
X_train, X_test, yV_train, yV_test = train_test_split(X, y_valence, test_size=0.2, random_state=42)
model_valence = RandomForestRegressor(n_estimators=100).fit(X_train, yV_train)
predV = model_valence.predict(X_test)
rmse_valence = np.sqrt(mean_squared_error(yV_test, predV))
print(f"[Valence] R²: {r2_score(yV_test, predV):.3f}, RMSE: {rmse_valence:.3f}")

# 7. 모델 저장
joblib.dump(model_arousal, "rf_arousal.pkl")
joblib.dump(model_valence, "rf_valence.pkl")
print(" 모델 저장 완료: rf_arousal.pkl, rf_valence.pkl")
