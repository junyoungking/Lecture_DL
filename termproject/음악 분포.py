import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 1. FMA 데이터 로드
music_df = pd.read_csv("FMA/fma_labeled_results.csv")

# 2. Arousal & Valence 리스케일 (1 ~ 9 범위)
scaler_ar = MinMaxScaler(feature_range=(1, 9))
scaler_va = MinMaxScaler(feature_range=(1, 9))

music_df['arousal_rescaled'] = scaler_ar.fit_transform(music_df[['arousal']])
music_df['valence_rescaled'] = scaler_va.fit_transform(music_df[['valence']])

# 3. 산점도 시각화
plt.figure(figsize=(8, 6))
plt.scatter(music_df['valence_rescaled'], music_df['arousal_rescaled'],
            color='green', alpha=0.5, s=10)
plt.xlabel('Valence (Rescaled to 1–9)')
plt.ylabel('Arousal (Rescaled to 1–9)')
plt.title('Rescaled Arousal-Valence Distribution of FMA Dataset (1–9 Range)')
plt.grid(True)
plt.tight_layout()
plt.show()
