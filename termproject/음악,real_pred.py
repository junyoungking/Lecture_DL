import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 1. FMA 음악 데이터 로드 및 리스케일 (1~9 범위)
music_df = pd.read_csv("FMA/fma_labeled_results.csv")
scaler_ar = MinMaxScaler(feature_range=(1, 9))
scaler_va = MinMaxScaler(feature_range=(1, 9))
music_df['arousal_rescaled'] = scaler_ar.fit_transform(music_df[['arousal']])
music_df['valence_rescaled'] = scaler_va.fit_transform(music_df[['valence']])

# 2. 예측 결과 CSV 로드
pred_df = pd.read_csv("predictions_results.csv")

# 3. 시각화
plt.figure(figsize=(8, 6))

# (1) 음악 AV 분포 (연녹색)
plt.scatter(music_df['valence_rescaled'], music_df['arousal_rescaled'],
            color='lightgreen', alpha=0.4, s=10, label='FMA Music (Rescaled)')

# (2) 실제 감정 AV (빨간 점)
plt.scatter(pred_df['Valence_Real'], pred_df['Arousal_Real'],
            color='red', label='Real AV', alpha=0.8)

# (3) 예측 감정 AV (파란 점)
plt.scatter(pred_df['Valence_Pred'], pred_df['Arousal_Pred'],
            color='blue', label='Predicted AV', alpha=0.8)

plt.xlabel('Valence (1–9)')
plt.ylabel('Arousal (1–9)')
plt.title('Combined AV Distribution: Music vs. Real vs. Predicted')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
