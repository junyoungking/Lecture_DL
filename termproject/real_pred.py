import matplotlib.pyplot as plt
import pandas as pd
# 파일 재로드
df = pd.read_csv("./predictions_results.csv")

# 실제 AV (빨간 점) & 예측 AV (파란 점)
real_vals = df[['Valence_Real', 'Arousal_Real']].values
pred_vals = df[['Valence_Pred', 'Arousal_Pred']].values

# 산점도 시각화
plt.figure(figsize=(8, 6))
plt.scatter(real_vals[:, 0], real_vals[:, 1], color='red', label='Real AV', alpha=0.7)
plt.scatter(pred_vals[:, 0], pred_vals[:, 1], color='blue', label='Predicted AV', alpha=0.7)
plt.xlabel('Valence')
plt.ylabel('Arousal')
plt.title('AV Space Distribution (Red: Real, Blue: Predicted)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 점들을 선으로 연결 (같은 row의 real→pred 방향)
plt.figure(figsize=(8, 6))

for _, row in df.iterrows():
    # 실선: real → pred
    plt.plot(
        [row['Valence_Real'], row['Valence_Pred']],
        [row['Arousal_Real'], row['Arousal_Pred']],
        color='gray', linestyle='-', alpha=0.4
    )

# 산점도
plt.scatter(df['Valence_Real'], df['Arousal_Real'], color='red', label='Real AV', alpha=0.8)
plt.scatter(df['Valence_Pred'], df['Arousal_Pred'], color='blue', label='Predicted AV', alpha=0.8)

plt.xlabel('Valence')
plt.ylabel('Arousal')
plt.title('AV Space with Real→Predicted Connections')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
