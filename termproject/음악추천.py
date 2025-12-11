import numpy as np
import pandas as pd
import os
import json
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# === 1. 음악 데이터 로드 및 정규화 ===
music_df = pd.read_csv("./FMA/fma_labeled_results.csv")
music_df['id'] = music_df['id'].astype(str)

arousal_scaler = MinMaxScaler(feature_range=(1, 9))
valence_scaler = MinMaxScaler(feature_range=(1, 9))
music_df['arousal_norm'] = arousal_scaler.fit_transform(music_df[['arousal']])
music_df['valence_norm'] = valence_scaler.fit_transform(music_df[['valence']])

music_av = music_df[['arousal_norm', 'valence_norm']].values
music_ids = music_df['id'].values

# === 2. JSON에서 타이틀 가져오기 함수 ===
def get_title_from_id(track_id, metadata_root="FMA/fma_small_metadata"):
    try:
        numeric_id = track_id.split('_')[0]
        folder = numeric_id[:3]
        json_path = os.path.join(metadata_root, folder, f"{numeric_id}_meta.json")
        with open(json_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        return meta.get('title', 'unknown')
    except Exception:
        return 'unknown: ' + str(track_id)

# === 3. 예측 결과 불러오기 ===
df = pd.read_csv("./predictions_results.csv")

# === 4. 추천 및 평가 ===
results = []
for _, row in df.iterrows():
    av_pred = np.array([row['Arousal_Pred'], row['Valence_Pred']])
    av_real = np.array([row['Arousal_Real'], row['Valence_Real']])

    # cosine similarity 기반 top-k 추천
    sims = cosine_similarity([av_pred], music_av)[0]
    top_k_idx = sims.argsort()[::-1][:10]
    top_k_ids = music_df.iloc[top_k_idx]['id'].tolist()
    top_k_avs = music_av[top_k_idx]
    top_k_titles = [get_title_from_id(tid) for tid in top_k_ids]

    avg_av = top_k_avs.mean(axis=0)
    rec_cos_sim = cosine_similarity([av_real], [avg_av])[0, 0]
    av_cos_sim = cosine_similarity([av_real], [av_pred])[0, 0]  # 추가된 부분

    results.append({
        'av_real': av_real.tolist(),
        'av_pred': av_pred.tolist(),
        'music_id': top_k_ids,
        'title': top_k_titles,
        'cosine_sim': rec_cos_sim,
        'av_cosine_sim': av_cos_sim  # 추가된 컬럼
    })

# === 5. 결과 저장 ===
results_df = pd.DataFrame(results)
results_df.to_csv("music_recommendation_results.csv", index=False, encoding='utf-8-sig')
print("✅결과 저장 완료: music_recommendation_results.csv")

# 전체 평균 출력
mean_cosine_sim = results_df['cosine_sim'].mean()
mean_av_cos_sim = results_df['av_cosine_sim'].mean()
print(" 평균 cosine similarity (추천 vs real):", mean_cosine_sim)
print(" 평균 cosine similarity (pred vs real):", mean_av_cos_sim)

from numpy.linalg import norm

from sklearn.metrics.pairwise import cosine_similarity
from numpy.linalg import norm
import numpy as np
import pandas as pd

cos_sims = []
euc_dists = []

for res in results:
    av_real = np.array(res['av_real'])

    # 추천된 음악 10곡의 평균 AV
    music_idxs = [music_df[music_df['id'] == tid].index[0] for tid in res['music_id']]
    rec_avs = music_av[music_idxs]
    avg_rec_av = rec_avs.mean(axis=0)

    # 참가자별 cosine similarity, euclidean distance
    cos_sim = cosine_similarity([av_real], [avg_rec_av])[0, 0]
    euc_dist = norm(av_real - avg_rec_av)

    cos_sims.append(cos_sim)
    euc_dists.append(euc_dist)

# 전체 평균 계산
mean_cos_sim = np.mean(cos_sims)
mean_euc_dist = np.mean(euc_dists)

# 저장
perf_df = pd.DataFrame([{
    'mean_cosine_sim': mean_cos_sim,
    'mean_euclidean_dist': mean_euc_dist
}])

perf_df.to_csv("performance.csv", index=False, encoding="utf-8-sig")
print("📁 performance.csv 저장 완료 (개별 평균 기반)")
print(f"🎯 평균 cosine similarity: {mean_cos_sim:.4f}")
print(f"📏 평균 euclidean distance: {mean_euc_dist:.4f}")

