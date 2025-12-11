import os
import json
from mutagen.easyid3 import EasyID3

# MP3 폴더 경로
src_root = r"/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_small"

# JSON 저장 루트 경로
json_root = r"/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_small_metadata"

# 메타데이터 추출 함수
def extract_metadata(mp3_path):
    try:
        tags = EasyID3(mp3_path)
        return {
            'title': tags.get('title', [''])[0],
            'artist': tags.get('artist', [''])[0],
            'album': tags.get('album', [''])[0],
            'tracknumber': tags.get('tracknumber', [''])[0],
            'genre': tags.get('genre', [''])[0],
        }
    except Exception:
        return {}

# 전체 MP3 파일 순회 및 메타데이터 추출
for dirpath, _, filenames in os.walk(src_root):
    for file in filenames:
        if file.lower().endswith(".mp3"):
            mp3_path = os.path.join(dirpath, file)

            rel_path = os.path.relpath(dirpath, src_root)
            json_dir = os.path.join(json_root, rel_path)
            os.makedirs(json_dir, exist_ok=True)

            base = os.path.splitext(file)[0]
            json_path = os.path.join(json_dir, base + "_meta.json")

            try:
                metadata = extract_metadata(mp3_path)
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)
                print(f" 메타데이터 저장 완료: {file}")
            except Exception as e:
                print(f" 실패: {file} — {e}")
