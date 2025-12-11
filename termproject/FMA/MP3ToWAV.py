import os
import subprocess

# 원본 mp3가 있는 폴더
src_root = r"/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_small"
# 변환된 wav 저장 폴더
dst_root = r"/Users/dgo/Desktop/CODING/DeepLearning/Team6/fma_small_wav"

# 전체 mp3 순회
for dirpath, _, filenames in os.walk(src_root):
    for file in filenames:
        if file.lower().endswith(".mp3"):
            mp3_path = os.path.join(dirpath, file)

            # 상대 경로 유지하면서 wav 폴더에 저장
            rel_path = os.path.relpath(dirpath, src_root)
            wav_dir = os.path.join(dst_root, rel_path)
            os.makedirs(wav_dir, exist_ok=True)

            wav_filename = os.path.splitext(file)[0] + ".wav"
            wav_path = os.path.join(wav_dir, wav_filename)

            # ffmpeg 명령어 구성
            command = [
                "ffmpeg",
                "-y",                 # 덮어쓰기 허용
                "-i", mp3_path,       # 입력 파일
                "-ar", "16000",       # 16kHz 샘플링
                "-ac", "1",           # Mono
                "-sample_fmt", "s16", # 16-bit PCM
                wav_path              # 출력 파일
            ]

            # 실행
            try:
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f" {file} → {wav_filename}")
            except subprocess.CalledProcessError:
                print(f" 변환 실패: {file}")