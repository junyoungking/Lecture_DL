import os
import cv2
import numpy as np
import pickle
import shutil
import insightface
import warnings


def cosine_similarity(a, b):
    """두 임베딩 간의 cosine similarity 계산 (입력을 numpy array로 변환 후 평탄화)"""
    a = np.array(a).flatten()
    b = np.array(b).flatten()
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def imread_unicode(filepath):
    """
    한글 경로 문제 해결:
    np.fromfile와 cv2.imdecode를 사용하여 이미지를 읽어옵니다.
    """
    data = np.fromfile(filepath, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def load_cache(cache_file):
    """캐시 파일 로드 (없으면 빈 딕셔너리 반환)"""
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cache = pickle.load(f)
        print(f"캐시 파일을 불러왔습니다: {cache_file}")
    else:
        cache = {}
    return cache


def save_cache(cache, cache_file):
    """캐시 내용을 파일에 저장"""
    with open(cache_file, 'wb') as f:
        pickle.dump(cache, f)


def compute_embedding(image_path, model):
    """
    이미지에서 얼굴 검출 후 가장 신뢰도 높은 얼굴의 임베딩을 반환합니다.
    문제가 있을 경우 None을 반환합니다.
    """
    image = imread_unicode(image_path)
    if image is None:
        print(f"이미지를 불러올 수 없습니다: {image_path}")
        return None
    faces = model.get(image)
    if not faces:
        print(f"얼굴이 검출되지 않았습니다: {image_path}")
        return None
    # 가장 높은 det_score를 가진 얼굴의 임베딩 선택
    face = max(faces, key=lambda x: x.get('det_score', 0))
    return face.embedding


def process_matched_images(test_folder, gallery_folder, model, threshold, cache, cache_file, output_folder):
    """
    test_folder(쿼리 이미지, target)의 각 이미지에 대해 임베딩을 계산하고,
    gallery_folder(예: celeb)의 각 이미지와 cosine similarity를 비교합니다.

    임계값(threshold) 이상인 경우, 해당 gallery 이미지를
    output_folder(예: matched) 내 test 이미지 이름의 하위 폴더에 복사합니다.
    """
    os.makedirs(output_folder, exist_ok=True)

    # gallery 이미지들의 임베딩을 미리 계산하여 캐싱
    gallery_embeddings = {}
    for filename in os.listdir(gallery_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            gallery_path = os.path.join(gallery_folder, filename)
            emb = None
            if gallery_path in cache:
                emb = cache[gallery_path]
            else:
                emb = compute_embedding(gallery_path, model)
                if emb is not None:
                    cache[gallery_path] = emb
            if emb is not None:
                gallery_embeddings[gallery_path] = emb

    # 각 테스트 이미지에 대해 gallery 이미지와 비교
    for test_filename in os.listdir(test_folder):
        if test_filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            test_path = os.path.join(test_folder, test_filename)
            test_emb = None
            if test_path in cache:
                test_emb = cache[test_path]
            else:
                test_emb = compute_embedding(test_path, model)
                if test_emb is not None:
                    cache[test_path] = test_emb
            if test_emb is None:
                continue

            # 테스트 이미지 별로 결과 저장할 하위 폴더 생성
            test_output_folder = os.path.join(output_folder, os.path.splitext(test_filename)[0])
            os.makedirs(test_output_folder, exist_ok=True)

            # gallery 이미지들과 cosine similarity 계산
            for gallery_path, gallery_emb in gallery_embeddings.items():
                sim = cosine_similarity(test_emb, gallery_emb)
                if sim >= threshold:
                    gallery_filename = os.path.basename(gallery_path)
                    shutil.copy(gallery_path, os.path.join(test_output_folder, gallery_filename))
                    print(f"테스트 이미지: {test_filename}와 닮은 gallery 이미지: {gallery_filename} (유사도: {sim:.4f})")

    save_cache(cache, cache_file)


def main():
    # 경로 설정
    test_folder = r"C:\Users\kojy1\PycharmProjects\PythonProject\face_detection\data\target"  # 테스트 데이터셋 (쿼리)
    gallery_folder = r"C:\Users\kojy1\PycharmProjects\PythonProject\face_detection\data\celeb"  # 갤러리 데이터셋
    output_folder = r"C:\Users\kojy1\PycharmProjects\PythonProject\face_detection\data\matched"  # 매칭된 이미지 저장 폴더
    cache_file = "embedding_cache1.pkl"
    threshold = 0.5  # cosine similarity 임계값 (필요에 따라 조정)

    # InsightFace FaceAnalysis 모델 준비 (CPU 사용)
    model = insightface.app.FaceAnalysis()
    model.prepare(ctx_id=0, det_size=(640, 640))

    cache = load_cache(cache_file)

    print("테스트 이미지와 gallery 이미지 간 매칭 진행 중...")
    process_matched_images(test_folder, gallery_folder, model, threshold, cache, cache_file, output_folder)
    print("매칭 이미지 저장 완료!")


if __name__ == "__main__":
    main()
