import cv2
import numpy as np
from blueprint_to_3d import BlueprintTo3D

def create_sample_blueprint(path):
    # 200x200 흰색 배경 이미지 생성
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    
    # 외벽 그리기 (검은색)
    cv2.rectangle(img, (10, 10), (190, 190), (0, 0, 0), 2)
    
    # 내부 벽 그리기
    cv2.line(img, (100, 10), (100, 100), (0, 0, 0), 2)
    
    # 계단 표시 (파란색) - (2, 2) 그리드 근처
    cv2.rectangle(img, (50, 50), (70, 70), (255, 0, 0), -1)
    
    # 출구 표시 (초록색) - (7, 7) 그리드 근처
    cv2.rectangle(img, (170, 170), (190, 190), (0, 255, 0), -1)
    
    cv2.imwrite(path, img)
    print(f"샘플 도면 생성 완료: {path}")

def test_recognition():
    path = "sample_blueprint.png"
    create_sample_blueprint(path)
    
    parser = BlueprintTo3D(grid_size=(8, 8), num_floors=3)
    
    # 1. 전처리
    binary, original = parser.load_and_preprocess(path)
    
    # 2. 그리드 매핑
    grid_2d = parser.map_to_grid(binary)
    print("\n[인식된 2D 그리드 구조 (1: 벽, 0: 통로)]")
    print(grid_2d)
    
    # 3. 색상 기반 특징 인식
    features = parser.identify_features_by_color(original)
    print("\n[인식된 특수 구조물]")
    print(f"계단 위치: {features['stairs']}")
    print(f"출구 위치: {features['exits']}")
    
    # 4. 3D 모델 생성
    model_3d_data = parser.construct_3d_model(grid_2d, features)
    print("\n3D 모델 구조화 완료.")
    print(f"최종 3D 그리드 크기: {model_3d_data['structure'].shape}")

if __name__ == "__main__":
    test_recognition()
