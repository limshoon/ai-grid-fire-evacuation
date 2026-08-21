import cv2
import numpy as np
from PIL import Image

class BlueprintTo3D:
    def __init__(self, grid_size=(8, 8), num_floors=3):
        self.grid_size = grid_size
        self.num_floors = num_floors

    def load_and_preprocess(self, image_path):
        """
        도면 이미지를 로드하고 전처리(그레이스케일, 이진화)합니다.
        """
        # 이미지 읽기
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"이미지를 불러올 수 없습니다: {image_path}")
        
        # 그레이스케일 변환
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 이진화 (벽은 검은색(0), 배경은 흰색(255) 가정)
        # 상황에 따라 cv2.THRESH_BINARY_INV 사용 가능
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        
        return binary, img

    def map_to_grid(self, binary_img):
        """
        이진화된 이미지를 N x N 그리드로 매핑합니다.
        """
        h, w = binary_img.shape
        cell_h, cell_w = h // self.grid_size[0], w // self.grid_size[1]
        
        grid_2d = np.zeros(self.grid_size, dtype=int)
        
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                cell = binary_img[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                # 셀 내부에 검은색(벽) 픽셀이 일정 비율 이상이면 벽으로 간주
                if np.mean(cell) > 50:  # 임계값 조절 가능
                    grid_2d[i, j] = 1  # 1: 벽(Wall)
                    
        return grid_2d

    def identify_features_by_color(self, original_img):
        """
        색상을 기반으로 특수 구조물(계단, 출구 등)을 인식합니다.
        예: 빨간색은 화재점, 파란색은 계단, 초록색은 출구 등
        """
        h, w, _ = original_img.shape
        cell_h, cell_w = h // self.grid_size[0], w // self.grid_size[1]
        
        features = {"stairs": [], "exits": [], "fires": []}
        
        # 간단한 색상 인식 로직 (HSV 공간 권장)
        hsv = cv2.cvtColor(original_img, cv2.COLOR_BGR2HSV)
        
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                cell = hsv[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                avg_color = np.mean(cell, axis=(0, 1))
                
                # 파란색 계열 (계단)
                if 100 <= avg_color[0] <= 140 and avg_color[1] > 50:
                    features["stairs"].append((i, j))
                # 초록색 계열 (출구)
                elif 40 <= avg_color[0] <= 80 and avg_color[1] > 50:
                    features["exits"].append((i, j))
                    
        return features

    def construct_3d_model(self, grid_2d, features):
        """
        2D 그리드와 특징 데이터를 바탕으로 3D 구조를 생성합니다.
        """
        # (X, Y, Z) 형태의 그리드 생성 (Z: 층)
        model_3d = np.zeros((self.grid_size[0], self.grid_size[1], self.num_floors), dtype=int)
        
        for z in range(self.num_floors):
            model_3d[:, :, z] = grid_2d
            
        return {
            "structure": model_3d,
            "stairs": features["stairs"],
            "exits": features["exits"]
        }

# 사용 예시 (테스트용)
if __name__ == "__main__":
    # 실제 파일이 없을 경우를 대비해 더미 이미지 생성 로직 등을 추가할 수 있음
    print("BlueprintTo3D 모듈 로드 완료. 실제 도면 이미지가 필요합니다.")
