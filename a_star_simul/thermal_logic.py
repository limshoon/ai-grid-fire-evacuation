import numpy as np

# 물성치 정의 (열전도율, 확산율 등에 영향을 주는 계수)
# 실제 물리량(W/mK 등)을 시뮬레이션 계수로 추상화
MATERIAL_PROPERTIES = {
    "CONCRETE": {
        "diffusion_mod": 0.15,      # 시멘트/콘크리트: 열 확산이 상대적으로 느림
        "heat_capacity": 0.8,       # 열 유지력
        "ignition_temp": 1000,      # 사실상 불에 타지 않음 (구조적 임계 온도)
    },
    "STEEL": {
        "diffusion_mod": 0.85,      # 철제 계단: 열전도가 매우 빠름
        "heat_capacity": 0.4,       # 금방 뜨거워짐
        "ignition_temp": 600,       # 고온에서 강도 약화 시작
    },
    "WOOD": {
        "diffusion_mod": 0.30,      # 목재: 열전도는 중간이나 발화 위험 높음
        "heat_capacity": 0.6,
        "ignition_temp": 250,       # 낮은 온도에서 발화
    },
    "AIR": {
        "diffusion_mod": 0.25,      # 일반 공기/공간
        "heat_capacity": 0.1,
        "ignition_temp": 300,
    }
}

def get_material_at(x, y, z, stairs_coords):
    """
    특정 좌표의 구조물 재질을 반환합니다.
    """
    if (x, y, z) in stairs_coords:
        return "STEEL"  # 계단은 철제라고 가정
    # 외벽이나 특정 구역을 콘크리트로 가정 (예시 로직)
    if x == 0 or x == 7 or y == 0 or y == 7:
        return "CONCRETE"
    return "AIR"

def calculate_thermal_weights(temperature_grid, flag_blocks, neighbors_list, stairs_coords):
    """
    온도, 재질, 장애물 정보를 바탕으로 이동 가중치를 계산합니다.
    """
    weights = {}
    for nb in neighbors_list:
        x, y, z = nb
        temp = temperature_grid[x][y][z]
        material = get_material_at(x, y, z, stairs_coords)
        
        # 기본 비용
        move_cost = 1.0
        
        # 재질에 따른 가중치 (계단은 이동 효율이 다를 수 있음)
        if material == "STEEL":
            move_cost *= 1.2
            
        # 온도 가중치 (재질별 임계 온도 고려)
        m_prop = MATERIAL_PROPERTIES[material]
        if temp > m_prop["ignition_temp"] * 0.8:
            move_cost += 15.0  # 구조적 위험 상태
        elif temp > 150:
            move_cost += 5.0
            
        if nb in flag_blocks:
            move_cost += 8.0
            
        weights[nb] = move_cost
        
    return weights

def update_temperature_diffusion_advanced(temperature, diffusion_rate, fire_temp, size, stairs_coords):
    """
    구조물 물성치를 고려한 고급 열 확산 시뮬레이션.
    """
    new_temp = temperature.copy()
    new_fires = set()
    dirs = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    
    for x in range(size):
        for y in range(size):
            for z in range(3):
                material = get_material_at(x, y, z, stairs_coords)
                m_prop = MATERIAL_PROPERTIES[material]
                
                # 재질별 확산 계수 적용
                current_diffusion = diffusion_rate * m_prop["diffusion_mod"]
                
                neighbor_temp = []
                for dx, dy, dz in dirs:
                    nx, ny, nz = x+dx, y+dy, z+dz
                    if 0 <= nx < size and 0 <= ny < size and 0 <= nz < 3:
                        neighbor_temp.append(temperature[nx][ny][nz])
                
                if neighbor_temp:
                    avg = sum(neighbor_temp) / len(neighbor_temp)
                    # 재질 물성치를 반영한 확산 방정식
                    delta = current_diffusion * (avg - temperature[x][y][z])
                    new_temp[x][y][z] = temperature[x][y][z] + delta
                
                # 재질별 발화 온도 확인
                if new_temp[x][y][z] > m_prop["ignition_temp"]:
                    new_fires.add((x, y, z))
                    new_temp[x][y][z] = fire_temp
                    
    return new_temp, new_fires
