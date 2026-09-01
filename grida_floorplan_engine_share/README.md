# GRIDA Floorplan Engine MVP

## 시맨틱 건축 모델 기반 샘플 도면

10개 샘플 도면은 mm 단위 `SemanticBuildingModel` 하나에서 기술도면, 표시도면,
라우팅 마스크, 공간 그래프와 1920×1080 대피 안내 화면을 함께 생성합니다.

```powershell
.\.venv\Scripts\python.exe tools\generate_semantic_outputs.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe web_app.py
```

생성 결과는 `output\<sample>\` 아래의 `model`, `technical`, `routing`,
`display`, `validation` 폴더에 분리됩니다. 웹의 예시도면은 이 결과를
표시하고 동일한 `routing_mask.png`를 A* 입력으로 사용합니다.

법규 검토 결과는 자동 허가 판정이 아닙니다. 관할 지자체, 건축물의 실제
용도·층수·면적·방화구획·스프링클러 조건을 확정한 뒤 대한민국 건축사 및
소방기술자의 검토가 필요하며, 모든 결과는 `NOT FOR CONSTRUCTION`입니다.

GRIDA Floorplan Engine은 건물 도면에서 벽과 보행 가능 영역을 추출하고, 화재·차단·센서 위험도를 반영해 대피 경로를 계산한 뒤 2D·3D로 동기화하는 연구용 시뮬레이터입니다.

기본 도면 처리는 `opencv-python`, `numpy`, `scikit-image`, `networkx`만으로 오프라인 동작합니다. 필요할 때만 OpenAI Vision 의미 분석을 선택적으로 사용합니다. 웹 UI는 Flask 기반이며, 단방향 A*와 양방향 A*를 같은 조건에서 선택·비교할 수 있습니다.

## 설치 방법

```bash
cd grida_floorplan_engine
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## OpenAI API 키 설정

AI 도면 인식을 사용하려면 OpenAI API 키가 필요합니다. 키는 코드에 직접 적지 말고 환경변수나 `.env` 파일에 넣습니다.

Windows PowerShell에서 현재 터미널에만 설정:

```powershell
$env:OPENAI_API_KEY="sk-..."
```

Windows PowerShell에서 영구 설정:

```powershell
setx OPENAI_API_KEY "sk-..."
```

macOS/Linux:

```bash
export OPENAI_API_KEY="sk-..."
```

또는 `.env.example`을 복사해서 `.env` 파일을 만들고 값을 채웁니다.

```env
OPENAI_API_KEY=sk-...
```

`.env` 파일은 절대 GitHub에 올리지 마세요.

## 웹 UI 실행 방법

```bash
python web_app.py
```

브라우저에서 다음 주소를 엽니다.

```text
http://127.0.0.1:5001
```

웹 화면에서 PNG 또는 JPG 도면 이미지를 업로드하면 다음 결과를 바로 확인할 수 있습니다.

- 원본 위에 표시된 walkable skeleton overlay
- wall mask
- walkable mask
- skeleton
- pixel graph 노드/엣지 개수
- endpoint/junction 노드 후보 목록
- graph.json 열기
- AI 도면 인식 사용 시 semantic_result.json과 AI semantic overlay
- 위험도 기반 단방향 A* 또는 양방향 A* 경로
- 전방·역방향 탐색 셀 수와 양방향 탐색 만남 지점
- 최단 거리 기준 경로와 안전 점수 기준 경로 비교

### 단방향 A*와 양방향 A*

경로 도구의 `Search Algorithm`에서 다음 방식을 선택합니다.

- `Single A*`: 시작점에서 각 출구 방향으로 탐색합니다.
- `Bidirectional A*`: 시작점과 출구에서 동시에 탐색하고 두 탐색 영역을 연결합니다.

양방향 A*는 첫 만남을 즉시 정답으로 사용하지 않습니다. 전방·역방향 휴리스틱을
균형 잠재함수로 변환하고, 현재 연결 경로보다 더 저렴한 미탐색 경로가 없을 때만
종료합니다. 화재 위험도는 셀에 진입할 때 부과되므로 역방향 탐색에서도 원래
이동 방향의 비용을 계산합니다. 도면 구조와 위험도 분포에 따라 단방향 A*가 더
적은 셀을 탐색할 수도 있으므로 `Expanded Cells`를 함께 비교해야 합니다.

정보 표시선, 치수선, 문짝 실선이 벽으로 잡히는 경우 다음 값을 조절합니다.

- `최소 벽 길이`: 짧은 선분을 벽 후보에서 제외합니다. 문짝 실선이나 짧은 기호가 벽으로 잡히면 값을 올립니다.
- `최소 벽 두께`: 얇은 선분을 벽 후보에서 제외합니다. 치수선이나 안내선이 벽으로 잡히면 값을 올립니다.
- `구조선 필터 끄기`: 아주 얇은 벽선 도면처럼 필터 때문에 실제 벽이 사라질 때만 사용합니다.

## CLI 실행 방법

```bash
python floorplan_engine.py --image input/sample_floorplan.png --output output
```

최대 처리 이미지 크기를 지정할 수 있습니다.

```bash
python floorplan_engine.py --image input/sample_floorplan.png --output output --max-size 1000
```

정보 표시선이나 문짝 실선을 줄이고 싶을 때는 구조선 필터 값을 조절할 수 있습니다.

```bash
python floorplan_engine.py --image input/sample_floorplan.png --output output --wall-min-length 45 --wall-min-thickness 2.2
```

외부 배경 제거를 끄려면 다음 옵션을 사용합니다.

```bash
python floorplan_engine.py --image input/sample_floorplan.png --output output --keep-outside
```

지하철 역사 안내도처럼 진한 회색 덩어리로 승강장/대합실이 그려진 이미지는
보행 가능 영역 기반 mesh/grid로 변환할 수 있습니다. 이 모드는 진한 회색 역사
영역과 파란/초록 연결선을 먼저 walkable domain으로 인식한 뒤, 그 내부에만
노드와 엣지를 배치합니다.

```bash
python floorplan_engine.py --image dangsan.png --output output/dangsan_grid --station-grid
```

셀 크기를 조절하려면 다음 값을 바꿉니다.

```bash
python floorplan_engine.py --image dangsan.png --output output/dangsan_grid --station-grid --grid-cell-size 24
```

벽이나 기둥에 너무 가까운 위치를 피하려면 `--grid-clearance-px` 값을 올립니다.

```bash
python floorplan_engine.py --image dangsan.png --output output/dangsan_grid --station-grid --grid-clearance-px 3
```

B1, B2처럼 같은 보행 공간 안에 얇은 층/구역 구분선이 있어서 mesh가 끊기면
`--grid-separator-bridge-px` 값을 올립니다. 이 값보다 얇은 밝은 선은 벽이 아닌
시각적 구분선으로 보고 보행 영역을 이어줍니다.

```bash
python floorplan_engine.py --image dangsan.png --output output/dangsan_grid --station-grid --grid-separator-bridge-px 10
```

## CLI 옵션 상세 설명

CLI 옵션은 크게 공통 옵션, 일반 평면도 skeleton 옵션, 지하철 역사 mesh/grid 옵션으로 나뉩니다.

### 공통 옵션

| 옵션 | 기본값 | 설명 | 조절 기준 |
| --- | --- | --- | --- |
| `--image` | 필수 | 분석할 입력 이미지 경로입니다. PNG, JPG, JPEG 도면을 넣습니다. | 일반 평면도는 `input/sample_floorplan.png`처럼 넣고, 역사 안내도는 `dangsan.png`처럼 넣습니다. |
| `--output` | `output` | 결과 파일이 저장될 폴더입니다. 폴더가 없으면 자동으로 생성됩니다. | 실험별 결과를 비교하려면 `output/test_01`, `output/dangsan_grid`처럼 폴더를 나눕니다. |
| `--max-size` | `1200` | 처리 전 이미지의 긴 변을 이 값 이하로 줄입니다. 비율은 유지됩니다. | 값을 낮추면 빠르지만 세부 구조가 뭉개질 수 있습니다. 값을 높이면 더 정밀하지만 처리 시간이 늘어납니다. 큰 역사 안내도는 `1800` 정도가 더 안정적일 수 있습니다. |

### 일반 평면도 skeleton 옵션

일반 평면도 모드는 흰 배경과 검은 벽선이 있는 단순 도면을 대상으로 합니다. 기본 실행에서는 OpenCV로 벽 후보를 찾고, 벽이 아닌 영역을 보행 가능 영역으로 본 뒤, 중심선 skeleton과 pixel graph를 만듭니다.

| 옵션 | 기본값 | 처리 단계 | 설명 | 값을 올리거나 켰을 때 |
| --- | --- | --- | --- | --- |
| `--wall-min-length` | 자동 | 벽 후보 필터링 | 벽으로 인정할 최소 선분 길이입니다. 짧은 선분은 문짝, 기호, 표시선일 가능성이 높다고 보고 제거합니다. | 짧은 잡선이 줄어듭니다. 너무 올리면 실제 짧은 벽도 사라질 수 있습니다. |
| `--wall-min-thickness` | `1.8` | 벽 후보 필터링 | 벽 후보 component의 추정 두께 하한입니다. 얇은 치수선이나 안내선을 벽에서 제외하기 위한 값입니다. | 얇은 잡선이 덜 잡힙니다. 너무 올리면 얇게 그려진 실제 벽도 사라질 수 있습니다. |
| `--disable-structure-filter` | 꺼짐 | 벽 후보 필터링 | 길이/두께 기반 구조선 필터를 끕니다. | 더 많은 어두운 선을 벽으로 유지합니다. 필터 때문에 실제 벽이 사라지는 특수 도면에서만 사용합니다. |
| `--keep-outside` | 꺼짐 | 보행 가능 영역 생성 | 기본값은 이미지 테두리와 연결된 바깥 배경을 제거합니다. 이 옵션을 켜면 바깥 배경도 보행 가능 후보로 남깁니다. | 외부 배경 제거를 하지 않습니다. 도면이 테두리로 닫혀 있지 않거나 외부 영역도 분석해야 할 때만 사용합니다. |

일반 평면도에서 잡선이 벽으로 잡히면 보통 다음 순서로 조절합니다.

```bash
python floorplan_engine.py --image input/sample_floorplan.png --output output --wall-min-length 45 --wall-min-thickness 2.2
```

### 지하철 역사 mesh/grid 옵션

`--station-grid` 모드는 지하철 역사 안내도처럼 승강장, 대합실, 통로가 진한 회색 덩어리로 칠해진 이미지를 대상으로 합니다. 일반 평면도 모드처럼 흰 공간을 보행 가능 영역으로 보는 것이 아니라, 먼저 사람이 걸을 수 있는 도메인을 인식한 뒤 그 내부에만 mesh node와 edge를 배치합니다.

처리 순서는 다음과 같습니다.

```text
1. 진한 회색 역사 영역과 파란/초록 연결선을 walkable domain으로 인식
2. 얇은 내부 구분선을 separator bridge로 복원
3. clearance만큼 경계 안쪽으로 깎아 벽/기둥 근처 제외
4. walkable domain 내부에서만 mesh node 생성
5. 두 node 사이 선분이 walkable domain 안에 있을 때만 edge 생성
6. 연결된 4개 node로 quadrilateral element 생성
```

| 옵션 | 기본값 | 처리 단계 | 설명 | 값을 올렸을 때 |
| --- | --- | --- | --- | --- |
| `--station-grid` | 꺼짐 | 모드 선택 | 일반 skeleton 분석 대신 역사 안내도용 mesh/grid를 생성합니다. | `station_grid_overlay.png`, `station_grid_map.png`, `station_grid.json`이 생성됩니다. |
| `--grid-separator-bridge-px` | `8` | walkable domain 인식 직후 | 같은 보행 공간 안에 있는 얇은 밝은 구분선을 메우는 값입니다. B1, B2 내부에서 mesh가 중간에 끊기는 경우 이 값이 중요합니다. | 더 두꺼운 구분선까지 이어줍니다. 너무 올리면 실제로 분리되어야 할 공간까지 붙을 수 있습니다. |
| `--grid-clearance-px` | `2` | mesh 배치 전 | 인식된 보행 영역을 안쪽으로 깎는 값입니다. 벽, 기둥, 경계에 너무 가까운 위치에 node가 생기지 않도록 여유를 둡니다. | 경계에서 더 멀리 node가 생깁니다. 너무 올리면 얇은 통로가 끊기거나 사라질 수 있습니다. |
| `--grid-cell-size` | `24` | mesh node 생성 | mesh 후보를 배치하는 기본 간격입니다. 이미지 픽셀 기준입니다. | 값이 커지면 node/edge가 줄어 단순해집니다. 값이 작아지면 더 촘촘하지만 결과가 무거워집니다. |
| `--grid-min-component-cells` | `10` | 작은 component 제거 | 너무 작은 walkable component를 노이즈로 보고 제거하는 기준입니다. 글자, 아이콘, 작은 표식이 보행 영역으로 잡히는 것을 줄입니다. | 작은 잡영역이 더 많이 제거됩니다. 너무 올리면 실제 작은 연결 공간도 사라질 수 있습니다. |

세 옵션의 차이는 다음처럼 이해하면 됩니다.

```text
--grid-separator-bridge-px : 끊긴 보행 도메인을 먼저 이어주는 값
--grid-clearance-px        : 벽/기둥/경계에서 떨어지는 안전 여유
--grid-cell-size           : mesh의 촘촘함, 즉 node 간격
```

당산역 같은 역사 안내도에서 추천 시작값은 다음과 같습니다.

```bash
python floorplan_engine.py --image dangsan.png --output output/dangsan_grid --station-grid --grid-cell-size 24 --grid-clearance-px 2 --grid-separator-bridge-px 10
```

문제 상황별 조절 방법은 다음과 같습니다.

| 문제 상황 | 먼저 조절할 옵션 | 방향 |
| --- | --- | --- |
| B1, B2 내부처럼 같은 공간인데 mesh가 중간에서 끊김 | `--grid-separator-bridge-px` | `8 → 10 → 12`처럼 올립니다. |
| 서로 다른 공간이나 층이 과하게 붙음 | `--grid-separator-bridge-px` | 값을 낮춥니다. |
| node가 벽이나 기둥에 너무 붙음 | `--grid-clearance-px` | 값을 올립니다. |
| 얇은 통로가 사라지거나 연결이 끊김 | `--grid-clearance-px` | 값을 낮춥니다. |
| mesh가 너무 성김 | `--grid-cell-size` | 값을 낮춥니다. 예: `24 → 16` |
| mesh가 너무 촘촘하고 파일이 커짐 | `--grid-cell-size` | 값을 올립니다. 예: `24 → 32` |
| 글자나 작은 아이콘이 보행 component로 남음 | `--grid-min-component-cells` | 값을 올립니다. |
| 실제 작은 연결부가 제거됨 | `--grid-min-component-cells` | 값을 낮춥니다. |

## 입력 도면 조건

초기 MVP는 다음과 같은 단순 도면을 대상으로 합니다.

- 흰 배경
- 검은색 또는 어두운색 벽선
- 복도와 방 구조가 단순한 평면도
- 글자, 치수선, 가구, 복잡한 기호가 적은 도면
- PNG 또는 JPG 형식

PDF 입력은 이번 버전에서 제외합니다.

## 출력 파일 설명

CLI 실행 후 `output` 폴더에 다음 파일이 생성됩니다. 웹 UI 실행 시에는 작업별 결과가 `web_output` 폴더 아래에 생성됩니다.

- `wall_mask.png`: 도면에서 추출한 벽 후보 마스크
- `walkable_mask.png`: 벽이 아닌 보행 가능 후보 영역 마스크
- `skeleton.png`: 보행 가능 영역의 중심 경로 skeleton
- `walkable_skeleton_overlay.png`: 원본 이미지 위에 보행 가능 영역, skeleton, 주요 노드 후보를 표시한 이미지
- `graph.json`: 주요 노드 후보 목록과 pixel graph 요약 정보

역사 mesh/grid 모드에서는 다음 파일이 생성됩니다.

- `station_grid_overlay.png`: 원본 이미지 위에 보행 mesh 노드/엣지/요소를 표시한 이미지
- `station_grid_map.png`: 보행 mesh만 표시한 지도 이미지
- `station_grid.json`: grid 행렬, mesh 노드/엣지/요소, 4-neighbor graph 요약 정보

`graph.json` 예시:

```json
{
  "nodes": [
    {
      "id": "N0",
      "x": 120,
      "y": 80,
      "type": "endpoint"
    }
  ],
  "pixel_graph": {
    "node_count": 3500,
    "edge_count": 4200
  }
}
```

## 현재 한계

- 복잡한 CAD 도면은 아직 정확도가 낮을 수 있다.
- 문·계단·출구 의미 인식은 OpenAI Vision을 선택한 경우에만 자동화되며 결과 검토가 필요하다.
- 초기 MVP는 흰 배경과 검은 벽선의 단순 도면을 대상으로 한다.
- 단방향과 양방향 A*의 상대 성능은 도면 구조, 출구 수, 장애물과 위험도 분포에 따라 달라진다.

## 향후 확장 방향

1. 실제 센서 스트림과 위험도 맵 연결
2. 시간에 따른 화재 확산 예측과 시간 의존 경로 탐색
3. 대규모 도면에서 단방향·양방향 A* 자동 선택 기준 구축
4. 실제 보행 속도와 병목을 반영한 다중 에이전트 대피 시뮬레이션
5. LED 표시 장치 및 임베디드 제어기와 경로 안내 연동
