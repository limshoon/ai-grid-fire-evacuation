# GRIDA Report Showcase Mode

Report Showcase Mode는 보고서의 “S/W 주요 기능” 표에 넣을 프로젝트 실물사진을 캡처하기 위한 전용 화면입니다. 기존 시뮬레이터 기능은 그대로 두고, 캡처용 카드와 대시보드만 별도 URL로 제공합니다.

## 실행 방법

1. GRIDA Flask 서버를 실행합니다.
2. 브라우저에서 아래 주소로 접속합니다.

```text
http://127.0.0.1:5001/report
```

기존 분석 화면은 그대로 아래 주소에서 사용할 수 있습니다.

```text
http://127.0.0.1:5001/
```

## URL

- `/report`: 전체 기능을 한눈에 보는 보고서용 대시보드
- `/report/cards`: 기능별 캡처 카드 전체 목록
- `/report/card/<feature_id>`: 기능 하나만 크게 보여주는 단일 캡처 화면
- `/report/api/assets`: 현재 생성된 이미지/JSON asset 목록
- `/report/api/summary`: `route_result.json`, `guidance.json` 기반 요약 API

## Feature ID 목록

- `upload_analysis`: Floorplan Upload & OpenCV Analysis
- `wall_walkable`: Wall Mask & Walkable Area Extraction
- `pixel_wall_editor`: Pixel Wall Editor Correction
- `point_selection`: Start, Exit & Fire Point Selection
- `risk_map`: Fire Risk Map Generation
- `risk_weighted_path`: Risk-weighted Evacuation Pathfinding
- `shortest_vs_safest`: Shortest Path vs Safest Path Comparison
- `guidance_data`: Evacuation Guidance Data Generation
- `gpt_semantic`: GPT API Semantic Floorplan Analysis
- `dynamic_rerouting`: Dynamic Re-routing for Emergency Changes

예시:

```text
http://127.0.0.1:5001/report/card/risk_weighted_path
```

## 실제 이미지 표시 조건

Report Showcase Mode는 기존 알고리즘 결과물을 자동 탐색해서 표시합니다. 다음 결과물이 생성되어 있으면 카드에 실제 이미지와 JSON 요약이 들어갑니다.

- `wall_mask.png`
- `walkable_mask.png`
- `skeleton.png`
- `walkable_skeleton_overlay.png`
- `risk_map.png`
- `final_route.png`
- `route_comparison.png`
- `route_result.json`
- `guidance.json`
- `semantic_overlay.png`
- `semantic_result.json`

아직 생성되지 않은 결과는 조작된 값으로 대체하지 않고 `Run analysis to generate this result`, `Not generated yet`, 또는 `Generated Preview Placeholder`로 표시합니다.

## 캡처 방법

권장 순서:

1. 먼저 기본 시뮬레이터(`/`)에서 도면 분석을 실행합니다.
2. 필요하면 출발점, 출구, 화재지점을 선택하고 경로 탐색을 실행합니다.
3. `/report/cards` 또는 `/report/card/<feature_id>`로 이동합니다.
4. 브라우저 캡처 도구로 카드 영역을 캡처합니다.

`/report/cards`와 단일 카드 화면에는 `Capture this card` 버튼이 있습니다. 이 버튼은 브라우저에서 `html2canvas`를 사용할 수 있을 때 PNG 파일을 다운로드합니다. CDN이 차단된 환경에서는 브라우저의 화면 캡처 기능을 사용하면 됩니다.

## 주의사항

- Report Showcase Mode는 OpenAI API를 새로 호출하지 않습니다.
- 실제 구현되지 않았거나 아직 생성되지 않은 결과는 placeholder로 표시됩니다.
- 보고서용 화면은 읽기 전용 캡처 화면이며, 기존 시뮬레이터의 분석/편집/경로 탐색 기능은 `/`에서 계속 사용합니다.
