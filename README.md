# Hanium 2026 / GRIDA Implementation

This branch is the curated implementation archive for the 2026 Hanium stage of **GRIDA**, an adaptive-grid fire-evacuation research prototype.

It keeps the maintained floor-plan engine, route-planning modules, web interface, sample inputs, 2D/3D presentation layer, and automated tests. Large intermediate notebooks and legacy iterations are intentionally excluded so the branch shows the current implementation clearly.

> Safety notice: all plans, routes, risk estimates, and review reports are research outputs marked for manual review. They are not construction documents, certified fire-safety analysis, or real-time emergency instructions.

## What is implemented

```mermaid
flowchart LR
    A[Floor-plan image] --> B[OpenCV preprocessing]
    B --> C[Semantic building model]
    C --> D[Routing mask and spatial graph]
    E[Fire / blocked / sensor inputs] --> F[Risk model]
    D --> G[A* route planner]
    F --> G
    G --> H[2D route overlay]
    C --> I[Procedural 3D building]
    G --> I
    H --> J[Flask report and guidance UI]
    I --> J
```

- Image-based wall and walkable-area extraction
- Semantic rooms, walls, doors, stairs, exits, and validation rules
- Grid adaptation and A* pathfinding with blocked and hazardous areas
- Route analysis and visual overlays
- Ten generated sample building types
- Flask upload, analysis, report, and evacuation-viewer routes
- Browser-based procedural 3D presentation
- Tests for pathfinding, semantic generation, geometry, web APIs, and layer alignment

## Repository structure

```text
src/grida_floorplan_engine/
├── architecture/       semantic model, rendering, validation, guidance
├── pathfinding/        grid adapter, A*, risk, analysis, visualization
├── routes/             Flask report routes
├── static/             2D/3D browser UI and local Three.js runtime
├── templates/          upload, report, and guidance pages
├── tools/              sample-plan and semantic-output generators
├── input/              sample floor plans and routing metadata
└── test_*.py           automated test suite

experiments/a_star/      early A* and thermal-model experiments
```

## Quick start

Python 3.12 was used for the verification recorded below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r src/grida_floorplan_engine/requirements.txt
python -m pip install pytest

cd src/grida_floorplan_engine
python tools/generate_semantic_outputs.py
python -m pytest -q
python web_app.py
```

Open `http://127.0.0.1:5001` after starting the web application.

The baseline image-processing and routing workflow does not require an API key. Optional AI-assisted semantic analysis reads `OPENAI_API_KEY` from the environment; never commit a real key.

## Verification

The portfolio copy was verified from a clean generated-output state:

```text
10 sample output packages generated
40 tests passed
```

Generated `output/` and `web_output/` directories are ignored because they are reproducible build artifacts.

## Scope and limitations

- Sample plans are conceptual research drawings, not permit or construction drawings.
- Automated code and rule checks do not replace a Korean architect, fire-protection engineer, authority having jurisdiction, or site-specific assessment.
- Real deployments would require validated sensors, communications, human-factors testing, redundancy, regulatory review, and incident-scale evaluation.
- AI-assisted semantic results must be reviewed; uncertain recognition falls back to manual correction or manual exit selection.

## Relationship to other branches

- [`main`](https://github.com/limshoon/ai-grid-fire-evacuation): project hub and shared narrative
- [`competition/ask-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/ask-2026): IoT and predictive-risk research paper
- [`competition/kiyo-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/kiyo-2026): invention and product-description artifacts

## 한국어 요약

이 브랜치는 한이음 단계에서 개발한 GRIDA 구현을 포트폴리오용으로 정리한 버전입니다. 건물 도면 처리, 시맨틱 공간 모델, 위험 구역을 반영한 A* 탐색, 2D·3D 시각화, Flask 웹 화면, 샘플 건물 생성기와 자동화 테스트를 포함합니다. 실험 중간 노트북과 생성 결과물은 제외했으며, 샘플 10종 생성 후 전체 테스트 40개 통과를 확인했습니다.

## Third-party software

Vendored Three.js files remain under the MIT License. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Python dependencies remain subject to their respective licenses.

## Rights and reuse

Original GRIDA code and project materials are provided for portfolio viewing under the repository rights notice. Third-party components keep their own licenses.
