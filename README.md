# GRIDA / AI Grid Fire Evacuation System

This repository is the portfolio hub for **GRIDA**, an AI-assisted adaptive-grid fire-evacuation research project. The project converts a building floor plan into a computable spatial model, combines current and predicted hazards, and searches for a safer evacuation route instead of assuming that the geometrically shortest path is always usable.

One system concept was developed through multiple research and competition tracks. The `main` branch keeps the shared technical narrative, while each event branch preserves the scope, implementation, and artifacts prepared at that stage.

> Safety notice: GRIDA is a research prototype. It is not a certified fire-safety product, construction document, or substitute for official emergency guidance and professional review.

## Branch map

| Branch | Program / competition | Portfolio focus | Included evidence |
| --- | --- | --- | --- |
| [`competition/ask-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/ask-2026) | ASK 2026, Korea Information Processing Society | IoT sensor fusion, short-horizon risk prediction, fail-safe control, and risk-weighted A* | Final paper PDF |
| [`program/hanium-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/program/hanium-2026) | Hanium ICT Mentoring / Dream Up 2026 | Floor-plan digitization, semantic building model, routing engine, web UI, 3D guidance, and automated tests | Curated source code, sample inputs, documentation, and tests |
| [`competition/kiyo-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/kiyo-2026) | KIYO BBI 2026 | Invention and product framing for an adaptive floor-plan-based evacuation system | Detailed brief and one-page summary PDFs |

## Problem

Static exit signs and fixed evacuation diagrams cannot reflect every change caused by smoke, heat, toxic gas, blocked passages, or sensor and communication failures. GRIDA explores a pipeline that continuously represents those changes as spatial risk and recalculates a route with safety-weighted cost.

## Shared architecture

```mermaid
flowchart LR
    A[Building floor plan] --> B[Image processing and semantic model]
    B --> C[Walkable grid and spatial graph]
    D[IoT sensor and heartbeat data] --> E[Current risk map]
    E --> F[Short-horizon risk prediction]
    C --> G[Risk-weighted A* planner]
    F --> G
    G --> H[2D / 3D evacuation guidance]
    H --> I[Re-plan when hazards change]
```

## Technical components

- Floor-plan preprocessing and walkable-area extraction with OpenCV
- Grid, graph, and semantic-building representations derived from the same spatial model
- Temperature, smoke, CO, flame, and communication-state risk inputs in the ASK research design
- Rule-based risk and predictive risk combined with fail-safe handling
- A* routing extended with hazard cost and blocked-node handling
- Flask-based analysis interface, report view, and browser-based 2D/3D guidance
- Generated sample buildings and validation tests for geometry, routing, and presentation-layer alignment

## Evolution by event

- **ASK:** expressed the complete research architecture as an IoT and AI risk-prediction pipeline and documented prototype-level validation.
- **Hanium:** expanded the implementation into a reusable floor-plan engine, semantic model, routing modules, web workflow, visualization layers, and test suite.
- **KIYO:** reframed the same core idea as an adaptive evacuation invention that can be demonstrated with user-selected starts, exits, and fire locations.

## Verified implementation status

The curated Hanium branch was checked in the following order:

1. Generate the ten semantic sample-building output packages.
2. Run the complete Python test suite.
3. Confirm that all **40 tests pass**.

Generated outputs are intentionally excluded from Git; they can be recreated from the documented command.

## Team and authorship

The ASK paper lists the following Ajou University student authors: 임승훈, 유정기, 김한솔, 김준영, 정재영, 노수현, 정연호. Competition artifacts are collaborative works, and roles or participant lists may differ by event.

## Repository policy

- `main` is the shared project narrative and branch index.
- Event-specific claims and deliverables remain on the corresponding branch.
- Application forms, recommendation letters, signatures, identification documents, receipts, and duplicate drafts are excluded.
- Large intermediate notebooks and generated outputs are excluded from the portfolio branch when the maintained implementation and tests provide clearer evidence.
- ICT Convergence and Industrial Safety competition folders were also identified locally, but their source files were cloud-only placeholders during review. They are not published until their contents can be materialized and checked.

## 한국어 안내

이 저장소는 **AI 기반 적응형 그리드 화재 대피 시스템 GRIDA**의 통합 포트폴리오입니다. 건물 도면을 이동 가능한 그리드와 공간 그래프로 변환하고, 현재 위험도와 단기 위험 예측을 반영하여 위험 가중 A* 경로를 계산하는 연구·개발 프로젝트입니다. `main`에는 전체 기술 흐름을 두고, ASK·한이음·KIYO에서 준비한 논문, 코드, 제품 설명서는 각 브랜치에 분리했습니다.

## Rights and reuse

This repository is provided for portfolio viewing. Competition materials may be coauthored or subject to organizer, publisher, or third-party rights. No permission to reproduce, modify, redistribute, or use the system for real emergency decisions is granted without authorization from the relevant rights holders.
