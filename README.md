# ASK 2026 / GRIDA

This branch preserves the ASK 2026 paper stage of **GRIDA**, an AI-based adaptive-grid IoT fire-evacuation route-optimization system.

> Research prototype only. The paper does not establish certification for real emergency use, building approval, or fire-safety performance.

## Artifact

- [Final ASK paper](artifacts/ask-2026-grida-paper.pdf)

## Paper focus

The paper frames the system as an end-to-end pipeline that digitizes a building floor plan, receives live IoT hazard data, predicts near-future risk, and recalculates an evacuation route with safety-weighted cost.

```mermaid
flowchart LR
    A[Floor plan] --> B[Grid spatial graph]
    C[Temperature / smoke / CO / flame] --> D[Rule-based risk]
    C --> E[Gradient Boosting risk prediction]
    F[Sensor heartbeat] --> G[Fail-safe state]
    B --> H[Risk-weighted A*]
    D --> H
    E --> H
    G --> H
    H --> I[Visual evacuation guidance]
```

## Proposed method

- Convert the floor plan into grid cells and a graph of walkable nodes.
- Normalize temperature, smoke, CO, and flame inputs into a current-risk score.
- Predict short-horizon hazard transition with a Gradient Boosting model.
- Treat stale or disconnected sensor nodes as high risk through fail-safe logic.
- Extend A* movement cost with risk weight so the planner can prefer a safer detour.
- Recalculate the route as the hazard map changes.

## Prototype validation described in the paper

- Building space was converted into a route-searchable node graph.
- High-temperature, smoke, CO, and flame conditions increased local risk.
- The planner avoided high-risk and communication-failure nodes.
- Predicted future-risk areas could be bypassed even when their current measured risk was low.

These are prototype-level observations reported by the authors; broader quantitative validation with real incident data remains future work.

## Authors

임승훈, 유정기, 김한솔, 김준영, 정재영, 노수현, 정연호  
Department of Mechanical Engineering, Ajou University

## Relationship to other branches

- [`main`](https://github.com/limshoon/ai-grid-fire-evacuation): common project narrative and branch map
- [`program/hanium-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/program/hanium-2026): curated implementation, web UI, sample models, and tests
- [`competition/kiyo-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/kiyo-2026): invention and product-description stage

## Archive policy

Only the final paper is included. Drafts, submission templates, calls for papers, role-assignment notes, and duplicate files are excluded.

## 한국어 요약

이 브랜치는 ASK 2026에 준비한 GRIDA 논문 기록입니다. 건물 도면의 그리드 공간 모델링, 온도·연기·CO·불꽃 센서 융합, Gradient Boosting 기반 단기 위험 예측, 통신 장애 Fail-Safe, 위험 가중 A* 경로 탐색을 하나의 대피 안내 구조로 제안합니다.

## Rights and reuse

The paper is a coauthored work and may be subject to publisher or organizer rights. It is included for portfolio viewing only.
