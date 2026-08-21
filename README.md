# KIYO BBI 2026 / GRIDA

This branch preserves the KIYO BBI 2026 invention-description stage of **GRIDA**, presented as an adaptive floor-plan-based fire-evacuation system.

> Concept and prototype documentation only. The system is not certified for real emergency guidance, construction, or fire-safety approval.

## Artifacts

- [Detailed invention brief](artifacts/kiyo-2026-grida-detailed-brief.pdf)
- [One-page invention summary](artifacts/kiyo-2026-grida-summary.pdf)

## Product concept

The KIYO materials explain GRIDA as an interactive system that converts an uploaded building plan into a grid, lets a user specify a start, exits, and fire location, and produces a route that balances travel distance with hazard avoidance.

```mermaid
flowchart LR
    A[Upload floor plan] --> B[Detect walls and walkable space]
    B --> C[Create grid cells]
    D[Select start / exits / fire] --> E[Build hazard cost map]
    C --> F[Risk-aware A*]
    E --> F
    F --> G[Visualize safer evacuation route]
```

## Main invention elements

- Automatic and manually correctable grid generation from a building drawing
- Walkable, obstacle, entrance, and emergency-exit cell roles
- Distance-decayed hazard scores around a selected fire location
- A* evaluation cost extended from distance to `F(n) = G(n) + H(n) + R(n)`
- Interactive route visualization for scenario education and demonstration
- A path toward IoT fire sensors, smart-building systems, and digital-twin integration

## Portfolio value

This stage shows how the research architecture was translated into an invention narrative that can be understood through system components, user interaction, algorithm flow, and expansion scenarios. It complements the ASK research framing and the Hanium code implementation.

## Relationship to other branches

- [`main`](https://github.com/limshoon/ai-grid-fire-evacuation): project hub and shared architecture
- [`competition/ask-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/competition/ask-2026): IoT and predictive-risk paper
- [`program/hanium-2026`](https://github.com/limshoon/ai-grid-fire-evacuation/tree/program/hanium-2026): curated source code and tests

## Archive policy

The detailed brief and summary are included. Recommendation documents, editable application files, duplicate drafts, the cloud-only poster source, and unnecessary real-building plan attachments are excluded.

## 한국어 요약

이 브랜치는 KIYO BBI 2026에 준비한 GRIDA 발명 설명 자료를 정리한 것입니다. 건축 도면을 그리드로 변환하고, 화재 위치를 중심으로 위험 비용 지도를 만든 뒤, 거리와 위험도를 함께 고려하는 A* 탐색으로 대피 경로를 시각화하는 제품 개념을 설명합니다.

## Rights and reuse

The included briefs may be coauthored or subject to competition rights. They are provided for portfolio viewing only.
