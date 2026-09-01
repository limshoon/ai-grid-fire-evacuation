(() => {
  const planner = document.querySelector("[data-route-planner]");
  if (!planner) {
    return;
  }

  const canvas = planner.querySelector("[data-route-canvas]");
  const ctx = canvas.getContext("2d");
  const statusNode = planner.querySelector("[data-route-status]");
  const toolButtons = Array.from(planner.querySelectorAll("[data-route-tool]"));
  const runButton = planner.querySelector("[data-route-run]");
  const resetButton = planner.querySelector("[data-route-reset]");
  const rerouteButton = planner.querySelector("[data-route-reroute]");
  const cellSizeInput = planner.querySelector("[data-route-cell-size]");
  const algorithmInput = planner.querySelector("[data-route-algorithm]");
  const sensorRiskInput = planner.querySelector("[data-route-sensor-risk]");
  const blockRadiusInput = planner.querySelector("[data-route-block-radius]");
  const fireRadiusInput = planner.querySelector("[data-route-fire-radius]");
  const resultPanel = planner.querySelector("[data-route-result]");
  const summaryNode = planner.querySelector("[data-route-summary]");
  const routeJsonLink = planner.querySelector("[data-route-json]");
  const guidanceJsonLink = planner.querySelector("[data-guidance-json]");
  let defaultExits = [];
  try {
    const parsed = JSON.parse(planner.dataset.defaultExits || "[]");
    if (Array.isArray(parsed)) {
      defaultExits = parsed
        .filter((point) => Number.isFinite(Number(point?.x)) && Number.isFinite(Number(point?.y)))
        .map((point) => ({
          ...point,
          x: Number(point.x),
          y: Number(point.y),
          is_default: true,
        }));
    }
  } catch (_error) {
    defaultExits = [];
  }
  const cloneDefaultExits = () => defaultExits.map((point) => ({ ...point }));

  const state = {
    tool: "start",
    image: null,
    width: 0,
    height: 0,
    start: null,
    exits: cloneDefaultExits(),
    unavailableExits: [],
    fires: [],
    blocked: [],
    sensors: [],
    routePath: [],
    shortestPath: [],
    meetingPoint: null,
    fireRadiusPx: 96,
  };

  const setStatus = (message, isError = false) => {
    statusNode.textContent = message;
    statusNode.toggleAttribute("data-error", isError);
  };

  const setTool = (tool) => {
    state.tool = tool;
    toolButtons.forEach((button) => {
      button.classList.toggle("is-active", button.dataset.routeTool === tool);
    });
    const labels = {
      start: "출발점을 선택하세요",
      exit: "출입구를 하나 이상 선택하세요",
      fire: "화재지점을 선택하세요",
      blocked: "차단된 통로 위치를 선택하세요",
      sensor: "센서 이상 위치를 선택하세요",
      clear: "삭제할 지점 근처를 클릭하세요",
    };
    setStatus(labels[tool] || "READY");
  };

  const pointDistance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  const clampNumber = (value, min, max, fallback) => {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, parsed));
  };

  const getGridSize = () => {
    const min = Number(cellSizeInput.min || 4);
    const max = Number(cellSizeInput.max || 48);
    return Math.round(clampNumber(cellSizeInput.value, min, max, 8));
  };

  const getSearchAlgorithm = () =>
    algorithmInput?.value === "astar" ? "astar" : "bidirectional_astar";

  const getSensorRisk = () => {
    const min = Number(sensorRiskInput.min || 0);
    const max = Number(sensorRiskInput.max || 100);
    return Math.round(clampNumber(sensorRiskInput.value, min, max, 75));
  };

  const getBlockRadius = () => {
    const min = Number(blockRadiusInput.min || 0);
    const max = Number(blockRadiusInput.max || 6);
    return Math.round(clampNumber(blockRadiusInput.value, min, max, 1));
  };

  const getFireRadius = () => {
    const min = Number(fireRadiusInput?.min || 2);
    const max = Number(fireRadiusInput?.max || 12);
    return clampNumber(fireRadiusInput?.value, min, max, 4);
  };

  const drawGrid = () => {
    const size = getGridSize();
    if (!size || !state.width || !state.height) {
      return;
    }

    ctx.save();
    ctx.beginPath();
    ctx.strokeStyle = "rgba(42, 195, 8, 0.48)";
    ctx.lineWidth = 1;

    for (let x = 0; x <= state.width; x += size) {
      const lineX = Math.min(x, state.width) + 0.5;
      ctx.moveTo(lineX, 0);
      ctx.lineTo(lineX, state.height);
    }

    for (let y = 0; y <= state.height; y += size) {
      const lineY = Math.min(y, state.height) + 0.5;
      ctx.moveTo(0, lineY);
      ctx.lineTo(state.width, lineY);
    }

    ctx.stroke();
    ctx.restore();
  };

  const nearestPointGroup = (point) => {
    const candidates = [];
    if (state.start) {
      candidates.push({ group: "start", index: 0, point: state.start });
    }
    state.exits.forEach((exit, index) => {
      candidates.push({ group: "exits", index, point: exit });
    });
    state.fires.forEach((fire, index) => {
      candidates.push({ group: "fires", index, point: fire });
    });
    state.blocked.forEach((blocked, index) => {
      candidates.push({ group: "blocked", index, point: blocked });
    });
    state.sensors.forEach((sensor, index) => {
      candidates.push({ group: "sensors", index, point: sensor });
    });
    candidates.sort((a, b) => pointDistance(a.point, point) - pointDistance(b.point, point));
    return candidates[0] || null;
  };

  const drawMarker = (point, label, color, radius = 9) => {
    ctx.save();
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#f4f4f4";
    ctx.stroke();
    ctx.fillStyle = "#f4f4f4";
    ctx.font = "900 18px Pretendard, Arial, sans-serif";
    ctx.fillText(label, point.x + radius + 5, point.y - radius - 3);
    ctx.restore();
  };

  const drawUnavailableExit = (point) => {
    const radius = 15;
    ctx.save();
    ctx.strokeStyle = "#ff2d20";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(point.x - 10, point.y - 10);
    ctx.lineTo(point.x + 10, point.y + 10);
    ctx.moveTo(point.x + 10, point.y - 10);
    ctx.lineTo(point.x - 10, point.y + 10);
    ctx.stroke();
    ctx.restore();
  };

  const drawFireZone = (point) => {
    const radius = Math.max(20, Number(state.fireRadiusPx || 96));
    ctx.save();
    const gradient = ctx.createRadialGradient(
      point.x,
      point.y,
      Math.max(8, radius * 0.18),
      point.x,
      point.y,
      radius,
    );
    gradient.addColorStop(0, "rgba(255, 35, 24, 0.48)");
    gradient.addColorStop(0.58, "rgba(255, 72, 24, 0.22)");
    gradient.addColorStop(1, "rgba(255, 45, 20, 0.04)");
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = gradient;
    ctx.fill();
    ctx.setLineDash([12, 8]);
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(218, 33, 26, 0.9)";
    ctx.stroke();
    ctx.restore();
  };

  const drawRoutePath = (
    points,
    color,
    width,
    dash = [],
  ) => {
    if (!Array.isArray(points) || points.length < 2) {
      return;
    }
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    points.slice(1).forEach((point) => ctx.lineTo(point.x, point.y));
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.setLineDash(dash);
    ctx.shadowColor = "rgba(0, 0, 0, 0.24)";
    ctx.shadowBlur = 5;
    ctx.stroke();
    ctx.restore();
  };

  const render = () => {
    if (!state.image) {
      return;
    }
    ctx.clearRect(0, 0, state.width, state.height);
    ctx.drawImage(state.image, 0, 0);
    drawGrid();
    drawRoutePath(
      state.shortestPath,
      "rgba(255, 166, 0, 0.76)",
      7,
      [14, 10],
    );
    drawRoutePath(state.routePath, "#18c65b", 10);

    if (state.start) {
      drawMarker(state.start, "S", "#1e88ff", 10);
    }
    if (state.meetingPoint) {
      drawMarker(state.meetingPoint, "M", "#00b8d9", 10);
    }
    state.exits.forEach((exit, index) => {
      drawMarker(exit, `E${index + 1}`, "#2ac308", 9);
    });
    state.unavailableExits.forEach((exit) => {
      drawUnavailableExit(exit);
    });
    state.fires.forEach((fire) => {
      drawFireZone(fire);
    });
    state.fires.forEach((fire, index) => {
      drawMarker(fire, `F${index + 1}`, "#ff2d20", 10);
    });
    state.blocked.forEach((blocked, index) => {
      drawMarker(blocked, `B${index + 1}`, "#ff9f0a", 8);
    });
    state.sensors.forEach((sensor, index) => {
      drawMarker(sensor, `T${index + 1}`, "#bf5af2", 8);
    });
  };

  const canvasPointFromEvent = (event) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.round(((event.clientX - rect.left) / rect.width) * state.width),
      y: Math.round(((event.clientY - rect.top) / rect.height) * state.height),
    };
  };

  const clearNearestPoint = (point) => {
    const nearest = nearestPointGroup(point);
    if (!nearest || pointDistance(nearest.point, point) > 28) {
      setStatus("삭제할 지점이 없습니다", true);
      return;
    }
    if (nearest.group === "start") {
      state.start = null;
    } else {
      state[nearest.group].splice(nearest.index, 1);
    }
    setStatus("지점을 삭제했습니다");
    render();
  };

  const addPoint = (point) => {
    if (state.tool === "start") {
      state.start = point;
      setStatus("출발점 선택 완료");
    } else if (state.tool === "exit") {
      if (!state.exits.some((existing) => pointDistance(existing, point) < 28)) {
        state.exits.push(point);
      }
      setStatus(`출입구 ${state.exits.length}개 선택됨`);
    } else if (state.tool === "fire") {
      state.fires.push(point);
      setStatus(`화재지점 ${state.fires.length}개 선택됨`);
    } else if (state.tool === "blocked") {
      state.blocked.push(point);
      setStatus(`차단지점 ${state.blocked.length}개 선택됨`);
    } else if (state.tool === "sensor") {
      state.sensors.push({
        ...point,
        severity: getSensorRisk(),
      });
      setStatus(`센서 이벤트 ${state.sensors.length}개 선택됨`);
    } else if (state.tool === "clear") {
      clearNearestPoint(point);
      return;
    }
    render();
  };

  const resetPlanner = () => {
    state.start = null;
    state.exits = cloneDefaultExits();
    state.unavailableExits = [];
    state.fires = [];
    state.blocked = [];
    state.sensors = [];
    state.routePath = [];
    state.shortestPath = [];
    state.meetingPoint = null;
    summaryNode.textContent = "";
    setTool("start");
    render();
  };

  const updateRouteImages = (images) => {
    Object.entries(images).forEach(([key, url]) => {
      const image = planner.querySelector(`[data-route-image="${key}"]`);
      if (image) {
        image.src = url;
      }
    });
  };

  const pointFromPayload = (point) => {
    const pixel = Array.isArray(point?.canvas_pixel)
      ? point.canvas_pixel
      : point?.pixel;
    if (!Array.isArray(pixel) || pixel.length < 2) {
      return null;
    }
    return {
      x: Number(pixel[0]),
      y: Number(pixel[1]),
    };
  };

  const syncRoutePointsFromPayload = (payload) => {
    if (algorithmInput && ["astar", "bidirectional_astar"].includes(payload.search_algorithm)) {
      algorithmInput.value = payload.search_algorithm;
    }
    state.meetingPoint = pointFromPayload(payload.search_metrics?.meeting_point);
    const snappedStart = pointFromPayload(payload.start);
    if (snappedStart) {
      state.start = snappedStart;
    }
    if (Array.isArray(payload.exits)) {
      state.exits = payload.exits.map(pointFromPayload).filter(Boolean);
    }
    if (Array.isArray(payload.unavailable_exits)) {
      state.unavailableExits = payload.unavailable_exits
        .map(pointFromPayload)
        .filter(Boolean);
    } else {
      state.unavailableExits = [];
    }
    if (Array.isArray(payload.fires)) {
      state.fires = payload.fires.map(pointFromPayload).filter(Boolean);
    }
    if (Array.isArray(payload.blocked)) {
      state.blocked = payload.blocked.map(pointFromPayload).filter(Boolean);
    }
    if (Array.isArray(payload.sensors)) {
      state.sensors = payload.sensors
        .map((sensor) => {
          const pixel = Array.isArray(sensor?.canvas_pixel)
            ? sensor.canvas_pixel
            : sensor?.pixel;
          if (!Array.isArray(pixel) || pixel.length < 2) {
            return null;
          }
          return {
            x: Number(pixel[0]),
            y: Number(pixel[1]),
            severity: Number(sensor.severity || getSensorRisk()),
          };
        })
        .filter(Boolean);
    }
    const pathPoints = (canvasKey, analysisKey) => {
      if (Array.isArray(payload[canvasKey])) {
        return payload[canvasKey]
          .filter((point) => Array.isArray(point) && point.length >= 2)
          .map((point) => ({ x: Number(point[0]), y: Number(point[1]) }));
      }
      const analysisWidth = Number(payload.coordinate_space?.analysis_width);
      const analysisHeight = Number(payload.coordinate_space?.analysis_height);
      if (
        !Array.isArray(payload[analysisKey]) ||
        !analysisWidth ||
        !analysisHeight
      ) {
        return [];
      }
      return payload[analysisKey]
        .filter((point) => Array.isArray(point) && point.length >= 2)
        .map((point) => ({
          x: (Number(point[0]) / analysisWidth) * state.width,
          y: (Number(point[1]) / analysisHeight) * state.height,
        }));
    };
    state.routePath = pathPoints("path_canvas_pixels", "path_pixels");
    state.shortestPath = pathPoints(
      "shortest_path_canvas_pixels",
      "shortest_path_pixels",
    );
    state.fireRadiusPx = Number(
      payload.fire_radius_canvas_pixels ||
      payload.fire_radius_pixels ||
      state.fireRadiusPx,
    );
    planner.dataset.routeSyncId =
      payload.route_sync_id || payload.route_sync?.id || "";
  };

  const loadSavedRoute = async () => {
    const savedRouteUrl = planner.dataset.savedRouteUrl;
    if (!savedRouteUrl) {
      return;
    }
    try {
      const response = await fetch(savedRouteUrl, {
        cache: "no-store",
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error("저장된 경로를 불러오지 못했습니다.");
      }
      const payload = await response.json();
      syncRoutePointsFromPayload(payload);
      resultPanel.hidden = false;
      summaryNode.textContent = payload.console || "";
      routeJsonLink.href = savedRouteUrl;
      if (planner.dataset.savedGuidanceUrl) {
        guidanceJsonLink.href = planner.dataset.savedGuidanceUrl;
      }
      render();
      window.dispatchEvent(
        new CustomEvent("grida:route-updated", { detail: payload }),
      );
      setStatus("저장된 2D·3D 동기화 경로를 불러왔습니다.");
    } catch (error) {
      setStatus(error.message, true);
    }
  };

  const friendlyRouteError = (message) => {
    if (!message) {
      return "경로를 계산하지 못했습니다.";
    }
    if (message.includes("이동 가능한 공간") || message.includes("walkable")) {
      return "선택한 위치 주변에서 보행 영역을 찾지 못했습니다. 초록색 통로 안쪽을 클릭해주세요.";
    }
    return message;
  };

  const runPathfinding = async (isDynamicReroute = false) => {
    if (!state.start) {
      setStatus("출발점을 선택해주세요.", true);
      return;
    }
    if (!state.exits.length) {
      setStatus("출입구를 하나 이상 선택해주세요.", true);
      return;
    }

    runButton.disabled = true;
    if (rerouteButton) {
      rerouteButton.disabled = true;
    }
    setStatus(isDynamicReroute ? "동적 재탐색을 수행하는 중입니다" : "A* 경로를 계산하는 중입니다");
    try {
      const response = await fetch(planner.dataset.routeUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          job_id: planner.dataset.jobId,
          start: state.start,
          exits: state.exits,
          fires: state.fires,
          blocked: state.blocked,
          sensors: state.sensors.map((sensor) => ({
            x: sensor.x,
            y: sensor.y,
            severity: Number(sensor.severity || getSensorRisk()),
          })),
          canvas_width: state.width,
          canvas_height: state.height,
          include_default_exits: true,
          search_algorithm: getSearchAlgorithm(),
          cell_size: getGridSize(),
          blockage_radius: getBlockRadius(),
          fire_radius_m: getFireRadius(),
        }),
      });
      const payload = await response.json();
      if (!response.ok) {
        if (Array.isArray(payload.unavailable_exits)) {
          state.unavailableExits = payload.unavailable_exits
            .map(pointFromPayload)
            .filter(Boolean);
          render();
        }
        throw new Error(payload.error || "경로를 찾을 수 없습니다.");
      }

      resultPanel.hidden = false;
      summaryNode.textContent = payload.console;
      routeJsonLink.href = payload.route_result_json_url;
      guidanceJsonLink.href = payload.guidance_json_url;
      updateRouteImages(payload.images);
      syncRoutePointsFromPayload(payload);
      render();
      window.dispatchEvent(
        new CustomEvent("grida:route-updated", { detail: payload }),
      );
      const algorithmLabel =
        payload.search_algorithm === "bidirectional_astar"
          ? "양방향 A*"
          : "단방향 A*";
      setStatus(
        isDynamicReroute
          ? `${algorithmLabel} 동적 재탐색 완료`
          : `${algorithmLabel} 경로 계산 완료`,
      );
    } catch (error) {
      setStatus(friendlyRouteError(error.message), true);
    } finally {
      runButton.disabled = false;
      if (rerouteButton) {
        rerouteButton.disabled = false;
      }
    }
  };

  const loadImage = () => {
    const image = new Image();
    image.onload = () => {
      state.image = image;
      state.width = image.naturalWidth;
      state.height = image.naturalHeight;
      canvas.width = state.width;
      canvas.height = state.height;
      render();
      void loadSavedRoute();
      if (defaultExits.length) {
        setStatus(`기본 탈출구 ${defaultExits.length}개 자동 지정됨 · 출발점을 선택하세요`);
      }
    };
    image.onerror = () => setStatus("도면 이미지를 불러오지 못했습니다", true);
    image.src = `${planner.dataset.overlayUrl}?route=${Date.now()}`;
  };

  toolButtons.forEach((button) => {
    button.addEventListener("click", () => setTool(button.dataset.routeTool));
  });
  canvas.addEventListener("click", (event) => addPoint(canvasPointFromEvent(event)));
  resetButton.addEventListener("click", resetPlanner);
  runButton.addEventListener("click", () => runPathfinding(false));
  if (rerouteButton) {
    rerouteButton.addEventListener("click", () => runPathfinding(true));
  }
  cellSizeInput.addEventListener("input", render);
  cellSizeInput.addEventListener("change", () => {
    cellSizeInput.value = getGridSize();
    render();
  });
  sensorRiskInput.addEventListener("change", () => {
    sensorRiskInput.value = getSensorRisk();
  });
  blockRadiusInput.addEventListener("change", () => {
    blockRadiusInput.value = getBlockRadius();
  });
  fireRadiusInput?.addEventListener("change", () => {
    fireRadiusInput.value = getFireRadius();
    render();
  });

  setTool("start");
  loadImage();
})();
