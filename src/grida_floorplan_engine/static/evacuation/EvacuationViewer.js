import { ProceduralBuildingScene } from "./three/ProceduralBuilding.js";
import { validateProceduralPayload } from "./validation/validate3DModel.js";
import { exportCanvasPng, recordCanvasWebM } from "./export/videoRecorder.js";

const VIEW_LABELS = {
  final_route: "Final Route",
  route_comparison: "Route Comparison",
  risk_map: "Risk Map",
  evacuation_3d: "3D Evacuation",
  model_overview: "Model Overview",
};

const VIDEO_NAMES = {
  sample_floorplan: "residential_evacuation.webm",
  office: "office_evacuation.webm",
  classrooms: "school_evacuation.webm",
  hospital: "medical_evacuation.webm",
  retail: "retail_evacuation.webm",
  warehouse: "warehouse_evacuation.webm",
  hotel: "hotel_evacuation.webm",
  library: "library_evacuation.webm",
  laboratory: "research_lab_evacuation.webm",
  community_center: "arts_center_evacuation.webm",
};

class EvacuationViewer {
  constructor(root) {
    this.root = root;
    this.selector = root.querySelector("[data-evacuation-selector]");
    this.status = root.querySelector("[data-viewer-status]");
    this.title = root.querySelector("[data-viewer-title]");
    this.buildMeta = root.querySelector("[data-build-meta]");
    this.validationMeta = root.querySelector("[data-validation-meta]");
    this.timeline = root.querySelector("[data-viewer-timeline]");
    this.playButton = root.querySelector("[data-viewer-play]");
    this.pauseButton = root.querySelector("[data-viewer-pause]");
    this.recordButton = root.querySelector("[data-viewer-record]");
    this.threeHost = root.querySelector("[data-three-host]");
    this.imagePanels = new Map(
      Array.from(root.querySelectorAll("[data-view-panel]")).map((panel) => [
        panel.dataset.viewPanel,
        panel,
      ]),
    );
    this.tabs = Array.from(root.querySelectorAll("[data-view-tab]"));
    this.scene = null;
    this.samples = [];
    this.currentPayload = null;
    this.currentSampleIndex = 0;
    this.activeView = "final_route";
    this.abortController = null;
    this.geometryHashes = new Map();
    this.webglSupported = this.detectWebGL();
    this.jobId = root.dataset.jobId || "";
    this.linkedSampleId = root.dataset.initialSample || "";
    this.isJobLocked = Boolean(this.jobId);
    this.hasLinkedModel =
      root.dataset.linkedModel === "true" && Boolean(this.linkedSampleId);
    this.timelineTimer = null;
    this.bindControls();
  }

  detectWebGL() {
    try {
      const canvas = document.createElement("canvas");
      return Boolean(
        window.WebGL2RenderingContext && canvas.getContext("webgl2"),
      );
    } catch (_error) {
      return false;
    }
  }

  async initialize() {
    this.setStatus("model_loading", "도면 목록 불러오는 중");
    const jobModelUrl = this.root.dataset.jobModelUrl || "";
    if (this.isJobLocked && jobModelUrl) {
      this.samples = [
        {
          id: this.linkedSampleId,
          label: this.root.dataset.modelLabel || "Uploaded Floorplan",
          thumbnail_url: this.root.dataset.modelThumbnail || "",
          model_url: jobModelUrl,
          status: "ready",
        },
      ];
    } else {
      const response = await fetch("/api/evacuation/samples", {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error("예시 도면 목록을 불러오지 못했습니다.");
      }
      const payload = await response.json();
      const availableSamples = payload.samples || [];
      this.samples = this.isJobLocked
        ? availableSamples.filter(
            (sample) => sample.id === this.linkedSampleId,
          )
        : availableSamples;
    }
    this.renderSelector();
    if (!this.hasLinkedModel || !this.samples.length) {
      this.disableUnlinked3D();
      this.activateView("final_route");
      return;
    }
    const querySample = new URLSearchParams(window.location.search).get("plan");
    const initialId =
      (this.isJobLocked ? this.linkedSampleId : querySample) ||
      this.root.dataset.initialSample ||
      this.samples[0]?.id;
    const initialIndex = Math.max(
      0,
      this.samples.findIndex((sample) => sample.id === initialId),
    );
    if (this.webglSupported) {
      this.scene = new ProceduralBuildingScene(
        this.threeHost,
        (status, label) => this.setStatus(status, label),
      );
    } else {
      this.setStatus(
        "webgl_fallback",
        "WebGL 미지원 · 2D 대형 안내 화면으로 전환",
        true,
      );
      this.tabs
        .filter((tab) => tab.dataset.viewTab.includes("3d") || tab.dataset.viewTab === "model_overview")
        .forEach((tab) => {
          tab.disabled = true;
        });
    }
    await this.selectSample(initialIndex);
    this.activateView(this.webglSupported ? "evacuation_3d" : "final_route");
    this.timelineTimer = window.setInterval(() => {
      if (this.scene && !this.timeline.matches(":active")) {
        this.timeline.value = String(
          Math.round(this.scene.routeRibbon.progress * 1000),
        );
        this.root.dataset.sceneStats = JSON.stringify(this.scene.stats);
      }
    }, 100);
  }

  disableUnlinked3D() {
    this.selector.innerHTML =
      "<p class=\"evacuation-model-note\">현재 업로드 도면과 연결된 3D 건축 모델이 없습니다. 2D 계산 결과만 표시합니다.</p>";
    this.tabs
      .filter(
        (tab) =>
          tab.dataset.viewTab === "evacuation_3d" ||
          tab.dataset.viewTab === "model_overview",
      )
      .forEach((tab) => {
        tab.disabled = true;
      });
    this.root
      .querySelectorAll(
        "[data-viewer-previous-plan], [data-viewer-next-plan]",
      )
      .forEach((button) => {
        button.disabled = true;
      });
    this.setStatus(
      "2d_only",
      "2D 경로 연결됨 · 3D 모델 없음",
    );
    this.buildMeta.textContent = "NO LINKED 3D MODEL FOR THIS UPLOAD";
    this.validationMeta.textContent = "2D ROUTE MODE";
  }

  setStatus(code, label, error = false) {
    this.status.textContent = label;
    this.status.dataset.status = code;
    this.status.toggleAttribute("data-error", error);
  }

  renderSelector() {
    this.selector.replaceChildren();
    this.samples.forEach((sample, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "evacuation-plan-card";
      button.dataset.planId = sample.id;
      button.innerHTML = `
        <img src="${sample.thumbnail_url}" alt="${sample.label}" loading="lazy">
        <span>${String(index + 1).padStart(2, "0")}</span>
        <strong>${sample.label}</strong>
        <small data-plan-status>${sample.status === "ready" ? "READY" : "VALIDATION ERROR"}</small>
      `;
      button.addEventListener("click", () => this.selectSample(index));
      if (this.isJobLocked) {
        button.title = "현재 2D 분석 도면과 연결된 3D 모델";
      }
      this.selector.appendChild(button);
    });
    if (this.isJobLocked) {
      this.root
        .querySelectorAll(
          "[data-viewer-previous-plan], [data-viewer-next-plan]",
        )
        .forEach((button) => {
          button.disabled = true;
        });
    }
  }

  async selectSample(index) {
    if (!this.samples.length) return;
    this.currentSampleIndex =
      (index + this.samples.length) % this.samples.length;
    const sample = this.samples[this.currentSampleIndex];
    this.abortController?.abort();
    this.abortController = new AbortController();
    this.root
      .querySelectorAll("[data-plan-id]")
      .forEach((button) =>
        button.classList.toggle("is-selected", button.dataset.planId === sample.id),
      );
    this.setStatus("model_building", "모델 생성 중");
    this.title.textContent = sample.label;
    const modelUrl = new URL(sample.model_url, window.location.origin);
    if (this.jobId) {
      modelUrl.searchParams.set("job_id", this.jobId);
    }
    const response = await fetch(modelUrl, {
      cache: "no-store",
      signal: this.abortController.signal,
    });
    if (!response.ok) {
      throw new Error(`${sample.label} 모델 데이터를 불러오지 못했습니다.`);
    }
    const payload = await response.json();
    this.currentPayload = payload;
    const previousSample = Array.from(this.geometryHashes.entries()).find(
      ([otherId, hash]) =>
        otherId !== sample.id && hash === payload.geometry_hash,
    );
    this.geometryHashes.set(sample.id, payload.geometry_hash);
    if (previousSample) {
      this.setStatus(
        "validation_error",
        `중복 지오메트리 감지: ${previousSample[0]}`,
        true,
      );
    }
    if (this.scene) {
      const stats = await this.scene.load(payload);
      if (payload.route_sync?.status === "pending") {
        this.renderPendingRouteMeta(stats);
      } else {
        const validation = validateProceduralPayload(payload, stats);
        this.renderBuildMeta(stats, validation);
      }
    }
    this.updateImages(payload.assets);
    this.updateRouteInfo(payload.route);
    this.root.dataset.routeSync =
      payload.route?.route_sync_id ||
      payload.route_sync?.id ||
      payload.route_sync?.status ||
      "";
    if (payload.route_sync?.status === "calculated") {
      this.setStatus("ready", "2D·3D 경로 동기화 완료");
    }
    this.updateUrl(sample.id);
    this.activateView(this.activeView);
  }

  renderPendingRouteMeta(stats) {
    this.buildMeta.textContent =
      `MODEL ${stats.sourceModelId} · ${stats.meshCount} MESHES · ` +
      `${stats.buildMs.toFixed(1)} ms BUILD · ${stats.geometryHash.slice(0, 10)}`;
    this.validationMeta.textContent =
      "2D/3D MODEL LINKED · ROUTE CALCULATION PENDING";
    this.validationMeta.removeAttribute("data-error");
    this.root.dataset.routeSync = "pending";
  }

  updateImages(assets) {
    Object.entries({
      final_route: assets.final_route,
      route_comparison: assets.route_comparison,
      risk_map: assets.risk_map,
    }).forEach(([view, src]) => {
      const image = this.root.querySelector(`[data-route-image="${view}"]`);
      if (image) image.src = src;
    });
  }

  updateRouteInfo(route = {}) {
    const values = {
      exit: route.target_exit_name || route.target_exit_id || "—",
      distance: Number.isFinite(Number(route.distance_m))
        ? `${Number(route.distance_m).toFixed(1)} m`
        : "—",
      eta: Number.isFinite(Number(route.estimated_time_sec))
        ? `${Number(route.estimated_time_sec)} sec`
        : "—",
      averageRisk: Number.isFinite(Number(route.average_risk))
        ? Number(route.average_risk).toFixed(2)
        : "0.00",
      maximumRisk: Number.isFinite(Number(route.maximum_risk ?? route.max_risk))
        ? Number(route.maximum_risk ?? route.max_risk).toFixed(2)
        : "0.00",
    };
    Object.entries(values).forEach(([key, value]) => {
      const node = this.root.querySelector(`[data-route-info="${key}"]`);
      if (node) node.textContent = value;
    });
  }

  renderBuildMeta(stats, validation) {
    this.buildMeta.textContent =
      `MODEL ${stats.sourceModelId} · ${stats.meshCount} MESHES · ` +
      `${stats.buildMs.toFixed(1)} ms BUILD · ${stats.geometryHash.slice(0, 10)}`;
    this.validationMeta.textContent =
      `${validation.passed}/${validation.total} CHECKS · ` +
      `2D/3D Δ ${validation.metrics.lengthDifferencePct.toFixed(3)}% · ` +
      `WALL COLLISION ${validation.metrics.wallCollisionCount}`;
    this.validationMeta.toggleAttribute(
      "data-error",
      validation.passed !== validation.total,
    );
    this.root.dataset.validation = JSON.stringify(validation);
    this.root.dataset.sceneStats = JSON.stringify(stats);
  }

  updateUrl(sampleId) {
    const url = new URL(window.location.href);
    url.searchParams.set("plan", sampleId);
    window.history.replaceState({ plan: sampleId }, "", url);
  }

  activateView(view) {
    if (!VIEW_LABELS[view]) return;
    if (
      (!this.webglSupported || !this.hasLinkedModel) &&
      (view === "evacuation_3d" || view === "model_overview")
    ) {
      view = "final_route";
    }
    this.activeView = view;
    this.tabs.forEach((tab) => {
      tab.classList.toggle("is-active", tab.dataset.viewTab === view);
      tab.setAttribute("aria-selected", String(tab.dataset.viewTab === view));
    });
    this.imagePanels.forEach((panel, panelId) => {
      const shouldShow =
        panelId === view ||
        (panelId === "webgl" &&
          (view === "evacuation_3d" || view === "model_overview"));
      panel.hidden = !shouldShow;
    });
    const is3D = view === "evacuation_3d" || view === "model_overview";
    this.scene?.setVisible(is3D);
    this.scene?.setRouteVisible(view !== "model_overview");
    this.root.dataset.activeView = view;
  }

  cycleView(direction) {
    const views = Object.keys(VIEW_LABELS);
    const index = views.indexOf(this.activeView);
    this.activateView(views[(index + direction + views.length) % views.length]);
  }

  bindControls() {
    this.tabs.forEach((tab) => {
      tab.addEventListener("click", () => this.activateView(tab.dataset.viewTab));
    });
    this.root
      .querySelector("[data-viewer-previous-view]")
      .addEventListener("click", () => this.cycleView(-1));
    this.root
      .querySelector("[data-viewer-next-view]")
      .addEventListener("click", () => this.cycleView(1));
    this.root
      .querySelector("[data-viewer-previous-plan]")
      .addEventListener("click", () => {
        if (!this.isJobLocked) {
          this.selectSample(this.currentSampleIndex - 1);
        }
      });
    this.root
      .querySelector("[data-viewer-next-plan]")
      .addEventListener("click", () => {
        if (!this.isJobLocked) {
          this.selectSample(this.currentSampleIndex + 1);
        }
      });
    this.playButton.addEventListener("click", () => {
      this.scene?.setPlaying(true);
      this.playButton.classList.add("is-active");
      this.pauseButton.classList.remove("is-active");
    });
    this.pauseButton.addEventListener("click", () => {
      this.scene?.setPlaying(false);
      this.pauseButton.classList.add("is-active");
      this.playButton.classList.remove("is-active");
    });
    this.root
      .querySelector("[data-viewer-replay]")
      .addEventListener("click", () => {
        this.scene?.replay();
        this.activateView("evacuation_3d");
      });
    this.root
      .querySelector("[data-viewer-toggle-dimension]")
      .addEventListener("click", () => {
        this.activateView(
          this.activeView === "evacuation_3d" ? "final_route" : "evacuation_3d",
        );
      });
    this.root
      .querySelector("[data-viewer-fit]")
      .addEventListener("click", () => this.scene?.fitCamera());
    this.root
      .querySelector("[data-viewer-fullscreen]")
      .addEventListener("click", async () => {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await this.root.requestFullscreen();
      });
    this.root
      .querySelector("[data-viewer-speed]")
      .addEventListener("change", (event) =>
        this.scene?.setSpeed(Number(event.target.value)),
      );
    this.root
      .querySelector("[data-viewer-follow]")
      .addEventListener("change", (event) =>
        this.scene?.setFollowCamera(event.target.checked),
      );
    this.root
      .querySelector("[data-viewer-hazards]")
      .addEventListener("change", (event) =>
        this.scene?.setHazardsVisible(event.target.checked),
      );
    this.root
      .querySelector("[data-viewer-labels]")
      .addEventListener("change", (event) =>
        this.scene?.setLabelsVisible(event.target.checked),
      );
    this.root
      .querySelector("[data-viewer-candidates]")
      .addEventListener("change", (event) =>
        this.scene?.setCandidatesVisible(event.target.checked),
      );
    this.root
      .querySelector("[data-viewer-wall-opacity]")
      .addEventListener("input", (event) =>
        this.scene?.setWallOpacity(Number(event.target.value) / 100),
      );
    this.timeline.addEventListener("input", (event) => {
      this.scene?.seek(Number(event.target.value) / 1000);
    });
    this.recordButton.addEventListener("click", () => this.recordVideo());
    this.root
      .querySelector("[data-viewer-snapshot]")
      .addEventListener("click", () => this.exportSnapshot());
    window.addEventListener("keydown", (event) => {
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (!this.isJobLocked && event.key === "ArrowLeft") {
        this.selectSample(this.currentSampleIndex - 1);
      }
      if (!this.isJobLocked && event.key === "ArrowRight") {
        this.selectSample(this.currentSampleIndex + 1);
      }
      if (event.key === " ") {
        event.preventDefault();
        const playing = !this.scene?.routeRibbon.playing;
        this.scene?.setPlaying(playing);
      }
    });
    window.addEventListener("grida:route-updated", (event) => {
      const payload = event.detail;
      if (!payload) return;
      void this.handleRouteUpdate(payload).catch((error) => {
        this.setStatus("route_sync_error", error.message, true);
      });
    });
  }

  async handleRouteUpdate(payload) {
    this.updateImages(payload.images || {});
    this.updateRouteInfo(payload);
    if (!this.hasLinkedModel || !this.scene) {
      this.activateView("final_route");
      this.setStatus("2d_only", "2D 경로 계산 완료 · 연결된 3D 모델 없음");
      return;
    }
    if (
      payload.sample_id &&
      this.linkedSampleId &&
      payload.sample_id !== this.linkedSampleId
    ) {
      this.setStatus(
        "route_model_mismatch",
        "2D 경로와 3D 모델의 도면 ID가 일치하지 않습니다.",
        true,
      );
      return;
    }
    if (
      !this.currentPayload ||
      this.currentPayload.sample_id !== this.linkedSampleId
    ) {
      const linkedIndex = this.samples.findIndex(
        (sample) => sample.id === this.linkedSampleId,
      );
      if (linkedIndex < 0) {
        this.setStatus(
          "route_model_mismatch",
          "현재 도면과 연결된 3D 모델을 찾을 수 없습니다.",
          true,
        );
        return;
      }
      await this.selectSample(linkedIndex);
      this.updateImages(payload.images || {});
    }

    const updateStarted = performance.now();
    this.scene.updateDynamicRoute(payload);
    this.scene.stats.routeLength3dM = this.scene.routeRibbon.routeLengthM;
    this.currentPayload = {
      ...this.currentPayload,
      route: payload,
      route_sync: payload.route_sync || {
        id: payload.route_sync_id,
        job_id: payload.job_id,
        sample_id: payload.sample_id,
        status: "calculated",
      },
      assets: {
        ...this.currentPayload.assets,
        ...(payload.images || {}),
      },
    };
    const validation = validateProceduralPayload(
      this.currentPayload,
      this.scene.stats,
    );
    this.renderBuildMeta(this.scene.stats, validation);
    this.root.dataset.lastRouteUpdateMs = (
      performance.now() - updateStarted
    ).toFixed(2);
    this.root.dataset.routeSync =
      payload.route_sync_id || payload.route_sync?.id || "calculated";
    this.activateView("evacuation_3d");
    this.setStatus(
      payload.dynamic_reroute?.triggered ? "rerouting" : "ready",
      payload.dynamic_reroute?.triggered
        ? "2D·3D 재탐색 경로 동기화 완료"
        : "2D·3D 경로 동기화 완료",
    );
  }

  async recordVideo() {
    if (!this.scene || !this.currentPayload) return;
    this.recordButton.disabled = true;
    try {
      this.activateView("evacuation_3d");
      this.scene.replay();
      this.scene.setPlaying(true);
      this.setStatus("recording", "1920×1080 WebM 녹화 중");
      const result = await recordCanvasWebM({
        canvas: this.scene.renderer.domElement,
        filename:
          VIDEO_NAMES[this.currentPayload.sample_id] ||
          `${this.currentPayload.sample_id}_evacuation.webm`,
        durationSeconds: this.scene.routeRibbon.duration,
        onProgress: (progress) => {
          this.recordButton.textContent = `RECORDING ${Math.round(progress * 100)}%`;
        },
      });
      this.root.dataset.lastVideoExport = JSON.stringify(result);
      this.setStatus("ready", "WebM 저장 완료");
    } catch (error) {
      this.setStatus("video_error", error.message, true);
    } finally {
      this.recordButton.disabled = false;
      this.recordButton.textContent = "SAVE WEBM";
    }
  }

  async exportSnapshot() {
    if (!this.scene || !this.currentPayload) return;
    try {
      const result = await exportCanvasPng(
        this.scene.renderer.domElement,
        `${this.currentPayload.sample_id}_evacuation_1920x1080.png`,
      );
      this.root.dataset.lastPngExport = JSON.stringify(result);
      this.setStatus("ready", "1920×1080 PNG 저장 완료");
    } catch (error) {
      this.setStatus("export_error", error.message, true);
    }
  }

  dispose() {
    window.clearInterval(this.timelineTimer);
    this.abortController?.abort();
    this.scene?.dispose();
  }
}

const root = document.querySelector("[data-evacuation-viewer]");
if (root) {
  const viewer = new EvacuationViewer(root);
  window.gridaEvacuationViewer = viewer;
  viewer.initialize().catch((error) => {
    viewer.setStatus("viewer_error", error.message, true);
    root.dataset.viewerError = error.stack || error.message;
  });
  window.addEventListener("beforeunload", () => viewer.dispose(), { once: true });
}
