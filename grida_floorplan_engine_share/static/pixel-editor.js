(() => {
  const editor = document.querySelector("[data-pixel-editor]");
  if (!editor) {
    return;
  }

  const canvas = editor.querySelector("[data-editor-canvas]");
  const statusNode = editor.querySelector("[data-editor-status]");
  const cellInput = editor.querySelector("[data-cell-size]");
  const brushInput = editor.querySelector("[data-brush-size]");
  const zoomInput = editor.querySelector("[data-zoom]");
  const gridToggle = editor.querySelector("[data-grid-toggle]");
  const saveButton = editor.querySelector("[data-editor-save]");
  const resetButton = editor.querySelector("[data-editor-reset]");
  const toolButtons = Array.from(editor.querySelectorAll("[data-tool]"));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  let width = 0;
  let height = 0;
  let wallPixels = new Uint8Array(0);
  let activeTool = "draw";
  let isPainting = false;
  let currentMaskUrl = editor.dataset.wallMaskUrl;

  const clampNumber = (value, min, max, fallback) => {
    const numberValue = Number(value);
    if (!Number.isFinite(numberValue)) {
      return fallback;
    }
    return Math.min(max, Math.max(min, numberValue));
  };

  const setStatus = (message, isError = false) => {
    statusNode.textContent = message;
    statusNode.toggleAttribute("data-error", isError);
  };

  const withCacheBust = (url) => {
    const joiner = url.includes("?") ? "&" : "?";
    return `${url}${joiner}editor=${Date.now()}`;
  };

  const applyZoom = () => {
    const zoom = clampNumber(zoomInput.value, 50, 250, 100) / 100;
    canvas.style.width = `${Math.max(1, Math.round(width * zoom))}px`;
    canvas.style.height = `${Math.max(1, Math.round(height * zoom))}px`;
  };

  const getCellSize = () => Math.round(clampNumber(cellInput.value, 2, 48, 8));

  const drawGrid = () => {
    if (!gridToggle.checked) {
      return;
    }

    const cellSize = getCellSize();
    if (width / cellSize > 340 || height / cellSize > 340) {
      return;
    }

    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
    ctx.lineWidth = 1;

    for (let x = 0; x <= width; x += cellSize) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, height);
      ctx.stroke();
    }

    for (let y = 0; y <= height; y += cellSize) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(width, y + 0.5);
      ctx.stroke();
    }

    ctx.restore();
  };

  const render = () => {
    if (!width || !height) {
      return;
    }

    const imageData = ctx.createImageData(width, height);
    const data = imageData.data;

    for (let index = 0; index < wallPixels.length; index += 1) {
      const outputIndex = index * 4;
      if (wallPixels[index]) {
        data[outputIndex] = 42;
        data[outputIndex + 1] = 195;
        data[outputIndex + 2] = 8;
      } else {
        data[outputIndex] = 8;
        data[outputIndex + 1] = 8;
        data[outputIndex + 2] = 8;
      }
      data[outputIndex + 3] = 255;
    }

    ctx.putImageData(imageData, 0, 0);
    drawGrid();
  };

  const loadMask = (url) => {
    setStatus("LOADING");
    const image = new Image();
    image.onload = () => {
      width = image.naturalWidth;
      height = image.naturalHeight;
      canvas.width = width;
      canvas.height = height;

      const sourceCanvas = document.createElement("canvas");
      sourceCanvas.width = width;
      sourceCanvas.height = height;
      const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
      sourceCtx.drawImage(image, 0, 0);

      const sourceData = sourceCtx.getImageData(0, 0, width, height).data;
      wallPixels = new Uint8Array(width * height);
      for (let index = 0; index < wallPixels.length; index += 1) {
        const sourceIndex = index * 4;
        const luminance =
          sourceData[sourceIndex] * 0.299 +
          sourceData[sourceIndex + 1] * 0.587 +
          sourceData[sourceIndex + 2] * 0.114;
        wallPixels[index] = luminance > 127 ? 1 : 0;
      }

      applyZoom();
      render();
      setStatus("READY");
    };

    image.onerror = () => {
      setStatus("MASK LOAD ERROR", true);
    };

    image.src = withCacheBust(url);
  };

  const setBlock = (cellX, cellY, value) => {
    const cellSize = getCellSize();
    const left = cellX * cellSize;
    const top = cellY * cellSize;
    const right = Math.min(width, left + cellSize);
    const bottom = Math.min(height, top + cellSize);

    for (let y = Math.max(0, top); y < bottom; y += 1) {
      const rowOffset = y * width;
      for (let x = Math.max(0, left); x < right; x += 1) {
        wallPixels[rowOffset + x] = value;
      }
    }
  };

  const paintAt = (event) => {
    if (!width || !height) {
      return;
    }

    event.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(((event.clientX - rect.left) / rect.width) * width);
    const y = Math.floor(((event.clientY - rect.top) / rect.height) * height);
    const cellSize = getCellSize();
    const brushSize = clampNumber(brushInput.value, 1, 12, 1);
    const centerCellX = Math.floor(x / cellSize);
    const centerCellY = Math.floor(y / cellSize);
    const startOffset = Math.floor((brushSize - 1) / 2);
    const value = activeTool === "draw" ? 1 : 0;

    for (let dy = 0; dy < brushSize; dy += 1) {
      for (let dx = 0; dx < brushSize; dx += 1) {
        setBlock(centerCellX + dx - startOffset, centerCellY + dy - startOffset, value);
      }
    }

    render();
  };

  const createMaskDataUrl = () => {
    const outputCanvas = document.createElement("canvas");
    outputCanvas.width = width;
    outputCanvas.height = height;
    const outputCtx = outputCanvas.getContext("2d");
    const imageData = outputCtx.createImageData(width, height);
    const data = imageData.data;

    for (let index = 0; index < wallPixels.length; index += 1) {
      const outputIndex = index * 4;
      const value = wallPixels[index] ? 255 : 0;
      data[outputIndex] = value;
      data[outputIndex + 1] = value;
      data[outputIndex + 2] = value;
      data[outputIndex + 3] = 255;
    }

    outputCtx.putImageData(imageData, 0, 0);
    return outputCanvas.toDataURL("image/png");
  };

  const updateResultImages = (images) => {
    Object.entries(images).forEach(([key, url]) => {
      const image = document.querySelector(`[data-result-image="${key}"]`);
      if (image) {
        image.src = url;
      }
    });
  };

  const updateMetrics = (payload) => {
    ["node_count", "edge_count", "key_node_count"].forEach((key) => {
      const metric = document.querySelector(`[data-metric="${key}"]`);
      if (metric && payload[key] !== undefined) {
        metric.textContent = payload[key];
      }
    });
  };

  const updateNodeTable = (nodes) => {
    const tbody = document.querySelector("[data-node-table]");
    if (!tbody || !Array.isArray(nodes)) {
      return;
    }

    tbody.replaceChildren(
      ...nodes.map((node) => {
        const row = document.createElement("tr");
        ["id", "type", "x", "y"].forEach((key) => {
          const cell = document.createElement("td");
          cell.textContent = node[key] ?? "";
          row.appendChild(cell);
        });
        return row;
      })
    );
  };

  const saveMask = async () => {
    if (!width || !height) {
      return;
    }

    saveButton.disabled = true;
    setStatus("SAVING");

    try {
      const response = await fetch(editor.dataset.editUrl, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          job_id: editor.dataset.jobId,
          mask_data_url: createMaskDataUrl(),
        }),
      });
      const payload = await response.json();

      if (!response.ok) {
        throw new Error(payload.error || "Save failed.");
      }

      updateMetrics(payload);
      updateResultImages(payload.images);
      updateNodeTable(payload.nodes);

      const graphLink = document.querySelector("[data-graph-link]");
      if (graphLink) {
        graphLink.href = payload.graph_json_url;
      }
      const wallConfidenceLink = document.querySelector("[data-wall-confidence-link]");
      if (wallConfidenceLink && payload.wall_confidence_json_url) {
        wallConfidenceLink.href = payload.wall_confidence_json_url;
      }

      currentMaskUrl = payload.images.wall_mask;
      editor.dataset.wallMaskUrl = currentMaskUrl;
      setStatus("SAVED");
    } catch (error) {
      setStatus(error.message || "SAVE ERROR", true);
    } finally {
      saveButton.disabled = false;
    }
  };

  toolButtons.forEach((button) => {
    button.addEventListener("click", () => {
      activeTool = button.dataset.tool;
      toolButtons.forEach((item) => item.classList.toggle("is-active", item === button));
    });
  });

  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    isPainting = true;
    paintAt(event);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (isPainting) {
      paintAt(event);
    }
  });

  const stopPainting = () => {
    isPainting = false;
  };

  canvas.addEventListener("pointerup", stopPainting);
  canvas.addEventListener("pointercancel", stopPainting);
  canvas.addEventListener("pointerleave", stopPainting);
  cellInput.addEventListener("input", render);
  cellInput.addEventListener("change", () => {
    cellInput.value = getCellSize();
    render();
  });
  gridToggle.addEventListener("change", render);
  zoomInput.addEventListener("input", applyZoom);
  resetButton.addEventListener("click", () => loadMask(currentMaskUrl));
  saveButton.addEventListener("click", saveMask);

  loadMask(currentMaskUrl);
})();
