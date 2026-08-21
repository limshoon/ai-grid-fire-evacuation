(() => {
  const slugify = (value) =>
    String(value || "grida-report-card")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "");

  const downloadCanvas = (canvas, filename) => {
    const link = document.createElement("a");
    link.download = filename;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  const captureCard = async (targetId, button) => {
    const target = document.getElementById(targetId);
    if (!target) {
      return;
    }

    if (!window.html2canvas) {
      alert("html2canvas is not loaded. Use the browser screenshot tool instead.");
      return;
    }

    const originalText = button.textContent;
    button.disabled = true;
    button.textContent = "Capturing...";
    try {
      const canvas = await window.html2canvas(target, {
        backgroundColor: "#0d1014",
        scale: 2,
        useCORS: true,
      });
      downloadCanvas(canvas, `${slugify(targetId)}.png`);
    } catch (error) {
      alert(`Capture failed: ${error.message || error}`);
    } finally {
      button.disabled = false;
      button.textContent = originalText;
    }
  };

  document.addEventListener("click", (event) => {
    const button = event.target.closest("[data-capture-target]");
    if (!button) {
      return;
    }
    captureCard(button.dataset.captureTarget, button);
  });
})();
