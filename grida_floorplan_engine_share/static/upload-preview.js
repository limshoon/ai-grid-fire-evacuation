(() => {
  const heroTitle = document.querySelector(".hero-copy h1");
  const heroEyebrow = document.querySelector(".hero-copy .eyebrow");
  if (heroTitle) {
    heroTitle.textContent = "GRIDA";
  }
  if (heroEyebrow) {
    heroEyebrow.textContent = "GRIDA";
  }
  document.title = "GRIDA";

  const fileDrop = document.querySelector(".file-drop");
  if (!fileDrop) {
    return;
  }

  const input = fileDrop.querySelector('input[type="file"]');
  const sampleInput = document.querySelector("[data-sample-image]");
  const sampleButtons = document.querySelectorAll("[data-sample-floorplan]");
  let previewImage = fileDrop.querySelector(".upload-preview-image");
  const placeholder = fileDrop.querySelector("span");
  if (!input) {
    return;
  }

  const ensurePreviewImage = () => {
    if (previewImage) {
      return previewImage;
    }
    previewImage = document.createElement("img");
    previewImage.className = "upload-preview-image";
    previewImage.alt = "업로드 이미지 미리보기";
    previewImage.hidden = true;
    fileDrop.insertBefore(previewImage, placeholder || null);
    return previewImage;
  };

  let objectUrl = "";

  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (file && sampleInput) {
      sampleInput.value = "";
      sampleButtons.forEach((button) => button.classList.remove("is-selected"));
    }
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = "";
    }

    if (!file) {
      if (previewImage) {
        previewImage.hidden = true;
        previewImage.removeAttribute("src");
      }
      fileDrop.classList.remove("has-preview");
      if (placeholder) {
        placeholder.hidden = false;
      }
      return;
    }

    objectUrl = URL.createObjectURL(file);
    const image = ensurePreviewImage();
    image.src = objectUrl;
    image.hidden = false;
    fileDrop.classList.add("has-preview");
    if (placeholder) {
      placeholder.hidden = true;
    }
  });

  if (sampleButtons.length && sampleInput) {
    sampleButtons.forEach((sampleButton) => sampleButton.addEventListener("click", () => {
      const sampleName = sampleButton.dataset.sampleFloorplan || "";
      const sampleUrl = sampleButton.dataset.sampleUrl || "";
      if (!sampleName || !sampleUrl) {
        return;
      }

      input.value = "";
      sampleInput.value = sampleName;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = "";
      }

      const image = ensurePreviewImage();
      image.src = sampleUrl;
      image.alt = "선택된 예시 도면";
      image.hidden = false;
      fileDrop.classList.add("has-preview");
      if (placeholder) {
        placeholder.hidden = true;
      }
      sampleButtons.forEach((button) => button.classList.remove("is-selected"));
      sampleButton.classList.add("is-selected");
    }));
  }
})();
