/**
 * Handwritten Digit & Word Recognition System - Frontend Logic
 * Supports Smart Auto mode, TrOCR word/letter recognition, MNIST DNN digits,
 * multi-digit segmentation, pen/eraser, paper/chalkboard toggle, live auto-predict,
 * prediction history with CSV export, and dark mode.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation & Theme Elements
  const modelStatusBadge = document.getElementById("modelStatusBadge");
  const heroAccVal = document.getElementById("heroAccVal");
  const specAccuracy = document.getElementById("specAccuracy");
  const mobileToggle = document.getElementById("mobileToggle");
  const navMenu = document.getElementById("navMenu");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const btnHeroDraw = document.getElementById("btnHeroDraw");
  const btnHeroUpload = document.getElementById("btnHeroUpload");

  // Mode Selector
  const modePills = document.querySelectorAll(".mode-pill");

  // Tabs
  const tabCanvasBtn = document.getElementById("tabCanvasBtn");
  const tabUploadBtn = document.getElementById("tabUploadBtn");
  const canvasTabContent = document.getElementById("canvasTabContent");
  const uploadTabContent = document.getElementById("uploadTabContent");

  // Canvas & Tools
  const canvasWrapper = document.getElementById("canvasWrapper");
  const canvas = document.getElementById("digitCanvas");
  const ctx = canvas.getContext("2d");
  const brushSlider = document.getElementById("brushSize");
  const brushSizeLabel = document.getElementById("brushSizeLabel");
  const penToolBtn = document.getElementById("penToolBtn");
  const eraserToolBtn = document.getElementById("eraserToolBtn");
  const canvasSurfaceBtn = document.getElementById("canvasSurfaceBtn");
  const autoPredictToggle = document.getElementById("autoPredictToggle");
  const clearCanvasBtn = document.getElementById("clearCanvasBtn");
  const undoCanvasBtn = document.getElementById("undoCanvasBtn");
  const predictCanvasBtn = document.getElementById("predictCanvasBtn");
  const canvasPlaceholder = document.getElementById("canvasPlaceholder");
  const canvasPlaceholderText = document.getElementById("canvasPlaceholderText");
  const sampleChips = document.querySelectorAll(".sample-chip");

  // Upload
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const browseFileBtn = document.getElementById("browseFileBtn");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const uploadPreviewWrapper = document.getElementById("uploadPreviewWrapper");
  const uploadPreviewImg = document.getElementById("uploadPreviewImg");
  const uploadFileName = document.getElementById("uploadFileName");
  const uploadFileSize = document.getElementById("uploadFileSize");
  const removeFileBtn = document.getElementById("removeFileBtn");
  const predictUploadBtn = document.getElementById("predictUploadBtn");

  // Result Section
  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const predictionContent = document.getElementById("predictionContent");
  const inferenceStatus = document.getElementById("inferenceStatus");
  const resultBoxLabel = document.getElementById("resultBoxLabel");
  const predictedDigitDisplay = document.getElementById("predictedDigitDisplay");
  const confidenceDisplay = document.getElementById("confidenceDisplay");
  const engineTagDisplay = document.getElementById("engineTagDisplay");
  const previewBoxLabel = document.getElementById("previewBoxLabel");
  const previewImgFrame = document.getElementById("previewImgFrame");
  const preprocessedImgDisplay = document.getElementById("preprocessedImgDisplay");
  const tensorNoteDisplay = document.getElementById("tensorNoteDisplay");
  const segmentsSection = document.getElementById("segmentsSection");
  const segmentsCountLabel = document.getElementById("segmentsCountLabel");
  const segmentsStrip = document.getElementById("segmentsStrip");
  const probabilitiesSection = document.getElementById("probabilitiesSection");
  const probBarsList = document.getElementById("probBarsList");
  const tryAgainBtn = document.getElementById("tryAgainBtn");
  const errorAlert = document.getElementById("errorAlert");
  const errorMessage = document.getElementById("errorMessage");

  // History
  const historyList = document.getElementById("historyList");
  const exportHistoryBtn = document.getElementById("exportHistoryBtn");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  // State Variables
  let currentMode = "auto";
  let isDrawing = false;
  let hasStrokes = false;
  let strokeHistory = [];
  let brushSize = parseInt(brushSlider.value, 10) || 12;
  let activeTool = "pen"; // 'pen' | 'eraser'
  let paperMode = false; // false = dark chalkboard, true = white paper
  let uploadedFile = null;
  let autoPredictTimer = null;
  let predictionHistory = [];

  function getBgColor() {
    return paperMode ? "#FFFFFF" : "#111827";
  }

  function getStrokeColor() {
    if (activeTool === "eraser") return getBgColor();
    return paperMode ? "#0F172A" : "#FFFFFF";
  }

  function initCanvas() {
    ctx.fillStyle = getBgColor();
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = getStrokeColor();
    ctx.lineWidth = activeTool === "eraser" ? brushSize * 1.6 : brushSize;
    strokeHistory = [];
    hasStrokes = false;
    canvasPlaceholder.classList.remove("hidden");
    saveCanvasState();
  }

  function saveCanvasState() {
    strokeHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (strokeHistory.length > 25) strokeHistory.shift();
  }

  initCanvas();

  // Dark UI Theme Toggle
  function applyTheme(dark) {
    document.body.classList.toggle("dark-mode", dark);
    if (themeToggleBtn) {
      themeToggleBtn.innerHTML = dark
        ? '<i class="fa-solid fa-sun"></i>'
        : '<i class="fa-solid fa-moon"></i>';
    }
    try {
      localStorage.setItem("digitai_dark_mode", dark ? "1" : "0");
    } catch (_) {}
  }

  try {
    if (localStorage.getItem("digitai_dark_mode") === "1") {
      applyTheme(true);
    }
  } catch (_) {}

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      applyTheme(!document.body.classList.contains("dark-mode"));
    });
  }

  // Mode Switching
  function updateCanvasForMode(mode) {
    const isSingleDigit = mode === "digit";
    const targetW = isSingleDigit ? 280 : 520;
    const targetH = isSingleDigit ? 280 : 220;

    canvasWrapper.classList.toggle("wide-canvas", !isSingleDigit);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
      initCanvas();
    }

    if (mode === "digit") {
      canvasPlaceholderText.textContent = "Draw digit 0-9 here";
      brushSlider.value = 18;
    } else if (mode === "multi_digit") {
      canvasPlaceholderText.textContent = "Draw a number (e.g. 2026)";
      brushSlider.value = 12;
    } else if (mode === "word") {
      canvasPlaceholderText.textContent = 'Write a word or letter (e.g. "sar")';
      brushSlider.value = 10;
    } else {
      canvasPlaceholderText.textContent = 'Draw a digit, letter, or word (e.g. "sar")';
      brushSlider.value = 12;
    }

    brushSize = parseInt(brushSlider.value, 10);
    brushSizeLabel.textContent = `${brushSize}px`;
    ctx.lineWidth = activeTool === "eraser" ? brushSize * 1.6 : brushSize;
  }

  modePills.forEach((pill) => {
    pill.addEventListener("click", () => {
      modePills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      currentMode = pill.getAttribute("data-mode") || "auto";
      updateCanvasForMode(currentMode);
      hideError();
    });
  });

  // Brush Slider
  brushSlider.addEventListener("input", (e) => {
    brushSize = parseInt(e.target.value, 10);
    brushSizeLabel.textContent = `${brushSize}px`;
    ctx.lineWidth = activeTool === "eraser" ? brushSize * 1.6 : brushSize;
  });

  // Pen / Eraser Tools
  penToolBtn.addEventListener("click", () => {
    activeTool = "pen";
    penToolBtn.classList.add("active");
    eraserToolBtn.classList.remove("active");
    ctx.strokeStyle = getStrokeColor();
    ctx.lineWidth = brushSize;
  });

  eraserToolBtn.addEventListener("click", () => {
    activeTool = "eraser";
    eraserToolBtn.classList.add("active");
    penToolBtn.classList.remove("active");
    ctx.strokeStyle = getStrokeColor();
    ctx.lineWidth = brushSize * 1.6;
  });

  // Paper / Chalkboard Surface Toggle
  canvasSurfaceBtn.addEventListener("click", () => {
    paperMode = !paperMode;
    canvasWrapper.classList.toggle("paper-mode", paperMode);
    canvasSurfaceBtn.innerHTML = paperMode
      ? '<i class="fa-solid fa-circle-half-stroke"></i> Dark'
      : '<i class="fa-solid fa-circle-half-stroke"></i> Paper';
    initCanvas();
    hideError();
  });

  // Get Canvas Pointer Coordinates
  function getCanvasCoords(event) {
    const rect = canvas.getBoundingClientRect();
    const clientX = event.clientX !== undefined ? event.clientX : (event.touches && event.touches[0].clientX);
    const clientY = event.clientY !== undefined ? event.clientY : (event.touches && event.touches[0].clientY);
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY
    };
  }

  function startDrawing(e) {
    e.preventDefault();
    if (autoPredictTimer) {
      clearTimeout(autoPredictTimer);
      autoPredictTimer = null;
    }
    isDrawing = true;
    hasStrokes = true;
    canvasPlaceholder.classList.add("hidden");
    const { x, y } = getCanvasCoords(e);
    ctx.strokeStyle = getStrokeColor();
    ctx.fillStyle = getStrokeColor();
    ctx.lineWidth = activeTool === "eraser" ? brushSize * 1.6 : brushSize;
    ctx.beginPath();
    ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(x, y);
  }

  function draw(e) {
    if (!isDrawing) return;
    e.preventDefault();
    const { x, y } = getCanvasCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
  }

  function stopDrawing() {
    if (!isDrawing) return;
    isDrawing = false;
    ctx.closePath();
    saveCanvasState();

    if (autoPredictToggle && autoPredictToggle.checked && hasStrokes) {
      autoPredictTimer = setTimeout(() => {
        if (hasStrokes && !isDrawing) {
          predictCanvasBtn.click();
        }
      }, 550);
    }
  }

  canvas.addEventListener("pointerdown", startDrawing);
  canvas.addEventListener("pointermove", draw);
  canvas.addEventListener("pointerup", stopDrawing);
  canvas.addEventListener("pointercancel", stopDrawing);
  canvas.addEventListener("pointerleave", stopDrawing);

  // Clear Canvas
  clearCanvasBtn.addEventListener("click", () => {
    if (autoPredictTimer) clearTimeout(autoPredictTimer);
    initCanvas();
    hideError();
  });

  // Undo Last Stroke
  undoCanvasBtn.addEventListener("click", () => {
    if (strokeHistory.length > 1) {
      strokeHistory.pop();
      const prevState = strokeHistory[strokeHistory.length - 1];
      ctx.putImageData(prevState, 0, 0);
      if (strokeHistory.length === 1) {
        hasStrokes = false;
        canvasPlaceholder.classList.remove("hidden");
      }
      hideError();
    } else if (strokeHistory.length === 1) {
      initCanvas();
      hideError();
    }
  });

  // Sample Drawing Helpers
  sampleChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const sample = chip.getAttribute("data-sample");
      drawSample(sample);
    });
  });

  function drawSample(sample) {
    // Switch to Auto mode if sample is multi-char or letter and currently in digit-only mode
    if ((sample.length > 1 || /^[A-Za-z]+$/.test(sample)) && currentMode === "digit") {
      const autoPill = document.querySelector('.mode-pill[data-mode="auto"]');
      if (autoPill) autoPill.click();
    }

    initCanvas();
    canvasPlaceholder.classList.add("hidden");
    hasStrokes = true;

    const strokeCol = paperMode ? "#0F172A" : "#FFFFFF";
    ctx.save();
    ctx.strokeStyle = strokeCol;
    ctx.fillStyle = strokeCol;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const cx = canvas.width / 2;
    const cy = canvas.height / 2;

    if (sample === "7") {
      ctx.lineWidth = 20;
      ctx.beginPath();
      ctx.moveTo(cx - 55, cy - 70);
      ctx.lineTo(cx + 55, cy - 72);
      ctx.lineTo(cx - 15, cy + 72);
      ctx.stroke();
    } else if (sample === "3") {
      ctx.lineWidth = 18;
      ctx.beginPath();
      ctx.arc(cx - 4, cy - 38, 42, -Math.PI * 0.85, Math.PI * 0.52, false);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx - 4, cy + 40, 46, -Math.PI * 0.52, Math.PI * 0.88, false);
      ctx.stroke();
    } else if (sample === "0") {
      ctx.lineWidth = 20;
      ctx.beginPath();
      ctx.ellipse(cx, cy, 44, 72, 0, 0, Math.PI * 2);
      ctx.stroke();
    } else if (sample === "A") {
      ctx.lineWidth = 14;
      ctx.beginPath();
      ctx.moveTo(cx - 48, cy + 68);
      ctx.lineTo(cx, cy - 68);
      ctx.lineTo(cx + 48, cy + 68);
      ctx.moveTo(cx - 28, cy + 12);
      ctx.lineTo(cx + 28, cy + 12);
      ctx.stroke();
    } else if (sample === "sar") {
      // Crisp cursive/print-friendly handwritten 'sar'
      ctx.font = 'italic 98px "Segoe Print", "Bradley Hand", "Comic Sans MS", cursive';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("sar", cx, cy + 4);
    } else if (sample === "2026") {
      ctx.font = 'bold 88px "Segoe Print", "Comic Sans MS", sans-serif';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("2026", cx, cy + 4);
    }

    ctx.restore();
    saveCanvasState();
  }

  // Mobile Navigation & Hero Tab Sync
  if (mobileToggle && navMenu) {
    mobileToggle.addEventListener("click", () => {
      navMenu.classList.toggle("open");
    });

    navMenu.querySelectorAll(".nav-link").forEach((link) => {
      link.addEventListener("click", () => {
        navMenu.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
        link.classList.add("active");
        navMenu.classList.remove("open");
      });
    });
  }

  if (btnHeroDraw) {
    btnHeroDraw.addEventListener("click", () => {
      tabCanvasBtn.click();
    });
  }

  if (btnHeroUpload) {
    btnHeroUpload.addEventListener("click", () => {
      tabUploadBtn.click();
    });
  }

  // Tab Switching
  tabCanvasBtn.addEventListener("click", () => {
    tabCanvasBtn.classList.add("active");
    tabUploadBtn.classList.remove("active");
    canvasTabContent.classList.add("active");
    uploadTabContent.classList.remove("active");
  });

  tabUploadBtn.addEventListener("click", () => {
    tabUploadBtn.classList.add("active");
    tabCanvasBtn.classList.remove("active");
    uploadTabContent.classList.add("active");
    canvasTabContent.classList.remove("active");
  });

  // File Upload Handling
  browseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", () => {
    if (!uploadedFile) fileInput.click();
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  function handleSelectedFile(file) {
    hideError();
    const validTypes = ["image/png", "image/jpeg", "image/jpg", "image/bmp", "image/x-ms-bmp", "image/webp"];
    const validExt = /\.(png|jpe?g|bmp|webp)$/i.test(file.name || "");
    if (!validTypes.includes(file.type) && !validExt) {
      showError("Unsupported file type. Please upload a PNG, JPG, JPEG, BMP, or WEBP image.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      showError("File size exceeds 5MB limit. Please select a smaller image.");
      return;
    }

    uploadedFile = file;
    uploadFileName.textContent = file.name;
    uploadFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;

    const reader = new FileReader();
    reader.onload = (event) => {
      uploadPreviewImg.src = event.target.result;
      dropzoneEmpty.classList.add("hidden");
      uploadPreviewWrapper.classList.remove("hidden");
      predictUploadBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  removeFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    uploadedFile = null;
    fileInput.value = "";
    uploadPreviewImg.src = "";
    uploadPreviewWrapper.classList.add("hidden");
    dropzoneEmpty.classList.remove("hidden");
    predictUploadBtn.disabled = true;
    hideError();
  });

  // Prediction Requests
  predictCanvasBtn.addEventListener("click", async () => {
    if (!hasStrokes) {
      showError("Please draw a digit, letter, or word on the canvas before predicting.");
      return;
    }
    const canvasDataUrl = canvas.toDataURL("image/png");
    await sendPredictionRequest({ image: canvasDataUrl, mode: currentMode });
  });

  predictUploadBtn.addEventListener("click", async () => {
    if (!uploadedFile) {
      showError("Please select or drop an image file first.");
      return;
    }
    const formData = new FormData();
    formData.append("file", uploadedFile);
    formData.append("mode", currentMode);
    await sendPredictionRequest(formData, true);
  });

  tryAgainBtn.addEventListener("click", () => {
    predictionContent.classList.add("hidden");
    emptyState.classList.remove("hidden");
    inferenceStatus.textContent = "Awaiting Input";
    inferenceStatus.className = "status-indicator-badge";
    hideError();
  });

  async function sendPredictionRequest(payload, isFormData = false) {
    hideError();
    setLoading(true);

    try {
      const options = { method: "POST" };
      if (isFormData) {
        options.body = payload;
      } else {
        options.headers = { "Content-Type": "application/json" };
        options.body = JSON.stringify(payload);
      }

      const response = await fetch("/api/predict", options);
      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(data.error || `Server responded with HTTP ${response.status}`);
      }

      renderPredictionResult(data);
      recordHistory(data);
    } catch (err) {
      console.error("[PREDICTION_ERROR]", err);
      showError(err.message || "Failed to recognize input. Please try again.");
      setLoading(false);
      predictionContent.classList.add("hidden");
      emptyState.classList.remove("hidden");
      inferenceStatus.textContent = "Error";
      inferenceStatus.className = "status-indicator-badge";
    }
  }

  function setLoading(loading) {
    if (loading) {
      emptyState.classList.add("hidden");
      predictionContent.classList.add("hidden");
      loadingState.classList.remove("hidden");
      inferenceStatus.textContent = "Analyzing...";
      inferenceStatus.className = "status-indicator-badge analyzing";
      predictCanvasBtn.disabled = true;
      predictUploadBtn.disabled = true;
    } else {
      loadingState.classList.add("hidden");
      predictCanvasBtn.disabled = false;
      if (uploadedFile) predictUploadBtn.disabled = false;
    }
  }

  function renderPredictionResult(data) {
    setLoading(false);
    emptyState.classList.add("hidden");
    predictionContent.classList.remove("hidden");

    inferenceStatus.textContent = "Completed";
    inferenceStatus.className = "status-indicator-badge success";

    const displayOutput = data.predicted_text !== undefined && data.predicted_text !== null
      ? String(data.predicted_text)
      : String(data.predicted_digit ?? "?");

    predictedDigitDisplay.textContent = displayOutput || "(empty)";
    predictedDigitDisplay.classList.toggle("text-mode", displayOutput.length > 1);

    resultBoxLabel.textContent = displayOutput.length > 1
      ? "PREDICTED WORD / TEXT"
      : (data.predicted_digit !== null && data.predicted_digit !== undefined ? "PREDICTED DIGIT" : "PREDICTED CHARACTER");

    confidenceDisplay.textContent = `${data.confidence}% Confidence`;
    engineTagDisplay.textContent = data.engine || "Neural Engine";

    const isOcrPreview = (data.engine || "").includes("TrOCR");
    previewImgFrame.classList.toggle("ocr-frame", isOcrPreview);
    previewBoxLabel.textContent = isOcrPreview ? "OCR NORMALIZED INPUT" : "PREPROCESSED TENSOR (28×28)";
    tensorNoteDisplay.textContent = isOcrPreview
      ? "Polarity Fixed • Cropped & Padded"
      : "Center-of-Mass • Aspect Normalized";

    if (data.preprocessed_image) {
      preprocessedImgDisplay.src = data.preprocessed_image;
    }

    // Segmented character breakdown (for multi-digit or numeric sequences)
    if (Array.isArray(data.segments) && data.segments.length > 0) {
      segmentsSection.classList.remove("hidden");
      segmentsCountLabel.textContent = `${data.segments.length} Chars`;
      segmentsStrip.innerHTML = "";
      data.segments.forEach((seg) => {
        const card = document.createElement("div");
        card.className = "segment-chip-card";
        card.innerHTML = `
          <img src="${seg.preprocessed_image}" alt="Character ${seg.char}">
          <span class="segment-char">${seg.char}</span>
          <span class="segment-conf">${seg.confidence}%</span>
        `;
        segmentsStrip.appendChild(card);
      });
    } else {
      segmentsSection.classList.add("hidden");
      segmentsStrip.innerHTML = "";
    }

    // Render 10-class Probability Bars when available
    if (data.probabilities) {
      probabilitiesSection.classList.remove("hidden");
      probBarsList.innerHTML = "";
      const probs = data.probabilities;

      for (let digit = 0; digit <= 9; digit++) {
        const probValue = probs[String(digit)] !== undefined ? Number(probs[String(digit)]) : 0;
        const isTopClass = data.predicted_digit !== null && digit === data.predicted_digit;

        const row = document.createElement("div");
        row.className = `prob-row ${isTopClass ? "top-class" : ""}`;
        row.innerHTML = `
          <span class="prob-digit">${digit}</span>
          <div class="prob-bar-container">
            <div class="prob-bar-fill" style="width: ${probValue}%"></div>
          </div>
          <span class="prob-pct">${probValue.toFixed(1)}%</span>
        `;
        probBarsList.appendChild(row);
      }
    } else {
      probabilitiesSection.classList.add("hidden");
      probBarsList.innerHTML = "";
    }
  }

  // Session History & CSV Export
  function recordHistory(data) {
    const output = data.predicted_text !== undefined && data.predicted_text !== null
      ? String(data.predicted_text)
      : String(data.predicted_digit ?? "");

    predictionHistory.unshift({
      output,
      confidence: data.confidence,
      mode: data.mode || currentMode,
      engine: data.engine || "Neural Engine",
      preview: data.preprocessed_image || "",
      time: new Date().toLocaleTimeString(),
    });
    if (predictionHistory.length > 12) predictionHistory.pop();
    renderHistory();
  }

  function renderHistory() {
    exportHistoryBtn.disabled = predictionHistory.length === 0;
    clearHistoryBtn.disabled = predictionHistory.length === 0;

    if (predictionHistory.length === 0) {
      historyList.innerHTML = '<p class="history-empty">No predictions recorded yet in this session.</p>';
      return;
    }

    historyList.innerHTML = "";
    predictionHistory.forEach((item) => {
      const el = document.createElement("div");
      el.className = "history-item";
      const img = document.createElement("img");
      img.className = "history-thumb";
      img.src = item.preview;
      img.alt = item.output;

      const meta = document.createElement("div");
      meta.className = "history-meta";

      const pred = document.createElement("span");
      pred.className = "history-pred";
      pred.textContent = `"${item.output}" (${item.confidence}%)`;

      const sub = document.createElement("span");
      sub.className = "history-sub";
      sub.textContent = `${item.mode.toUpperCase()} • ${item.time}`;

      meta.appendChild(pred);
      meta.appendChild(sub);
      el.appendChild(img);
      el.appendChild(meta);
      historyList.appendChild(el);
    });
  }

  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", () => {
      predictionHistory = [];
      renderHistory();
    });
  }

  if (exportHistoryBtn) {
    exportHistoryBtn.addEventListener("click", () => {
      if (predictionHistory.length === 0) return;
      const rows = [["Prediction", "Confidence (%)", "Mode", "Engine", "Time"]];
      predictionHistory.forEach((h) => {
        rows.push([
          `"${String(h.output).replace(/"/g, '""')}"`,
          h.confidence,
          h.mode,
          `"${String(h.engine).replace(/"/g, '""')}"`,
          `"${h.time}"`,
        ]);
      });
      const csvContent = rows.map((r) => r.join(",")).join("\n");
      const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "prediction_history.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    });
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorAlert.classList.remove("hidden");
  }

  function hideError() {
    errorAlert.classList.add("hidden");
  }

  async function fetchModelInfo() {
    try {
      const res = await fetch("/api/model-info");
      const data = await res.json();
      if (data && data.model_loaded === false) {
        modelStatusBadge.style.background = "#fef2f2";
        modelStatusBadge.style.borderColor = "#fecaca";
        modelStatusBadge.style.color = "#991b1b";
        modelStatusBadge.innerHTML = `<span class="status-dot" style="background: #ef4444;"></span><span class="status-text">Model Not Loaded</span>`;
      } else if (data && data.metrics && data.metrics.test_accuracy) {
        const acc = `${data.metrics.test_accuracy}%`;
        heroAccVal.textContent = acc;
        specAccuracy.textContent = `${acc} (Loss: ${data.metrics.test_loss})`;
        modelStatusBadge.innerHTML = `<span class="status-dot"></span><span class="status-text">Model Ready (${acc} Acc)</span>`;
      }
    } catch (e) {
      console.warn("Could not fetch dynamic model metrics:", e);
    }
  }

  fetchModelInfo();
});
