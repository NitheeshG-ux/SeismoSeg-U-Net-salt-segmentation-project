// SeismoSeg Frontend Application Logic
document.addEventListener("DOMContentLoaded", () => {
  // Elements
  const dropzone = document.getElementById("dropzone");
  const dropzoneTrigger = document.getElementById("dropzone-trigger");
  const fileInput = document.getElementById("file-input");
  const previewStrip = document.getElementById("file-preview-strip");
  const previewFilename = document.getElementById("preview-filename");
  const btnClearFile = document.getElementById("btn-clear-file");
  const btnPredict = document.getElementById("btn-predict");

  const threshSlider = document.getElementById("thresh-slider");
  const threshVal = document.getElementById("thresh-val");
  const opacitySlider = document.getElementById("opacity-slider");
  const opacityVal = document.getElementById("opacity-val");

  const sampleButtons = document.querySelectorAll(".sample-btn");

  const imgRaw = document.getElementById("img-raw");
  const imgMask = document.getElementById("img-mask");
  const imgHeatmap = document.getElementById("img-heatmap");
  const imgOverlay = document.getElementById("img-overlay");

  const rawPlaceholder = document.getElementById("raw-placeholder");
  const maskPlaceholder = document.getElementById("mask-placeholder");
  const heatPlaceholder = document.getElementById("heat-placeholder");
  const overPlaceholder = document.getElementById("over-placeholder");

  const verdictTitle = document.getElementById("verdict-title");
  const verdictDesc = document.getElementById("verdict-desc");
  const verdictIcon = document.getElementById("verdict-icon");
  const statCoverage = document.getElementById("stat-coverage");
  const statConf = document.getElementById("stat-conf");
  const statPixels = document.getElementById("stat-pixels");

  const reportTabs = document.querySelectorAll(".tab-btn");
  const reportImg = document.getElementById("report-img");

  let currentFile = null;
  let currentFileBase64 = null;
  let currentSampleId = null;
  let cachedSamples = {};

  // Initialize samples from backend
  fetchSamples();

  // 1. Slider Events
  threshSlider.addEventListener("input", (e) => {
    threshVal.textContent = parseFloat(e.target.value).toFixed(2);
    // If we have an active sample or file, auto re-run prediction on threshold change
    if (currentFile || currentSampleId) {
      runPrediction();
    }
  });

  opacitySlider.addEventListener("input", (e) => {
    opacityVal.textContent = `${e.target.value}%`;
    if (imgOverlay.classList.contains("loaded")) {
      imgOverlay.style.opacity = e.target.value / 100;
    }
  });

  // 2. Dropzone & File Input Events
  dropzoneTrigger.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSelectedFile(e.target.files[0]);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  btnClearFile.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFileInput();
  });

  function handleSelectedFile(file) {
    currentFile = file;
    currentSampleId = null;
    sampleButtons.forEach(btn => btn.classList.remove("active"));

    previewFilename.textContent = file.name;
    previewStrip.classList.remove("hidden");
    dropzoneTrigger.style.display = "none";

    // Show raw image preview & store base64
    const reader = new FileReader();
    reader.onload = (evt) => {
      currentFileBase64 = evt.target.result;
      showRawPreview(currentFileBase64);
      runPrediction();
    };
    reader.readAsDataURL(file);
  }

  function clearFileInput() {
    currentFile = null;
    currentFileBase64 = null;
    fileInput.value = "";
    previewStrip.classList.add("hidden");
    dropzoneTrigger.style.display = "block";
    resetViews();
  }

  // 3. Sample Buttons
  async function fetchSamples() {
    try {
      const res = await fetch("/api/samples");
      if (res.ok) {
        const data = await res.json();
        data.samples.forEach(s => {
          cachedSamples[s.category] = s;
        });
      }
    } catch (err) {
      console.warn("Could not pre-fetch samples:", err);
    }
  }

  sampleButtons.forEach(btn => {
    btn.addEventListener("click", () => {
      const type = btn.getAttribute("data-type");
      sampleButtons.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      if (cachedSamples[type]) {
        currentSampleId = cachedSamples[type].id;
        currentFile = null;
        previewStrip.classList.add("hidden");
        dropzoneTrigger.style.display = "block";

        showRawPreview(cachedSamples[type].image_b64);
        runPrediction();
      }
    });
  });

  // 4. Run Prediction
  btnPredict.addEventListener("click", () => {
    runPrediction();
  });

  async function runPrediction() {
    if (!currentFileBase64 && !currentSampleId) {
      const firstBtn = sampleButtons[0];
      if (firstBtn) {
        firstBtn.click();
        return;
      }
      alert("Please upload a seismic image or pick a geological sample first.");
      return;
    }

    btnPredict.disabled = true;
    btnPredict.innerHTML = "<span>⏳ Analyzing Seismic Waves...</span>";

    const threshold = parseFloat(threshSlider.value);
    const payload = {
      threshold: threshold
    };

    if (currentFileBase64) {
      payload.image_b64 = currentFileBase64;
    } else if (currentSampleId) {
      payload.sample_id = currentSampleId;
    }

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Prediction request failed.");
      }

      const result = await response.json();
      displayPredictionResults(result);
    } catch (err) {
      alert("Error running segmentation: " + err.message);
    } finally {
      btnPredict.disabled = false;
      btnPredict.innerHTML = "<span>⚡ Run SeismoSeg U-Net</span>";
    }
  }

  function showRawPreview(src) {
    imgRaw.src = src;
    imgRaw.classList.add("loaded");
    rawPlaceholder.style.display = "none";
  }

  function displayPredictionResults(res) {
    // 1. Raw image
    imgRaw.src = res.original_image;
    imgRaw.classList.add("loaded");
    rawPlaceholder.style.display = "none";

    // 2. Binary mask
    imgMask.src = res.binary_mask;
    imgMask.classList.add("loaded");
    maskPlaceholder.style.display = "none";

    // 3. Heatmap
    imgHeatmap.src = res.heatmap;
    imgHeatmap.classList.add("loaded");
    heatPlaceholder.style.display = "none";

    // 4. Overlay
    imgOverlay.src = res.overlay_image;
    imgOverlay.classList.add("loaded");
    overPlaceholder.style.display = "none";

    // Diagnostics
    verdictTitle.textContent = res.verdict;
    statCoverage.textContent = `${res.salt_percentage.toFixed(1)}%`;
    statConf.textContent = `${(res.mean_confidence * 100).toFixed(1)}%`;
    statPixels.textContent = `${res.salt_pixels.toLocaleString()} px`;

    if (res.salt_percentage < 0.5) {
      verdictIcon.textContent = "🛡️";
      verdictDesc.textContent = "No salt dome structure identified in this seismic profile.";
    } else if (res.salt_percentage < 25.0) {
      verdictIcon.textContent = "⚠️";
      verdictDesc.textContent = "Localized salt boundary contact detected at sediment interface.";
    } else {
      verdictIcon.textContent = "🚨";
      verdictDesc.textContent = "Major salt deposit geometry delineated by U-Net with high confidence.";
    }
  }

  function resetViews() {
    [imgRaw, imgMask, imgHeatmap, imgOverlay].forEach(img => {
      img.src = "";
      img.classList.remove("loaded");
    });
    [rawPlaceholder, maskPlaceholder, heatPlaceholder, overPlaceholder].forEach(p => {
      p.style.display = "block";
    });
    verdictTitle.textContent = "Awaiting Input";
    verdictDesc.textContent = "Select or upload a seismic image to run analysis.";
    verdictIcon.textContent = "🔍";
    statCoverage.textContent = "--%";
    statConf.textContent = "--";
    statPixels.textContent = "-- px";
  }

  // 5. Research Reports Tabs
  reportTabs.forEach(tab => {
    tab.addEventListener("click", () => {
      reportTabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      const reportName = tab.getAttribute("data-report");
      reportImg.src = `/api/reports/${reportName}`;
    });
  });

  // 6. View Switcher (Quad vs Focus)
  const viewBtns = document.querySelectorAll(".view-btn");
  const quadContainer = document.getElementById("quad-container");

  viewBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      viewBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const viewMode = btn.getAttribute("data-view");

      if (viewMode === "overlay") {
        document.querySelectorAll(".view-box").forEach((box, i) => {
          box.style.display = i === 3 ? "flex" : "none";
        });
        quadContainer.style.gridTemplateColumns = "1fr";
      } else {
        document.querySelectorAll(".view-box").forEach(box => {
          box.style.display = "flex";
        });
        quadContainer.style.gridTemplateColumns = "1fr 1fr";
      }
    });
  });
});
