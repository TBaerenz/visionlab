'use strict';

(() => {
  const MAX_CLASSES = 4;
  const MIN_CLASSES = 2;
  const MIN_SAMPLES_PER_CLASS = 5;
  const CAPTURE_HOLD_DELAY_MS = 220;
  const CAPTURE_INTERVAL_MS = 120;
  const PREDICTION_DELAY_MS = 150;
  const THUMB_SIZE = 64;

  const CONV_LAYER_NAME = 'module_apply_default/MobilenetV2/Conv_1/Relu6';
  const HEATMAP_GRID_SIZE = 7;

  const state = {
    baseModel: null,
    headModel: null,
    stream: null,
    facingMode: 'environment',
    isCameraReady: false,
    isTraining: false,
    previewState: 'idle', // 'idle' | 'running' | 'paused'
    isPresentationMode: false,
    showHeatmap: false,
    predictionTimerId: null,
    nextClassNumber: 3,
    trainedClasses: [],
    classes: [
      { id: 'class-1', name: 'Klasse 1', samples: [] },
      { id: 'class-2', name: 'Klasse 2', samples: [] }
    ]
  };

  // DOM-Referenzen
  const webcamEl = document.getElementById('webcam');
  const heatmapOverlayEl = document.getElementById('heatmap-overlay');
  const heatmapLegendEl = document.getElementById('heatmap-legend');
  const heatmapLegendTextEl = document.getElementById('heatmap-legend-text');
  const toggleHeatmapBtn = document.getElementById('toggle-heatmap-btn');
  const switchCameraBtn = document.getElementById('switch-camera-btn');
  const cameraModeLabel = document.getElementById('camera-mode-label');
  const cameraErrorBox = document.getElementById('camera-error');
  const cameraErrorMessage = document.getElementById('camera-error-message');
  const retryCameraBtn = document.getElementById('retry-camera-btn');

  const modelStatusBanner = document.getElementById('model-status-banner');
  const modelStatusText = document.getElementById('model-status-text');

  const classesListEl = document.getElementById('classes-list');
  const addClassBtn = document.getElementById('add-class-btn');

  const trainHintEl = document.getElementById('train-hint');
  const trainBtn = document.getElementById('train-btn');
  const trainingProgressEl = document.getElementById('training-progress');
  const epochTextEl = document.getElementById('epoch-text');
  const metricsTextEl = document.getElementById('metrics-text');
  const trainProgressBar = document.getElementById('train-progress-bar');

  const epochsInput = document.getElementById('epochs-input');
  const lrInput = document.getElementById('lr-input');
  const batchSizeInput = document.getElementById('batch-size-input');

  const togglePreviewBtn = document.getElementById('toggle-preview-btn');
  const previewEmptyEl = document.getElementById('preview-empty');
  const previewPausedHint = document.getElementById('preview-paused-hint');
  const predictionsListEl = document.getElementById('predictions-list');
  const resetExperimentBtn = document.getElementById('reset-experiment-btn');

  const presentationBtn = document.getElementById('presentation-btn');
  const privacyBtn = document.getElementById('privacy-btn');
  const privacyModal = document.getElementById('privacy-modal');
  const privacyCloseBtn = document.getElementById('privacy-close-btn');
  const privacyCloseIcon = document.getElementById('privacy-close-icon');

  function yieldToBrowser() {
    return new Promise((resolve) => window.setTimeout(resolve, 0));
  }

  // Wiederverwendbares 64x64 Canvas nur für UI-Thumbnails
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = THUMB_SIZE;
  thumbCanvas.height = THUMB_SIZE;
  const thumbCtx = thumbCanvas.getContext('2d', { alpha: false });

  // Wiederverwendbare Canvases für die 7x7 Grad-CAM Fokus-Karte
  const heatmapOverlayCtx = heatmapOverlayEl.getContext('2d');
  const heatmapSmallCanvas = document.createElement('canvas');
  heatmapSmallCanvas.width = HEATMAP_GRID_SIZE;
  heatmapSmallCanvas.height = HEATMAP_GRID_SIZE;
  const heatmapSmallCtx = heatmapSmallCanvas.getContext('2d');
  const heatmapImageData = heatmapSmallCtx.createImageData(HEATMAP_GRID_SIZE, HEATMAP_GRID_SIZE);

  // Aktiver Zustand für Serienaufnahme (Pointer Events)
  let activeHoldTimeout = null;
  let activeHoldInterval = null;
  let activeCaptureButton = null;

  function stopBurstCapture() {
    if (activeHoldTimeout !== null) {
      window.clearTimeout(activeHoldTimeout);
      activeHoldTimeout = null;
    }
    if (activeHoldInterval !== null) {
      window.clearInterval(activeHoldInterval);
      activeHoldInterval = null;
    }
    if (activeCaptureButton) {
      activeCaptureButton.classList.remove('is-capturing');
      activeCaptureButton = null;
    }
  }

  function stopCameraStream() {
    if (state.stream) {
      state.stream.getTracks().forEach((track) => track.stop());
      state.stream = null;
    }
    webcamEl.srcObject = null;
    state.isCameraReady = false;
  }

  function showCameraError(message) {
    cameraErrorMessage.textContent = message;
    cameraErrorBox.classList.remove('is-hidden');
  }

  function hideCameraError() {
    cameraErrorMessage.textContent = '';
    cameraErrorBox.classList.add('is-hidden');
  }

  function updateCameraMirror() {
    if (state.facingMode === 'user') {
      webcamEl.classList.add('is-mirrored');
      heatmapOverlayEl.classList.add('is-mirrored');
      cameraModeLabel.textContent = 'Aktive Kamera: Frontkamera';
    } else {
      webcamEl.classList.remove('is-mirrored');
      heatmapOverlayEl.classList.remove('is-mirrored');
      cameraModeLabel.textContent = 'Aktive Kamera: Rückkamera';
    }
  }

  function clearHeatmapCanvas() {
    if (heatmapOverlayCtx && heatmapOverlayEl.width > 0 && heatmapOverlayEl.height > 0) {
      heatmapOverlayCtx.clearRect(0, 0, heatmapOverlayEl.width, heatmapOverlayEl.height);
    }
    heatmapOverlayEl.classList.add('is-hidden');
  }

  function clearHeatmapOverlay() {
    clearHeatmapCanvas();
    heatmapLegendEl.classList.add('is-hidden');
  }

  function updateHeatmapToggleUI() {
    toggleHeatmapBtn.setAttribute('aria-pressed', String(state.showHeatmap));
    toggleHeatmapBtn.classList.toggle('btn-toggle-active', state.showHeatmap);
    toggleHeatmapBtn.textContent = state.showHeatmap ? 'Grad-CAM: An' : 'Grad-CAM: Aus';

    if (!state.showHeatmap || state.isPresentationMode) {
      clearHeatmapOverlay();
      return;
    }

    heatmapLegendEl.classList.remove('is-hidden');
    if (state.previewState !== 'running') {
      clearHeatmapCanvas();
      heatmapLegendTextEl.textContent =
        'Grad-CAM ist aktiv – starte in Schritt 3 die Live-Vorschau, um die Überblendung auf dem Kamerabild zu sehen.';
    }
  }

  function heatmapColorForValue(t) {
    // Transparent bei sehr niedriger Relevanz, dann Blau -> Grün -> Gelb -> Orange -> Rot
    if (t <= 0.16) {
      return [0, 0, 0, 0];
    }
    const n = Math.min(1, (t - 0.16) / 0.84);
    let r = 0;
    let g = 0;
    let b = 0;
    if (n < 0.35) {
      const u = n / 0.35;
      r = Math.round(14 + u * (34 - 14));
      g = Math.round(165 + u * (197 - 165));
      b = Math.round(233 + u * (94 - 233));
    } else if (n < 0.7) {
      const u = (n - 0.35) / 0.35;
      r = Math.round(34 + u * (250 - 34));
      g = Math.round(197 + u * (204 - 197));
      b = Math.round(94 + u * (21 - 94));
    } else {
      const u = (n - 0.7) / 0.3;
      r = Math.round(250 + u * (239 - 250));
      g = Math.round(204 + u * (68 - 204));
      b = Math.round(21 + u * (68 - 21));
    }
    const alpha = Math.round((0.28 + 0.44 * n) * 255);
    return [r, g, b, alpha];
  }

  function renderHeatmapOverlay(camValues, className, confidencePct) {
    if (
      !heatmapOverlayCtx ||
      !heatmapSmallCtx ||
      state.isPresentationMode ||
      !state.showHeatmap ||
      state.previewState !== 'running'
    ) {
      clearHeatmapOverlay();
      return;
    }

    let minVal = Infinity;
    let maxVal = -Infinity;
    for (let i = 0; i < camValues.length; i++) {
      const v = camValues[i];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }

    const range = maxVal - minVal;
    const pixels = heatmapImageData.data;

    if (range < 1e-5 || maxVal < 1e-5) {
      pixels.fill(0);
    } else {
      for (let i = 0; i < camValues.length; i++) {
        const normalized = Math.pow(Math.max(0, (camValues[i] - minVal) / range), 0.9);
        const [r, g, b, a] = heatmapColorForValue(normalized);
        const offset = i * 4;
        pixels[offset] = r;
        pixels[offset + 1] = g;
        pixels[offset + 2] = b;
        pixels[offset + 3] = a;
      }
    }

    heatmapSmallCtx.putImageData(heatmapImageData, 0, 0);

    const vw = webcamEl.videoWidth || 4;
    const vh = webcamEl.videoHeight || 3;
    const maxDim = 168;
    const targetW = vw >= vh ? maxDim : Math.max(1, Math.round((maxDim * vw) / vh));
    const targetH = vh > vw ? maxDim : Math.max(1, Math.round((maxDim * vh) / vw));

    if (heatmapOverlayEl.width !== targetW || heatmapOverlayEl.height !== targetH) {
      heatmapOverlayEl.width = targetW;
      heatmapOverlayEl.height = targetH;
    }

    heatmapOverlayCtx.clearRect(0, 0, targetW, targetH);
    heatmapOverlayCtx.imageSmoothingEnabled = true;
    heatmapOverlayCtx.imageSmoothingQuality = 'high';
    heatmapOverlayCtx.drawImage(heatmapSmallCanvas, 0, 0, targetW, targetH);

    heatmapOverlayEl.classList.remove('is-hidden');
    heatmapLegendEl.classList.remove('is-hidden');
    if (className) {
      heatmapLegendTextEl.textContent =
        `Markierte Bereiche sprechen für „${className}“ (${confidencePct} %) gegenüber den anderen Klassen.`;
    }
  }

  async function startCamera() {
    stopBurstCapture();
    stopCameraStream();
    hideCameraError();
    updateCameraMirror();

    const isLocalhost =
      window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1';

    if (!window.isSecureContext && !isLocalhost) {
      showCameraError(
        'Für den Kamerazugriff wird eine sichere HTTPS-Verbindung benötigt. Bitte öffne VisionLab über https://.'
      );
      renderAllCaptureButtonsState();
      return;
    }

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      showCameraError(
        'Dieser Browser unterstützt keinen Kamerazugriff über getUserMedia. Bitte nutze Safari auf dem iPad oder einen aktuellen Browser.'
      );
      renderAllCaptureButtonsState();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: state.facingMode },
          width: { ideal: 640 },
          height: { ideal: 480 }
        }
      });

      state.stream = stream;
      webcamEl.srcObject = stream;
      await webcamEl.play();
      state.isCameraReady = true;
      renderAllCaptureButtonsState();
      scheduleNextPrediction();
    } catch (err) {
      let msg = 'Die Kamera konnte nicht gestartet werden.';
      if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {
        msg =
          'Der Kamerazugriff wurde verweigert. Bitte erlaube die Kamera in den Safari-Website-Einstellungen und tippe auf „Erneut versuchen“.';
      } else if (err && (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError')) {
        msg = 'Es wurde keine Kamera gefunden.';
      } else if (err && (err.name === 'NotReadableError' || err.name === 'TrackStartError')) {
        msg = 'Die Kamera wird bereits von einer anderen App verwendet.';
      }
      showCameraError(msg);
      renderAllCaptureButtonsState();
    }
  }

  async function loadBaseModel() {
    if (typeof window.tf === 'undefined' || typeof window.mobilenet === 'undefined') {
      modelStatusBanner.classList.add('is-error');
      modelStatusText.textContent =
        'Lokale KI-Bibliotheken (./vendor/tf.min.js / ./vendor/mobilenet.min.js) wurden nicht gefunden.';
      return;
    }

    try {
      await yieldToBrowser();
      await window.tf.ready();
      await yieldToBrowser();

      state.baseModel = await window.mobilenet.load({
        version: 2,
        alpha: 0.5,
        modelUrl: './models/mobilenet/model.json',
        inputRange: [0, 1]
      });

      modelStatusText.textContent = 'KI-Basismodell geladen – bereite Grafik-Beschleunigung vor…';
      await yieldToBrowser();

      // Kurzes Shader-Warmup in tf.tidy(), damit WebGL beim ersten Bild sofort reagiert
      window.tf.tidy(() => {
        const dummy = window.tf.zeros([224, 224, 3], 'int32');
        return state.baseModel.infer(dummy, true);
      }).dispose();

      await yieldToBrowser();
      modelStatusBanner.classList.add('is-hidden');
      renderAllCaptureButtonsState();
      updateTrainingReadiness();
    } catch (err) {
      console.error('Fehler beim Laden des lokalen MobileNet-Modells:', err);
      modelStatusBanner.classList.add('is-error');
      modelStatusText.textContent =
        'Fehler beim Laden des lokalen KI-Basismodells (./models/mobilenet/model.json).';
    }
  }

  function createThumbnailDataUrl() {
    const vw = webcamEl.videoWidth;
    const vh = webcamEl.videoHeight;
    if (!vw || !vh || !thumbCtx) {
      return '';
    }

    const side = Math.min(vw, vh);
    const sx = (vw - side) / 2;
    const sy = (vh - side) / 2;

    thumbCtx.save();
    if (state.facingMode === 'user') {
      thumbCtx.translate(THUMB_SIZE, 0);
      thumbCtx.scale(-1, 1);
    }
    thumbCtx.drawImage(webcamEl, sx, sy, side, side, 0, 0, THUMB_SIZE, THUMB_SIZE);
    thumbCtx.restore();

    return thumbCanvas.toDataURL('image/jpeg', 0.7);
  }

  function captureSample(classId) {
    if (!state.baseModel || !state.isCameraReady || state.isTraining) {
      return;
    }
    if (webcamEl.readyState < 2 || webcamEl.videoWidth === 0 || webcamEl.videoHeight === 0) {
      return;
    }

    const targetClass = state.classes.find((c) => c.id === classId);
    if (!targetClass) {
      return;
    }

    const embedding = window.tf.tidy(() => {
      const featureBatch = state.baseModel.infer(webcamEl, true);
      return featureBatch.squeeze([0]);
    });

    const thumbUrl = createThumbnailDataUrl();
    targetClass.samples.push({ embedding, thumbUrl });

    updateClassCardUI(targetClass);
    updateTrainingReadiness();
  }

  function disposeClassSamples(cls) {
    cls.samples.forEach((sample) => {
      if (sample.embedding && !sample.embedding.isDisposed) {
        sample.embedding.dispose();
      }
    });
    cls.samples = [];
  }

  function clearClassSamples(classId) {
    if (state.isTraining) return;
    const targetClass = state.classes.find((c) => c.id === classId);
    if (!targetClass) return;
    disposeClassSamples(targetClass);
    updateClassCardUI(targetClass);
    updateTrainingReadiness();
  }

  function deleteSample(classId, targetSample) {
    if (state.isTraining) return;
    const targetClass = state.classes.find((c) => c.id === classId);
    if (!targetClass) return;
    const idx = targetClass.samples.indexOf(targetSample);
    if (idx === -1) return;

    if (targetSample.embedding && !targetSample.embedding.isDisposed) {
      targetSample.embedding.dispose();
    }
    targetClass.samples.splice(idx, 1);
    updateClassCardUI(targetClass);
    updateTrainingReadiness();
  }

  function deleteClass(classId) {
    if (state.classes.length <= MIN_CLASSES || state.isTraining) return;
    const idx = state.classes.findIndex((c) => c.id === classId);
    if (idx === -1) return;

    disposeClassSamples(state.classes[idx]);
    state.classes.splice(idx, 1);
    renderClassesList();
    updateTrainingReadiness();
  }

  function addClass() {
    if (state.classes.length >= MAX_CLASSES || state.isTraining) return;
    const num = state.nextClassNumber++;
    state.classes.push({
      id: `class-${Date.now()}-${num}`,
      name: `Klasse ${num}`,
      samples: []
    });
    renderClassesList();
    updateTrainingReadiness();
  }

  function updateClassCardUI(cls) {
    const card = classesListEl.querySelector(`[data-class-id="${cls.id}"]`);
    if (!card) return;

    const countEl = card.querySelector('.class-count');
    const clearBtn = card.querySelector('.btn-clear-class');
    const thumbGrid = card.querySelector('.thumb-grid');

    const count = cls.samples.length;
    countEl.textContent = count === 1 ? '1 Bild' : `${count} Bilder`;
    clearBtn.disabled = count === 0 || state.isTraining;

    thumbGrid.textContent = '';
    if (count === 0) {
      const emptyNote = document.createElement('span');
      emptyNote.className = 'thumb-empty';
      emptyNote.textContent = 'Noch keine Bilder aufgenommen.';
      thumbGrid.appendChild(emptyNote);
    } else {
      cls.samples.forEach((sample, idx) => {
        if (!sample.thumbUrl) return;
        const thumbItem = document.createElement('div');
        thumbItem.className = 'thumb-item';

        const img = document.createElement('img');
        img.className = 'thumb-img';
        img.src = sample.thumbUrl;
        img.alt = `${cls.name} Bild ${idx + 1}`;

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'thumb-delete-btn';
        delBtn.disabled = state.isTraining;
        delBtn.setAttribute('aria-label', `${cls.name} Bild ${idx + 1} löschen`);
        delBtn.addEventListener('click', () => deleteSample(cls.id, sample));

        const delBadge = document.createElement('span');
        delBadge.className = 'thumb-delete-badge';
        delBadge.setAttribute('aria-hidden', 'true');
        delBadge.textContent = '×';

        delBtn.appendChild(delBadge);
        thumbItem.appendChild(img);
        thumbItem.appendChild(delBtn);
        thumbGrid.appendChild(thumbItem);
      });
      thumbGrid.scrollLeft = thumbGrid.scrollWidth;
    }
  }

  function renderAllCaptureButtonsState() {
    const canCapture = Boolean(state.baseModel && state.isCameraReady && !state.isTraining);
    const captureBtns = classesListEl.querySelectorAll('.btn-capture');
    captureBtns.forEach((btn) => {
      btn.disabled = !canCapture;
    });
    const clearBtns = classesListEl.querySelectorAll('.btn-clear-class');
    clearBtns.forEach((btn) => {
      const classId = btn.dataset.classId;
      const cls = state.classes.find((c) => c.id === classId);
      btn.disabled = !cls || cls.samples.length === 0 || state.isTraining;
    });
    const deleteBtns = classesListEl.querySelectorAll('.btn-delete-class');
    deleteBtns.forEach((btn) => {
      btn.disabled = state.classes.length <= MIN_CLASSES || state.isTraining;
    });
    const thumbDeleteBtns = classesListEl.querySelectorAll('.thumb-delete-btn');
    thumbDeleteBtns.forEach((btn) => {
      btn.disabled = state.isTraining;
    });
    addClassBtn.disabled = state.classes.length >= MAX_CLASSES || state.isTraining;
  }

  function renderClassesList() {
    stopBurstCapture();
    classesListEl.textContent = '';

    state.classes.forEach((cls) => {
      const item = document.createElement('div');
      item.className = 'class-item';
      item.dataset.classId = cls.id;

      const topRow = document.createElement('div');
      topRow.className = 'class-item-top';

      const nameInput = document.createElement('input');
      nameInput.type = 'text';
      nameInput.className = 'class-name-input';
      nameInput.value = cls.name;
      nameInput.maxLength = 32;
      nameInput.setAttribute('aria-label', `Name für ${cls.name}`);
      nameInput.addEventListener('input', (e) => {
        const cleaned = e.target.value.trim();
        cls.name = cleaned || 'Unbenannte Klasse';
        // Synchronisiere ggf. Live-Vorschau-Namen
        const trainedMatch = state.trainedClasses.find((tc) => tc.id === cls.id);
        if (trainedMatch) {
          trainedMatch.name = cls.name;
          renderPredictionsSkeleton();
        }
      });

      const countSpan = document.createElement('span');
      countSpan.className = 'class-count tabular';

      const actionsDiv = document.createElement('div');
      actionsDiv.className = 'class-item-actions';

      const clearBtn = document.createElement('button');
      clearBtn.type = 'button';
      clearBtn.className = 'btn btn-secondary btn-clear-class';
      clearBtn.dataset.classId = cls.id;
      clearBtn.textContent = 'Leeren';
      clearBtn.addEventListener('click', () => clearClassSamples(cls.id));

      const deleteBtn = document.createElement('button');
      deleteBtn.type = 'button';
      deleteBtn.className = 'btn btn-subtle-danger btn-delete-class';
      deleteBtn.textContent = 'Löschen';
      deleteBtn.disabled = state.classes.length <= MIN_CLASSES || state.isTraining;
      deleteBtn.addEventListener('click', () => deleteClass(cls.id));

      actionsDiv.appendChild(clearBtn);
      if (state.classes.length > MIN_CLASSES) {
        actionsDiv.appendChild(deleteBtn);
      }

      topRow.appendChild(nameInput);
      topRow.appendChild(countSpan);
      topRow.appendChild(actionsDiv);

      const thumbGrid = document.createElement('div');
      thumbGrid.className = 'thumb-grid';

      const captureBtn = document.createElement('button');
      captureBtn.type = 'button';
      captureBtn.className = 'btn btn-capture';
      captureBtn.textContent = 'Aufnehmen (gedrückt halten)';

      captureBtn.addEventListener('contextmenu', (e) => e.preventDefault());

      captureBtn.addEventListener('pointerdown', (e) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        if (captureBtn.disabled) return;
        e.preventDefault();

        stopBurstCapture();
        activeCaptureButton = captureBtn;
        captureBtn.classList.add('is-capturing');

        captureSample(cls.id);

        activeHoldTimeout = window.setTimeout(() => {
          activeHoldInterval = window.setInterval(() => {
            captureSample(cls.id);
          }, CAPTURE_INTERVAL_MS);
        }, CAPTURE_HOLD_DELAY_MS);
      });

      captureBtn.addEventListener('pointerup', stopBurstCapture);
      captureBtn.addEventListener('pointerleave', stopBurstCapture);
      captureBtn.addEventListener('pointercancel', stopBurstCapture);
      captureBtn.addEventListener('lostpointercapture', stopBurstCapture);

      captureBtn.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          captureSample(cls.id);
        }
      });

      item.appendChild(topRow);
      item.appendChild(thumbGrid);
      item.appendChild(captureBtn);
      classesListEl.appendChild(item);

      updateClassCardUI(cls);
    });

    renderAllCaptureButtonsState();
  }

  function updateTrainingReadiness() {
    if (state.isTraining) {
      trainBtn.disabled = true;
      return;
    }

    const readyClasses = state.classes.filter((c) => c.samples.length >= MIN_SAMPLES_PER_CLASS);
    const partialClasses = state.classes.filter(
      (c) => c.samples.length > 0 && c.samples.length < MIN_SAMPLES_PER_CLASS
    );

    if (!state.baseModel) {
      trainBtn.disabled = true;
      trainHintEl.textContent = 'Warte, bis das lokale KI-Basismodell geladen ist…';
      return;
    }

    if (readyClasses.length < 2) {
      trainBtn.disabled = true;
      trainHintEl.textContent = `Mindestens 2 Klassen mit je ${MIN_SAMPLES_PER_CLASS} Bildern nötig.`;
      return;
    }

    if (partialClasses.length > 0) {
      trainBtn.disabled = true;
      trainHintEl.textContent = `Die Klasse „${partialClasses[0].name}“ benötigt mindestens ${MIN_SAMPLES_PER_CLASS} Bilder (oder leere sie).`;
      return;
    }

    trainBtn.disabled = false;
    const totalImages = readyClasses.reduce((sum, c) => sum + c.samples.length, 0);
    trainHintEl.textContent = `Bereit: ${readyClasses.length} Klassen mit insgesamt ${totalImages} Bildern.`;
  }

  function stopPredictionLoop() {
    if (state.predictionTimerId !== null) {
      window.clearTimeout(state.predictionTimerId);
      state.predictionTimerId = null;
    }
  }

  function scheduleNextPrediction() {
    stopPredictionLoop();
    if (
      !state.headModel ||
      !state.baseModel ||
      state.previewState !== 'running' ||
      state.isTraining ||
      !state.isCameraReady
    ) {
      return;
    }
    state.predictionTimerId = window.setTimeout(runPredictionStep, PREDICTION_DELAY_MS);
  }

  async function runPredictionStep() {
    if (
      !state.headModel ||
      !state.baseModel ||
      state.previewState !== 'running' ||
      state.isTraining ||
      !state.isCameraReady
    ) {
      clearHeatmapOverlay();
      return;
    }
    if (webcamEl.readyState < 2 || webcamEl.videoWidth === 0 || webcamEl.videoHeight === 0) {
      scheduleNextPrediction();
      return;
    }

    const wantHeatmap = state.showHeatmap && !state.isPresentationMode;

    if (!wantHeatmap || !state.baseModel.model || typeof state.baseModel.model.execute !== 'function') {
      clearHeatmapOverlay();
      const probsTensor = window.tf.tidy(() => {
        const embedding = state.baseModel.infer(webcamEl, true);
        return state.headModel.predict(embedding);
      });

      try {
        const probs = await probsTensor.data();
        updatePredictionBars(probs);
      } finally {
        probsTensor.dispose();
      }
    } else {
      let stepTensors = null;
      try {
        // Ein einziger Vorwärtsdurchlauf liefert sowohl die 7x7-Merkmalskarte als auch die Klassifikation
        stepTensors = window.tf.tidy(() => {
          const rawImg = window.tf.browser.fromPixels(webcamEl);
          const normConst = state.baseModel.normalizationConstant;
          const inputMin = state.baseModel.inputMin;
          let img = window.tf.add(
            window.tf.mul(window.tf.cast(rawImg, 'float32'), normConst),
            inputMin
          );
          if (rawImg.shape[0] !== 224 || rawImg.shape[1] !== 224) {
            img = window.tf.image.resizeBilinear(img, [224, 224], true);
          }
          const batched = window.tf.reshape(img, [-1, 224, 224, 3]);
          const convMapBatch = state.baseModel.model.execute(batched, CONV_LAYER_NAME);
          const embedding = window.tf.mean(convMapBatch, [1, 2]);
          const probs = state.headModel.predict(embedding);

          const layer0Weights = state.headModel.layers[0].getWeights();
          const w1 = layer0Weights[0];
          const b1 = layer0Weights[1];
          const hiddenPre = window.tf.add(window.tf.matMul(embedding, w1), b1);
          const activeMask = window.tf.cast(window.tf.greater(hiddenPre, 0), 'float32');

          return { probs, convMapBatch, activeMask };
        });

        const probs = await stepTensors.probs.data();
        updatePredictionBars(probs);

        let bestIdx = 0;
        let bestVal = -1;
        for (let i = 0; i < probs.length; i++) {
          if (probs[i] > bestVal) {
            bestVal = probs[i];
            bestIdx = i;
          }
        }

        // Grad-CAM für den Unterschied zwischen der erkannten Klasse und den übrigen Klassen
        const camTensor = window.tf.tidy(() => {
          const w1 = state.headModel.layers[0].getWeights()[0]; // [1280, 64]
          const w2 = state.headModel.layers[1].getWeights()[0]; // [64, C]
          const colK = w2.slice([0, bestIdx], [-1, 1]).squeeze([1]); // [64]
          const meanAll = w2.mean(1); // [64]
          const contrastW2 = colK.sub(meanAll); // [64]
          const dh = contrastW2.mul(stepTensors.activeMask.squeeze([0])); // [64]
          const channelWeights = window.tf.matMul(w1, dh.reshape([-1, 1])).reshape([-1, 1]); // [1280, 1]

          const convShape = stepTensors.convMapBatch.shape; // [1, H, W, C]
          const h = convShape[1];
          const w = convShape[2];
          const c = convShape[3];
          const flatMap = stepTensors.convMapBatch.reshape([h * w, c]);
          return window.tf.relu(window.tf.matMul(flatMap, channelWeights)).reshape([h, w]);
        });

        let camValues;
        try {
          camValues = await camTensor.data();
        } finally {
          camTensor.dispose();
        }

        const bestClass = state.trainedClasses[bestIdx];
        renderHeatmapOverlay(
          camValues,
          bestClass ? bestClass.name : '',
          Math.round(Math.max(0, bestVal) * 100)
        );
      } catch (err) {
        console.warn('Fokus-Karte konnte nicht berechnet werden:', err);
        clearHeatmapOverlay();
      } finally {
        if (stepTensors) {
          stepTensors.probs.dispose();
          stepTensors.convMapBatch.dispose();
          stepTensors.activeMask.dispose();
        }
      }
    }

    if (
      state.headModel &&
      state.previewState === 'running' &&
      !state.isTraining &&
      state.isCameraReady
    ) {
      scheduleNextPrediction();
    }
  }

  function updatePreviewButtonUI() {
    if (!state.headModel || state.trainedClasses.length === 0) {
      togglePreviewBtn.disabled = true;
      togglePreviewBtn.textContent = 'Live-Vorschau starten';
      togglePreviewBtn.classList.remove('btn-secondary');
      togglePreviewBtn.classList.add('btn-primary');
      previewPausedHint.classList.add('is-hidden');
      return;
    }

    togglePreviewBtn.disabled = state.isTraining;

    if (state.previewState === 'idle') {
      togglePreviewBtn.textContent = 'Live-Vorschau starten';
      togglePreviewBtn.classList.remove('btn-secondary');
      togglePreviewBtn.classList.add('btn-primary');
      previewPausedHint.textContent =
        'Modell trainiert – tippe auf „Live-Vorschau starten“, um die Erkennung zu testen.';
      previewPausedHint.classList.remove('is-hidden');
    } else if (state.previewState === 'running') {
      togglePreviewBtn.textContent = 'Live-Vorschau pausieren';
      togglePreviewBtn.classList.remove('btn-primary');
      togglePreviewBtn.classList.add('btn-secondary');
      previewPausedHint.classList.add('is-hidden');
    } else {
      togglePreviewBtn.textContent = 'Live-Vorschau fortsetzen';
      togglePreviewBtn.classList.remove('btn-secondary');
      togglePreviewBtn.classList.add('btn-primary');
      previewPausedHint.textContent =
        'Live-Vorschau pausiert – tippe auf „Live-Vorschau fortsetzen“, um weiter zu testen.';
      previewPausedHint.classList.remove('is-hidden');
    }
  }

  function renderPredictionsSkeleton() {
    predictionsListEl.textContent = '';
    if (!state.headModel || state.trainedClasses.length === 0) {
      predictionsListEl.classList.add('is-hidden');
      previewEmptyEl.classList.remove('is-hidden');
      updatePreviewButtonUI();
      return;
    }

    previewEmptyEl.classList.add('is-hidden');
    predictionsListEl.classList.remove('is-hidden');
    updatePreviewButtonUI();

    state.trainedClasses.forEach((cls, idx) => {
      const row = document.createElement('div');
      row.className = 'prediction-row';
      row.dataset.index = String(idx);

      const header = document.createElement('div');
      header.className = 'prediction-row-header';

      const labelGroup = document.createElement('div');
      labelGroup.className = 'prediction-label-group';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'prediction-class-name';
      nameSpan.textContent = cls.name;

      const winnerTag = document.createElement('span');
      winnerTag.className = 'prediction-winner-tag is-hidden';
      winnerTag.textContent = 'Erkannt';

      labelGroup.appendChild(nameSpan);
      labelGroup.appendChild(winnerTag);

      const pctSpan = document.createElement('span');
      pctSpan.className = 'prediction-pct tabular';
      pctSpan.textContent = '0 %';

      header.appendChild(labelGroup);
      header.appendChild(pctSpan);

      const progress = document.createElement('progress');
      progress.className = 'prediction-bar';
      progress.max = 100;
      progress.value = 0;

      row.appendChild(header);
      row.appendChild(progress);
      predictionsListEl.appendChild(row);
    });
  }

  function updatePredictionBars(probs) {
    let bestIdx = 0;
    let bestVal = -1;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] > bestVal) {
        bestVal = probs[i];
        bestIdx = i;
      }
    }

    const rows = predictionsListEl.querySelectorAll('.prediction-row');
    rows.forEach((row, idx) => {
      const prob = probs[idx] ?? 0;
      const pct = Math.round(prob * 100);
      const isWinner = idx === bestIdx && pct > 0;

      row.classList.toggle('is-winner', isWinner);
      const winnerTag = row.querySelector('.prediction-winner-tag');
      const pctSpan = row.querySelector('.prediction-pct');
      const progress = row.querySelector('.prediction-bar');

      winnerTag.classList.toggle('is-hidden', !isWinner);
      pctSpan.textContent = `${pct} %`;
      progress.value = pct;
    });
  }

  async function trainModel() {
    if (!state.baseModel || state.isTraining) return;

    const activeClasses = state.classes.filter((c) => c.samples.length >= MIN_SAMPLES_PER_CLASS);
    if (activeClasses.length < 2) return;

    stopBurstCapture();
    stopPredictionLoop();
    clearHeatmapOverlay();

    const epochs = Math.min(100, Math.max(5, Number.parseInt(epochsInput.value, 10) || 25));
    const learningRate = Number.parseFloat(lrInput.value) || 0.001;
    const requestedBatchSize = Number.parseInt(batchSizeInput.value, 10) || 16;
    epochsInput.value = String(epochs);

    state.isTraining = true;
    state.previewState = 'idle';
    if (state.headModel) {
      state.headModel.dispose();
      state.headModel = null;
    }
    state.trainedClasses = [];

    // Sofortige Rückmeldung im UI, bevor TensorFlow-Training startet
    trainBtn.disabled = true;
    trainBtn.textContent = 'Training läuft…';
    trainHintEl.textContent = 'Training läuft… Das Modell lernt gerade deine Klassen.';
    trainHintEl.classList.add('is-running');
    trainingProgressEl.classList.remove('is-hidden');
    trainProgressBar.value = 0;
    epochTextEl.textContent = `Epoche 0 von ${epochs}`;
    metricsTextEl.textContent = 'Training wird vorbereitet…';
    renderAllCaptureButtonsState();
    renderPredictionsSkeleton();

    await yieldToBrowser();

    state.trainedClasses = activeClasses.map((c) => ({ id: c.id, name: c.name }));

    const { xs, ys } = window.tf.tidy(() => {
      const featureList = [];
      const labelIndices = [];
      activeClasses.forEach((cls, classIndex) => {
        cls.samples.forEach((sample) => {
          featureList.push(sample.embedding);
          labelIndices.push(classIndex);
        });
      });

      const stackedXs = window.tf.stack(featureList);
      const labelTensor = window.tf.tensor1d(labelIndices, 'int32');
      const oneHotYs = window.tf.oneHot(labelTensor, activeClasses.length);
      return { xs: stackedXs, ys: oneHotYs };
    });

    let trainingSucceeded = false;
    let trainingFailed = false;

    try {
      const embeddingSize = xs.shape[1];
      const batchSize = Math.min(requestedBatchSize, xs.shape[0]);

      const head = window.tf.sequential();
      head.add(
        window.tf.layers.dense({
          inputShape: [embeddingSize],
          units: 64,
          activation: 'relu',
          kernelInitializer: 'varianceScaling',
          useBias: true
        })
      );
      head.add(
        window.tf.layers.dense({
          units: activeClasses.length,
          activation: 'softmax',
          kernelInitializer: 'varianceScaling',
          useBias: false
        })
      );

      head.compile({
        optimizer: window.tf.train.adam(learningRate),
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
      });

      await head.fit(xs, ys, {
        batchSize,
        epochs,
        shuffle: true,
        callbacks: {
          onEpochEnd: async (epoch, logs) => {
            const currentEpoch = epoch + 1;
            const progressPct = Math.round((currentEpoch / epochs) * 100);
            const acc = typeof logs.acc === 'number' ? logs.acc : logs.accuracy;
            const accText = typeof acc === 'number' ? `${Math.round(acc * 100)} %` : '-- %';
            const lossText = typeof logs.loss === 'number' ? logs.loss.toFixed(3) : '--';

            trainProgressBar.value = progressPct;
            epochTextEl.textContent = `Epoche ${currentEpoch} von ${epochs}`;
            metricsTextEl.textContent = `Genauigkeit: ${accText} · Loss: ${lossText}`;
            await window.tf.nextFrame();
          }
        }
      });

      state.headModel = head;
      state.previewState = 'idle';
      trainingSucceeded = true;
      renderPredictionsSkeleton();
    } catch (err) {
      console.error('Fehler beim Training:', err);
      trainingFailed = true;
      state.trainedClasses = [];
    } finally {
      xs.dispose();
      ys.dispose();
      state.isTraining = false;
      trainBtn.textContent = 'Modell trainieren';
      trainHintEl.classList.remove('is-running');
      renderAllCaptureButtonsState();
      updateTrainingReadiness();
      if (trainingSucceeded) {
        trainHintEl.textContent = 'Training abgeschlossen! Starte in Schritt 3 die Live-Vorschau.';
      } else if (trainingFailed) {
        trainHintEl.textContent = 'Beim Training ist ein Fehler aufgetreten. Bitte prüfe die Daten und versuche es erneut.';
      }
      updatePreviewButtonUI();
    }
  }

  function togglePreviewPause() {
    if (!state.headModel || state.isTraining) return;
    if (state.previewState === 'running') {
      state.previewState = 'paused';
      stopPredictionLoop();
    } else {
      state.previewState = 'running';
      scheduleNextPrediction();
    }
    updateHeatmapToggleUI();
    updatePreviewButtonUI();
  }

  function togglePresentationMode() {
    stopBurstCapture();
    state.isPresentationMode = !state.isPresentationMode;
    document.body.classList.toggle('is-presentation-mode', state.isPresentationMode);
    presentationBtn.setAttribute('aria-pressed', String(state.isPresentationMode));
    presentationBtn.classList.toggle('btn-presentation-active', state.isPresentationMode);
    presentationBtn.textContent = state.isPresentationMode
      ? 'Präsentationsmodus beenden'
      : 'Präsentationsmodus';
    updateHeatmapToggleUI();
  }

  function resetExperiment() {
    if (state.isTraining) return;
    stopBurstCapture();
    stopPredictionLoop();

    if (state.headModel) {
      state.headModel.dispose();
      state.headModel = null;
    }

    state.classes.forEach(disposeClassSamples);
    state.classes = [
      { id: 'class-1', name: 'Klasse 1', samples: [] },
      { id: 'class-2', name: 'Klasse 2', samples: [] }
    ];
    state.nextClassNumber = 3;
    state.trainedClasses = [];
    state.previewState = 'idle';
    state.showHeatmap = false;

    trainingProgressEl.classList.add('is-hidden');
    trainProgressBar.value = 0;
    updateHeatmapToggleUI();

    renderClassesList();
    renderPredictionsSkeleton();
    updateTrainingReadiness();
  }

  // Event-Listener registrieren
  switchCameraBtn.addEventListener('click', () => {
    state.facingMode = state.facingMode === 'environment' ? 'user' : 'environment';
    startCamera();
  });

  retryCameraBtn.addEventListener('click', startCamera);
  addClassBtn.addEventListener('click', addClass);
  trainBtn.addEventListener('click', trainModel);
  togglePreviewBtn.addEventListener('click', togglePreviewPause);
  toggleHeatmapBtn.addEventListener('click', () => {
    state.showHeatmap = !state.showHeatmap;
    updateHeatmapToggleUI();
  });
  presentationBtn.addEventListener('click', togglePresentationMode);
  resetExperimentBtn.addEventListener('click', resetExperiment);

  privacyBtn.addEventListener('click', () => {
    if (typeof privacyModal.showModal === 'function') {
      privacyModal.showModal();
    } else {
      privacyModal.setAttribute('open', '');
    }
  });

  function closePrivacyModal() {
    if (typeof privacyModal.close === 'function') {
      privacyModal.close();
    } else {
      privacyModal.removeAttribute('open');
    }
  }

  privacyCloseBtn.addEventListener('click', closePrivacyModal);
  privacyCloseIcon.addEventListener('click', closePrivacyModal);
  privacyModal.addEventListener('click', (e) => {
    if (e.target === privacyModal) {
      closePrivacyModal();
    }
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.isPresentationMode && !privacyModal.open) {
      togglePresentationMode();
    }
  });

  window.addEventListener('blur', stopBurstCapture);
  window.addEventListener('beforeunload', () => {
    stopBurstCapture();
    stopPredictionLoop();
    stopCameraStream();
    if (state.headModel) {
      state.headModel.dispose();
    }
    state.classes.forEach(disposeClassSamples);
  });

  // Initialisierung (Modell-Laden asynchron verzögern, damit UI sofort reagiert)
  updateHeatmapToggleUI();
  renderClassesList();
  renderPredictionsSkeleton();
  updateTrainingReadiness();
  startCamera();
  window.setTimeout(loadBaseModel, 50);
})();
