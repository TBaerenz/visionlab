'use strict';

(() => {
  const MAX_CLASSES = 4;
  const MIN_CLASSES = 2;
  const MIN_SAMPLES_PER_CLASS = 5;
  const CAPTURE_HOLD_DELAY_MS = 220;
  const CAPTURE_INTERVAL_MS = 120;
  const PREDICTION_DELAY_MS = 150;
  const THUMB_SIZE = 64;

  const state = {
    baseModel: null,
    headModel: null,
    stream: null,
    facingMode: 'environment',
    isCameraReady: false,
    isTraining: false,
    previewState: 'idle', // 'idle' | 'running' | 'paused'
    isPresentationMode: false,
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
      cameraModeLabel.textContent = 'Aktive Kamera: Frontkamera';
    } else {
      webcamEl.classList.remove('is-mirrored');
      cameraModeLabel.textContent = 'Aktive Kamera: Rückkamera';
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
      return;
    }
    if (webcamEl.readyState < 2 || webcamEl.videoWidth === 0 || webcamEl.videoHeight === 0) {
      scheduleNextPrediction();
      return;
    }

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

    trainingProgressEl.classList.add('is-hidden');
    trainProgressBar.value = 0;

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
  renderClassesList();
  renderPredictionsSkeleton();
  updateTrainingReadiness();
  startCamera();
  window.setTimeout(loadBaseModel, 50);
})();
