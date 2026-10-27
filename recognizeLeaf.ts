import {loadTensorflowModel} from 'react-native-fast-tflite';
import NativePhotoProcessor from './specs/NativePhotoProcessor';
import {
  MODELS,
  isModelCached,
  loadSelectedModel,
  roundTiesToEven,
  type BenchmarkModelId,
} from './benchmarkModels';
// Опис наявного глобального таймера для TypeScript.
declare const performance: {
  now(): number;
};

// Порядок точно відповідає виходам навченої моделі.
const CLASS_DETAILS = [
  {crop: 'Яблуня', condition: 'Здоровий листок'},
  {crop: 'Яблуня', condition: 'Парша'},
  {crop: 'Перець', condition: 'Здоровий листок'},
  {crop: 'Перець', condition: 'Бактеріальна плямистість'},
  {crop: 'Томат', condition: 'Здоровий листок'},
  {crop: 'Томат', condition: 'Бактеріальна плямистість'},
  {crop: 'Томат', condition: 'Альтернаріоз (Early blight)'},
  {crop: 'Томат', condition: 'Фітофтороз (Late blight)'},
  {crop: 'Томат', condition: 'Септоріоз'},
  {crop: 'Томат', condition: 'Листкова пліснява (Leaf Mold)'},
];

const CLASS_LABELS = CLASS_DETAILS.map(
  item => `${item.crop} — ${item.condition}`,
);

export interface LeafPrediction {
  classId: number;
  crop: string;
  condition: string;
  probability: number;
}

export interface LeafRecognitionResult {
  modelId: BenchmarkModelId;
  modelName: string;
  prediction: LeafPrediction;
  alternatives: LeafPrediction[];
  timingReport: string;
}

let modelPromise: ReturnType<typeof loadTensorflowModel> | null = null;

function getModel() {
  if (modelPromise === null) {
    modelPromise = loadTensorflowModel(
      require('./assets/models/mobilenetv3small_fp32.tflite'),
      [],
    ).catch(error => {
      // Дозволяємо повторну спробу після помилки завантаження.
      modelPromise = null;
      throw error;
    });
  }

  return modelPromise;
}

export async function recognizeLeaf(
  uri: string,
  modelId: BenchmarkModelId = 'mobilenetv3small_fp32',
): Promise<LeafRecognitionResult> {
  if (
    typeof performance === 'undefined' ||
    typeof performance.now !== 'function'
  ) {
    throw new Error('Точний таймер performance.now недоступний.');
  }

  const totalStarted = performance.now();
  const config = MODELS[modelId];
  const isInt8 = config.precision === 'INT8';

  // Для основної моделі зберігаємо наявний кеш:
  // його також використовують попередні функції вимірювання.
  const usesOriginalCache = modelId === 'mobilenetv3small_fp32';
  const firstLoad = usesOriginalCache
    ? modelPromise === null
    : !isModelCached(modelId);

  const loadStarted = performance.now();
  const model = await (
    usesOriginalCache ? getModel() : loadSelectedModel(modelId)
  );
  const loadMs = performance.now() - loadStarted;

  const preparationStarted = performance.now();
  const rgb = await NativePhotoProcessor.readRgb224(uri);

  if (
    rgb.length !== 224 * 224 * 3 ||
    !rgb.every(
      value => Number.isFinite(value) && value >= 0 && value <= 255,
    )
  ) {
    throw new Error('Некоректний RGB-вхід.');
  }

  // Нормалізація входу вже вбудована у моделі.
  const floatInput = new Float32Array(rgb);

  // Параметри обох експортованих INT8-моделей:
  // input scale = 1, zero_point = -128.
  const input = isInt8
    ? Int8Array.from(floatInput, value =>
        Math.max(-128, Math.min(127, roundTiesToEven(value - 128))),
      )
    : floatInput;

  const preparationMs = performance.now() - preparationStarted;

  const inferenceStarted = performance.now();
  const outputs = await model.run([input.buffer]);
  const inferenceMs = performance.now() - inferenceStarted;

  const expectedBytes = isInt8 ? 10 : 40;

  if (
    outputs.length !== 1 ||
    !outputs[0] ||
    outputs[0].byteLength !== expectedBytes
  ) {
    throw new Error(`Некоректний вихід моделі ${modelId}.`);
  }

  // INT8 output scale = 1/256, zero_point = -128.
  const probabilities = isInt8
    ? Array.from(
        new Int8Array(outputs[0]),
        value => (value + 128) / 256,
      )
    : Array.from(new Float32Array(outputs[0]));

  if (
    !probabilities.every(
      value => Number.isFinite(value) && value >= 0 && value <= 1,
    )
  ) {
    throw new Error('Модель повернула некоректні ймовірності.');
  }

  const sum = probabilities.reduce((total, value) => total + value, 0);
  const tolerance = isInt8 ? 10 / 256 + 0.000001 : 0.001;

  if (Math.abs(sum - 1) > tolerance) {
    throw new Error(`Неочікувана сума ймовірностей: ${sum}`);
  }

  const ranked: LeafPrediction[] = probabilities
    .map((probability, classId) => ({
      classId,
      probability,
      crop: CLASS_DETAILS[classId].crop,
      condition: CLASS_DETAILS[classId].condition,
    }))
    .sort(
      (a, b) =>
        b.probability - a.probability || a.classId - b.classId,
    );

  const totalMs = performance.now() - totalStarted;

  const timingReport = [
    firstLoad
      ? `Перше завантаження в цей кеш: ${loadMs.toFixed(1)} мс`
      : `Отримання моделі з кешу: ${loadMs.toFixed(1)} мс`,
    `Підготовка фото: ${preparationMs.toFixed(1)} мс`,
    `Виклик інференсу: ${inferenceMs.toFixed(1)} мс`,
    `Повний час функції: ${totalMs.toFixed(1)} мс`,
  ].join('\n');

  return {
    modelId,
    modelName: `${config.architecture} ${config.precision}`,
    prediction: ranked[0],
    alternatives: ranked.slice(1, 3),
    timingReport,
  };
}
export async function benchmarkLeafInference(
  uri: string,
): Promise<{summary: string; json: string}> {
  if (__DEV__) {
    throw new Error('Запусти вимірювання в release-збірці.');
  }

  if (
    typeof performance === 'undefined' ||
    typeof performance.now !== 'function'
  ) {
    throw new Error('Точний таймер недоступний.');
  }

  const model = await getModel();
  const rgb = await NativePhotoProcessor.readRgb224(uri);

  if (
    rgb.length !== 224 * 224 * 3 ||
    !rgb.every(value => Number.isFinite(value) && value >= 0 && value <= 255)
  ) {
    throw new Error('Некоректні RGB-дані.');
  }

  const input = new Float32Array(rgb);
  const warmupRuns = 5;
  const measuredRuns = 30;
  const durationsMs: number[] = [];
  const predictedClasses: number[] = [];

  for (let index = 0; index < warmupRuns + measuredRuns; index += 1) {
    const started = performance.now();
    const outputs = await model.run([input.buffer]);
    const elapsed = performance.now() - started;

    // Перевірка виходу виконується після зупинки таймера.
    if (outputs.length !== 1 || outputs[0]?.byteLength !== 40) {
      throw new Error('Некоректна форма виходу моделі.');
    }

    const probabilities = new Float32Array(outputs[0]);

    if (
      !probabilities.every(
        value => Number.isFinite(value) && value >= 0 && value <= 1,
      )
    ) {
      throw new Error('Некоректні вихідні ймовірності.');
    }

    let predictedClass = 0;
    for (let classId = 1; classId < probabilities.length; classId += 1) {
      if (probabilities[classId] > probabilities[predictedClass]) {
        predictedClass = classId;
      }
    }

    if (index >= warmupRuns) {
      durationsMs.push(elapsed);
      predictedClasses.push(predictedClass);
    }
  }

  const sorted = [...durationsMs].sort((a, b) => a - b);
  const meanMs =
    durationsMs.reduce((total, value) => total + value, 0) / measuredRuns;
  const medianMs = (sorted[14] + sorted[15]) / 2;
  const p95Ms = sorted[Math.ceil(0.95 * measuredRuns) - 1];

  const stableTop1 = predictedClasses.every(
    value => value === predictedClasses[0],
  );

  const report = {
    benchmarkVersion: 'mobilenetv3small_fp32_warm_inference_v1',
    timestampUtc: new Date().toISOString(),
    architecture: 'MobileNetV3Small',
    precision: 'FP32',
    buildMode: 'release',
    requestedDelegates: [],
    runtimeThreadCount: 'library_default_not_verified',
    inputShape: [1, 224, 224, 3],
    inputSource: 'selected_photo_processed_once',
    inputFileHash: 'not_measured',
    warmupRuns,
    measuredRuns,
    timingScope: 'await model.run including bridge and output delivery',
    preprocessingIncluded: false,
    modelLoadingIncluded: false,
    durationsMs,
    meanMs,
    medianMs,
    p95Ms,
    p95Method: 'nearest_rank',
    minimumMs: sorted[0],
    maximumMs: sorted[sorted.length - 1],
    predictedClasses,
    stableTop1,
  };

  return {
    summary: [
      'MobileNetV3Small FP32 — release',
      `Прогрівальних запусків: ${warmupRuns}`,
      `Вимірюваних запусків: ${measuredRuns}`,
      `Середній час: ${meanMs.toFixed(2)} мс`,
      `Медіана: ${medianMs.toFixed(2)} мс`,
      `P95: ${p95Ms.toFixed(2)} мс`,
      `Мінімум: ${sorted[0].toFixed(2)} мс`,
      `Максимум: ${sorted[sorted.length - 1].toFixed(2)} мс`,
      `Однаковий клас у всіх вимірюваннях: ${stableTop1 ? 'так' : 'ні'}`,
      'Підготовка фото та завантаження моделі не включені.',
    ].join('\n\n'),
    json: JSON.stringify(report, null, 2),
  };
}
export async function benchmarkFullPhoto(
  uri: string,
): Promise<{summary: string; json: string}> {
  if (__DEV__) {
    throw new Error('Запусти вимірювання в release-збірці.');
  }

  if (
    typeof performance === 'undefined' ||
    typeof performance.now !== 'function'
  ) {
    throw new Error('Точний таймер недоступний.');
  }

  const firstLoadInThisCache = modelPromise === null;
  const loadStarted = performance.now();
  const model = await getModel();
  const loadOrCacheMs = performance.now() - loadStarted;

  const warmupRuns = 3;
  const measuredRuns = 20;

  const samples: Array<{
    preparationMs: number;
    inferenceMs: number;
    postprocessingMs: number;
    totalMs: number;
    predictedClass: number;
  }> = [];

  for (let index = 0; index < warmupRuns + measuredRuns; index += 1) {
    const started = performance.now();

    // Кожен раз заново читаємо й готуємо фото.
    const rgb = await NativePhotoProcessor.readRgb224(uri);

    if (
      rgb.length !== 224 * 224 * 3 ||
      !rgb.every(
        value => Number.isFinite(value) && value >= 0 && value <= 255,
      )
    ) {
      throw new Error('Некоректний RGB-вхід.');
    }

    const input = new Float32Array(rgb);
    const prepared = performance.now();

    const outputs = await model.run([input.buffer]);
    const inferred = performance.now();

    if (outputs.length !== 1 || outputs[0]?.byteLength !== 40) {
      throw new Error('Некоректна форма виходу.');
    }

    const probabilities = new Float32Array(outputs[0]);
    let sum = 0;
    let predictedClass = 0;

    for (let classId = 0; classId < probabilities.length; classId += 1) {
      const value = probabilities[classId];

      if (!Number.isFinite(value) || value < 0 || value > 1) {
        throw new Error('Некоректні ймовірності.');
      }

      sum += value;

      if (value > probabilities[predictedClass]) {
        predictedClass = classId;
      }
    }

    if (Math.abs(sum - 1) > 0.001) {
      throw new Error('Некоректна сума ймовірностей.');
    }

    const finished = performance.now();

    if (index >= warmupRuns) {
      samples.push({
        preparationMs: prepared - started,
        inferenceMs: inferred - prepared,
        postprocessingMs: finished - inferred,
        totalMs: finished - started,
        predictedClass,
      });
    }
  }

  function summarize(values: number[]) {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = Math.floor(sorted.length / 2);

    return {
      meanMs: values.reduce((sum, value) => sum + value, 0) / values.length,
      medianMs:
        sorted.length % 2 === 0
          ? (sorted[middle - 1] + sorted[middle]) / 2
          : sorted[middle],
      p95Ms: sorted[Math.ceil(0.95 * sorted.length) - 1],
      minimumMs: sorted[0],
      maximumMs: sorted[sorted.length - 1],
    };
  }

  const preparation = summarize(samples.map(row => row.preparationMs));
  const inference = summarize(samples.map(row => row.inferenceMs));
  const postprocessing = summarize(samples.map(row => row.postprocessingMs));
  const total = summarize(samples.map(row => row.totalMs));

  const stableTop1 = samples.every(
    row => row.predictedClass === samples[0].predictedClass,
  );

  const report = {
    benchmarkVersion: 'mobilenetv3small_fp32_full_photo_v1',
    timestampUtc: new Date().toISOString(),
    architecture: 'MobileNetV3Small',
    precision: 'FP32',
    buildMode: 'release',
    requestedDelegates: [],
    runtimeThreadCount: 'not_explicitly_set_in_wrapper',
    internalXnnpackStatus: 'not_verified',
    firstLoadInThisCache,
    loadOrCacheMs,
    warmupRuns,
    measuredRuns,
    inputSource: 'same_selected_photo_reprocessed_each_run',
    inputFileHash: 'not_measured',
    timingScope: 'photo_processing_through_output_validation_and_argmax',
    modelLoadingIncludedInTotal: false,
    photoSelectionIncludedInTotal: false,
    uiRenderingIncludedInTotal: false,
    storageCacheState: 'uncontrolled_repeated_reads',
    p95Method: 'nearest_rank',
    preparation,
    inference,
    postprocessing,
    total,
    stableTop1,
    samples,
  };

  return {
    summary: [
      'MobileNetV3Small FP32 — повна обробка фото',
      `Прогрівальних запусків: ${warmupRuns}`,
      `Вимірюваних запусків: ${measuredRuns}`,
      `Підготовка, середнє: ${preparation.meanMs.toFixed(2)} мс`,
      `Інференс, середнє: ${inference.meanMs.toFixed(2)} мс`,
      `Повний час, середнє: ${total.meanMs.toFixed(2)} мс`,
      `Повний час, медіана: ${total.medianMs.toFixed(2)} мс`,
      `Повний час, P95: ${total.p95Ms.toFixed(2)} мс`,
      `Однаковий клас: ${stableTop1 ? 'так' : 'ні'}`,
      'Завантаження моделі, вибір фото та відображення результату не включені.',
    ].join('\n\n'),
    json: JSON.stringify(report, null, 2),
  };
}
export async function benchmarkFirstModelLoad(): Promise<{
  summary: string;
  json: string;
}> {
  if (__DEV__) {
    throw new Error('Вимірювання потрібно запускати в release-збірці.');
  }

  if (
    typeof performance === 'undefined' ||
    typeof performance.now !== 'function'
  ) {
    throw new Error('Точний таймер performance.now недоступний.');
  }

  if (modelPromise !== null) {
    throw new Error(
      'Модель уже завантажена або завантажується. ' +
        'Примусово зупини застосунок у налаштуваннях Android, ' +
        'відкрий його знову й першою натисни кнопку вимірювання завантаження.',
    );
  }

  const timestampUtc = new Date().toISOString();
  const started = performance.now();

  await getModel();

  const loadMs = performance.now() - started;

  if (!Number.isFinite(loadMs) || loadMs < 0) {
    throw new Error('Некоректний результат таймера.');
  }

  const report = {
    benchmarkVersion: 'mobilenetv3small_fp32_first_load_v1',
    timestampUtc,
    architecture: 'MobileNetV3Small',
    precision: 'FP32',
    modelFile: 'mobilenetv3small_fp32.tflite',
    modelSha256:
      '7107e575d46b67ac6a10a7245db31cdff002b7098630c8e0beb68b282d4461d2',
    modelHashSource: 'previously_verified_bundled_file',
    buildMode: 'release',
    requestedDelegates: [],
    runtimeThreadCount: 'not_explicitly_set_in_wrapper',
    internalXnnpackStatus: 'not_verified',
    firstLoadInThisCache: true,
    processRestart: 'required_by_manual_protocol_not_verified_in_code',
    storageCacheState: 'not_cleared_or_controlled',
    measuredRuns: 1,
    timingScope: 'await getModel on empty application model cache',
    photoProcessingIncluded: false,
    inferenceIncluded: false,
    appStartupIncluded: false,
    loadMs,
  };

  return {
    summary:
      `Завантаження моделі: ${loadMs.toFixed(2)} мс\n\n` +
      'Фото та інференс не виконувалися.\n' +
      'Перед наступним вимірюванням примусово зупини застосунок.',
    json: JSON.stringify(report, null, 2),
  };
}