import {loadTensorflowModel} from 'react-native-fast-tflite';
import NativePhotoProcessor from './specs/NativePhotoProcessor';

declare const performance: {
  now(): number;
};

export const MODELS = {
  mobilenetv2_fp32: {
    architecture: 'MobileNetV2',
    precision: 'FP32',
    asset: require('./assets/models/mobilenetv2_fp32.tflite'),
  },
  mobilenetv2_int8: {
    architecture: 'MobileNetV2',
    precision: 'INT8',
    asset: require('./assets/models/mobilenetv2_int8.tflite'),
  },
  mobilenetv3small_fp32: {
    architecture: 'MobileNetV3Small',
    precision: 'FP32',
    asset: require('./assets/models/mobilenetv3small_fp32.tflite'),
  },
  mobilenetv3small_int8: {
    architecture: 'MobileNetV3Small',
    precision: 'INT8',
    asset: require('./assets/models/mobilenetv3small_int8.tflite'),
  },
} as const;

export type BenchmarkModelId = keyof typeof MODELS;

type LoadedModel = Awaited<ReturnType<typeof loadTensorflowModel>>;

const modelCache = new Map<BenchmarkModelId, Promise<LoadedModel>>();
let benchmarkRunning = false;
export function isModelCached(modelId: BenchmarkModelId): boolean {
  return modelCache.has(modelId);
}

export function loadSelectedModel(
  modelId: BenchmarkModelId,
): Promise<LoadedModel> {
  let pendingModel = modelCache.get(modelId);

  if (!pendingModel) {
    pendingModel = loadTensorflowModel(MODELS[modelId].asset, []).catch(
      error => {
        modelCache.delete(modelId);
        throw error;
      },
    );

    modelCache.set(modelId, pendingModel);
  }

  return pendingModel;
}

// Відтворюємо округлення numpy.rint, включно з половинними значеннями.
export function roundTiesToEven(value: number): number {
  const lower = Math.floor(value);
  const fraction = value - lower;

  if (fraction < 0.5) {
    return lower;
  }

  if (fraction > 0.5) {
    return lower + 1;
  }

  return lower % 2 === 0 ? lower : lower + 1;
}

export async function benchmarkModel(
  uri: string,
  modelId: BenchmarkModelId,
): Promise<{summary: string; json: string}> {
  if (__DEV__) {
    throw new Error('Вимірювання потрібно запускати в release-збірці.');
  }

  if (
    typeof performance === 'undefined' ||
    typeof performance.now !== 'function'
  ) {
    throw new Error('Точний таймер недоступний.');
  }

  if (benchmarkRunning) {
    throw new Error('Інше вимірювання ще виконується.');
  }

  benchmarkRunning = true;

  try {
    const config = MODELS[modelId];
    const firstLoadInThisCache = !modelCache.has(modelId);
    const loadStarted = performance.now();

    let pendingModel = modelCache.get(modelId);

    if (!pendingModel) {
      pendingModel = loadTensorflowModel(config.asset, []).catch(error => {
        modelCache.delete(modelId);
        throw error;
      });
      modelCache.set(modelId, pendingModel);
    }

    const model = await pendingModel;
    const loadOrCacheMs = performance.now() - loadStarted;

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

    // Float32 створюємо також перед INT8, як у Colab.
    const floatInput = new Float32Array(rgb);
    const isInt8 = config.precision === 'INT8';

    // Параметри обох INT8-моделей перевірено під час експорту:
    // input: scale=1, zero_point=-128
    // output: scale=1/256, zero_point=-128
    const input = isInt8
      ? Int8Array.from(floatInput, value =>
          Math.max(-128, Math.min(127, roundTiesToEven(value - 128))),
        )
      : floatInput;

    const preparationMs = performance.now() - preparationStarted;
    const warmupRuns = 5;
    const measuredRuns = 30;

    const durationsMs: number[] = [];
    const predictedClasses: number[] = [];
    let lastProbabilities: number[] = [];

    for (let index = 0; index < warmupRuns + measuredRuns; index += 1) {
      const started = performance.now();
      const outputs = await model.run([input.buffer]);
      const elapsed = performance.now() - started;

      const expectedBytes = isInt8 ? 10 : 40;

      if (
        outputs.length !== 1 ||
        !outputs[0] ||
        outputs[0].byteLength !== expectedBytes
      ) {
        throw new Error(`Некоректний вихід моделі ${modelId}.`);
      }

      // Деквантування та перевірка не входять у час model.run.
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
        throw new Error('Некоректні вихідні ймовірності.');
      }

      const sum = probabilities.reduce((total, value) => total + value, 0);
      const tolerance = isInt8 ? 10 / 256 + 0.000001 : 0.001;

      if (Math.abs(sum - 1) > tolerance) {
        throw new Error(`Неочікувана сума ймовірностей: ${sum}`);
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

      lastProbabilities = probabilities;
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
      benchmarkVersion: 'cropleaf_warm_inference_v2',
      timestampUtc: new Date().toISOString(),
      modelId,
      architecture: config.architecture,
      precision: config.precision,
      buildMode: 'release',
      requestedDelegates: [],
      runtimeThreadCount: 'library_default_not_verified',
      inputShape: [1, 224, 224, 3],
      inputSource: 'selected_photo_processed_once',
      inputFileHash: 'not_measured',
      quantization: isInt8
        ? {
            inputScale: 1,
            inputZeroPoint: -128,
            outputScale: 1 / 256,
            outputZeroPoint: -128,
            rounding: 'ties_to_even',
          }
        : null,
      firstLoadInThisCache,
      loadOrCacheMs,
      preparationMs,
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
      lastProbabilities,
      stableTop1,
    };

    return {
      summary: [
        `${config.architecture} ${config.precision} — release`,
        `Прогрівальних запусків: ${warmupRuns}`,
        `Вимірюваних запусків: ${measuredRuns}`,
        `Середній час: ${meanMs.toFixed(2)} мс`,
        `Медіана: ${medianMs.toFixed(2)} мс`,
        `P95: ${p95Ms.toFixed(2)} мс`,
        `Мінімум: ${sorted[0].toFixed(2)} мс`,
        `Максимум: ${sorted[sorted.length - 1].toFixed(2)} мс`,
        `Однаковий клас: ${stableTop1 ? 'так' : 'ні'}`,
        `ID прогнозованого класу: ${predictedClasses[0]}`,
        'Підготовка та завантаження не включені в час інференсу.',
      ].join('\n\n'),
      json: JSON.stringify(report, null, 2),
    };
  } finally {
    benchmarkRunning = false;
  }
}