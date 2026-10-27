import {loadSelectedModel} from './benchmarkModels';

const fixture = require('./assets/parity/control_leaf_01_int8_input_v1.json');

const MODEL_IDS = [
  'mobilenetv2_int8',
  'mobilenetv3small_int8',
] as const;

const EXPECTED_INPUT_SHA =
  '1ea542c49c65f2b12cd70d2f2288ac627cd97c3f8ef8c5ffa2edfdf9ccd2d1d4';

let running = false;

export async function testInt8Parity(): Promise<{
  summary: string;
  json: string;
}> {
  if (__DEV__) {
    throw new Error('Запусти перевірку в release-збірці.');
  }

  if (running) {
    throw new Error('Перевірка вже виконується.');
  }

  running = true;

  try {
    if (
      fixture.fixtureVersion !== 'control_leaf_01_int8_input_v1' ||
      fixture.dtype !== 'int8' ||
      JSON.stringify(fixture.shape) !== '[1,224,224,3]' ||
      fixture.inputScale !== 1 ||
      fixture.inputZeroPoint !== -128 ||
      fixture.inputBytesSha256 !== EXPECTED_INPUT_SHA
    ) {
      throw new Error('Неочікувані параметри контрольного входу.');
    }

    const values: unknown = fixture.values;

    if (!Array.isArray(values) || values.length !== 150528) {
      throw new Error('Некоректна кількість значень входу.');
    }

    const input = new Int8Array(values.length);

    for (let index = 0; index < values.length; index += 1) {
      const value: unknown = values[index];

      if (
        typeof value !== 'number' ||
        !Number.isInteger(value) ||
        value < -128 ||
        value > 127
      ) {
        throw new Error(`Некоректне значення входу: ${index}.`);
      }

      input[index] = value;

      if (input[index] !== value) {
        throw new Error(`Значення змінилося при записі в INT8: ${index}.`);
      }
    }

    const results: Array<{
      modelId: string;
      rawOutputInt8: number[];
      probabilities: number[];
      top1ClassId: number;
    }> = [];

    for (const modelId of MODEL_IDS) {
      const model = await loadSelectedModel(modelId);

      // Новий буфер з тими самими байтами для кожної моделі.
      const modelInput = new Int8Array(input);
      const outputs = await model.run([modelInput.buffer]);

      if (
        outputs.length !== 1 ||
        !outputs[0] ||
        outputs[0].byteLength !== 10
      ) {
        throw new Error(`Некоректний вихід: ${modelId}.`);
      }

      // Копіюємо результат до запуску наступної моделі.
      const rawOutputInt8 = Array.from(new Int8Array(outputs[0]));
      const probabilities = rawOutputInt8.map(
        value => (value + 128) / 256,
      );

      const sum = probabilities.reduce((total, value) => total + value, 0);

      if (Math.abs(sum - 1) > 10 / 256 + 0.000001) {
        throw new Error(`Неочікувана сума оцінок: ${modelId}.`);
      }

      let top1ClassId = 0;

      for (let index = 1; index < probabilities.length; index += 1) {
        if (probabilities[index] > probabilities[top1ClassId]) {
          top1ClassId = index;
        }
      }

      results.push({
        modelId,
        rawOutputInt8,
        probabilities,
        top1ClassId,
      });
    }

    const report = {
      reportVersion: 'control_leaf_01_int8_android_runtime_parity_v1',
      timestampUtc: new Date().toISOString(),
      buildMode: 'release',
      requestedDelegates: [],
      runtimeThreadCount: 'not_explicitly_set_in_wrapper',
      internalXnnpackStatus: 'not_verified',
      fixtureVersion: fixture.fixtureVersion,
      inputShape: [1, 224, 224, 3],
      inputDtype: 'int8',
      inputSource: 'bundled_json_values_without_photo_processing',
      inputBytesSha256Declared: EXPECTED_INPUT_SHA,
      inputHashVerification: 'verified_on_pc_not_recomputed_on_phone',
      exactInt8Reconstruction: true,
      modelHashVerification: 'previously_verified_files_not_rehashed_on_phone',
      outputScale: 1 / 256,
      outputZeroPoint: -128,
      results,
    };

    return {
      summary: results
        .map(
          item =>
            `${item.modelId}\n` +
            `INT8: [${item.rawOutputInt8.join(', ')}]\n` +
            `Клас: ${item.top1ClassId}\n` +
            `Оцінка: ${
              (item.probabilities[item.top1ClassId] * 100).toFixed(4)
            }%`,
        )
        .join('\n\n'),
      json: JSON.stringify(report, null, 2),
    };
  } finally {
    running = false;
  }
}