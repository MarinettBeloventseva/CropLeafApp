import {loadTensorflowModel} from 'react-native-fast-tflite';
import NativePhotoProcessor from './specs/NativePhotoProcessor';

export async function testPhotoInference(uri: string): Promise<string> {
  // Фото → 192 числа: 8 × 8 × RGB.
  const rgb = await NativePhotoProcessor.readRgb8(uri);

  if (
    rgb.length !== 192 ||
    !rgb.every(value => Number.isFinite(value) && value >= 0 && value <= 1)
  ) {
    throw new Error('Некоректні RGB-дані фотографії.');
  }

  // Саме цей Float32-масив подаємо в модель і перевіряємо.
  const input = new Float32Array(rgb);

  // Незалежний розрахунок середніх значень у TypeScript.
  const expected = [0, 0, 0];

  for (let pixel = 0; pixel < 64; pixel += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      expected[channel] += input[pixel * 3 + channel] / 64;
    }
  }

  // Порожній список делегатів — виконання на CPU.
  const model = await loadTensorflowModel(
    require('./assets/models/rgb_mean_fp32.tflite'),
    [],
  );

  const outputs = await model.run([input.buffer]);
  const outputBuffer = outputs[0];

  if (
    outputs.length !== 1 ||
    !outputBuffer ||
    outputBuffer.byteLength !== 12
  ) {
    throw new Error('Очікується один вихід із трьома числами Float32.');
  }

  const actual = Array.from(new Float32Array(outputBuffer));

  if (!actual.every(value => Number.isFinite(value))) {
    throw new Error('Модель повернула нечислові або нескінченні значення.');
  }

  const maxError = Math.max(
    ...actual.map((value, index) => Math.abs(value - expected[index])),
  );

  const passed = maxError <= 0.000001;
  const format = (values: number[]) =>
    values.map(value => value.toFixed(6)).join(', ');

  return [
    passed ? 'PASS — результати збігаються' : 'FAIL — результати різняться',
    'Порядок каналів: R, G, B',
    `TypeScript:\n${format(expected)}`,
    `TFLite:\n${format(actual)}`,
    `Максимальна різниця: ${maxError.toExponential(2)}`,
    'Це середні кольори фото, а не прогноз захворювання.',
  ].join('\n\n');
}
export async function testPhotoCorners(uri: string): Promise<string> {
  const rgb = await NativePhotoProcessor.readRgb8(uri);

  if (
    rgb.length !== 192 ||
    !rgb.every(value => Number.isFinite(value) && value >= 0 && value <= 1)
  ) {
    throw new Error('Некоректні RGB-дані.');
  }

  const corners = [
    {name: 'Верхній лівий', pixel: 0, expected: [1, 0, 0]},
    {name: 'Верхній правий', pixel: 7, expected: [0, 1, 0]},
    {name: 'Нижній лівий', pixel: 56, expected: [0, 0, 1]},
    {name: 'Нижній правий', pixel: 63, expected: [1, 1, 0]},
  ];

  // Допуск на невеликі зміни кольорів після JPEG-стиснення.
  const tolerance = 0.03;
  let allPassed = true;
  const lines: string[] = [];

  for (const corner of corners) {
    const offset = corner.pixel * 3;
    const actual = rgb.slice(offset, offset + 3);

    const passed = actual.every(
      (value, index) =>
        Math.abs(value - corner.expected[index]) <= tolerance,
    );

    allPassed = allPassed && passed;

    lines.push(
      `${passed ? 'PASS' : 'FAIL'} — ${corner.name}\n` +
        `RGB: ${actual.map(value => value.toFixed(3)).join(', ')}`,
    );
  }

  return [
    allPassed ? 'PASS — усі кути на місці' : 'FAIL — перевірка кутів',
    ...lines,
  ].join('\n\n');
}
export async function testPhotoInput224(uri: string): Promise<string> {
  const rgb = await NativePhotoProcessor.readRgb224(uri);
  const expectedLength = 224 * 224 * 3;

  if (rgb.length !== expectedLength) {
    throw new Error(
      `Очікується ${expectedLength} чисел, отримано ${rgb.length}.`,
    );
  }

  let minimum = Infinity;
  let maximum = -Infinity;
  let fractionalCount = 0;

  for (let index = 0; index < rgb.length; index += 1) {
    const value = rgb[index];

    if (!Number.isFinite(value) || value < 0 || value > 255) {
      throw new Error(
        `Некоректне значення RGB на позиції ${index}: ${value}`,
      );
    }

    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);

    if (!Number.isInteger(value)) {
      fractionalCount += 1;
    }
  }

  const input = new Float32Array(rgb);

  if (input.byteLength !== 602112) {
    throw new Error(`Неочікуваний розмір буфера: ${input.byteLength}`);
  }

  return [
    'PASS — формат входу правильний',
    'Форма: [1, 224, 224, 3]',
    `Кількість чисел: ${input.length}`,
    `Розмір Float32-буфера: ${input.byteLength} байтів`,
    `Мінімум: ${minimum.toFixed(4)}`,
    `Максимум: ${maximum.toFixed(4)}`,
    `Значень із дробовою частиною: ${fractionalCount}`,
    'Модель ще не запускалася.',
  ].join('\n\n');
}