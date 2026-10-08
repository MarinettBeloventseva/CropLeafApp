import React, {useRef, useState} from 'react';
import {Button, Text, View} from 'react-native';
import {loadTensorflowModel} from 'react-native-fast-tflite';

const testCases = [
  {name: 'Червоний', rgb: [1, 0, 0]},
  {name: 'Зелений', rgb: [0, 1, 0]},
  {name: 'Змішаний', rgb: [0.25, 0.5, 0.75]},
];

export default function TfliteTest() {
  const running = useRef(false);
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState('Тест ще не запускався.');

  async function runTests() {
    if (running.current) {
      return;
    }

    running.current = true;
    setBusy(true);
    setReport('Завантаження моделі…');

    const lines: string[] = [];

    try {
      const model = await loadTensorflowModel(
        require('./assets/models/rgb_mean_fp32.tflite'),
        [],
      );

      lines.push('Модель завантажена. Виконання на CPU.');

      for (const test of testCases) {
        // Зображення 8 × 8: кожен піксель має однаковий колір.
        // Порядок чисел: R, G, B, R, G, B, ...
        const input = new Float32Array(8 * 8 * 3);

        for (let pixel = 0; pixel < 64; pixel += 1) {
          input.set(test.rgb, pixel * 3);
        }

        const outputs = await model.run([input.buffer]);
        const outputBuffer = outputs[0];

        if (outputs.length !== 1 || !outputBuffer) {
          throw new Error('Очікувався один вихідний тензор.');
        }

        if (outputBuffer.byteLength !== 3 * 4) {
          throw new Error('Очікувалися три числа Float32.');
        }

        const actual = Array.from(new Float32Array(outputBuffer));

        const passed = actual.every(
          (value, index) =>
            Number.isFinite(value) &&
            Math.abs(value - test.rgb[index]) <= 0.000001,
        );

        lines.push(
          `${passed ? 'PASS' : 'FAIL'} — ${test.name}\n` +
            `Очікуємо: ${test.rgb.join(', ')}\n` +
            `Отримали: ${actual.map(value => value.toFixed(6)).join(', ')}`,
        );

        if (!passed) {
          throw new Error(`Не пройдено тест «${test.name}».`);
        }
      }

      lines.push('Усі 3 тести пройдено.');
      setReport(lines.join('\n\n'));
    } catch (error) {
      const message =
        error instanceof Error ? error.message : String(error);

      setReport([...lines, `ПОМИЛКА: ${message}`].join('\n\n'));
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  return (
    <View style={{gap: 12}}>
      <Button
        title={busy ? 'Виконується тест…' : 'Перевірити TFLite'}
        onPress={runTests}
        disabled={busy}
        color="#247044"
      />
      <Text selectable style={{fontSize: 14, lineHeight: 21, color: '#193D28'}}>
        {report}
      </Text>
    </View>
  );
}