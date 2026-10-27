import React, { useRef, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { loadTensorflowModel } from 'react-native-fast-tflite';

const testCases = [
  { name: 'Червоний', rgb: [1, 0, 0] },
  { name: 'Зелений', rgb: [0, 1, 0] },
  { name: 'Змішаний', rgb: [0.25, 0.5, 0.75] },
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
          `Отримали: ${actual.map((value) => value.toFixed(6)).join(', ')}`,
        );

        if (!passed) {
          throw new Error(`Не пройдено тест «${test.name}».`);
        }
      }

      lines.push('Усі 3 тести пройдено.');
      setReport(lines.join('\n\n'));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);

      setReport([...lines, `ПОМИЛКА: ${message}`].join('\n\n'));
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  return (
    <View style={styles.container}>
      <Pressable
        accessibilityRole="button"
        accessibilityState={{ disabled: busy, busy }}
        onPress={runTests}
        disabled={busy}
        style={({ pressed }) => [
          styles.button,
          busy && styles.disabled,
          pressed && styles.pressed,
        ]}
      >
        {busy && <ActivityIndicator color="#FFFFFF" size="small" />}
        <Text style={styles.buttonText}>
          {busy ? 'Виконується тест…' : 'Перевірити TFLite'}
        </Text>
      </Pressable>
      <View style={styles.reportCard}>
        <Text style={styles.reportTitle}>Перевірка тестової моделі</Text>
        <Text style={styles.description}>
          Три контрольні кольори · вхід 8 × 8 RGB
        </Text>
        <Text selectable accessibilityLiveRegion="polite" style={styles.report}>
          {report}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { gap: 12 },
  button: {
    minHeight: 52,
    backgroundColor: '#216B50',
    paddingHorizontal: 18,
    paddingVertical: 15,
    borderRadius: 17,
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    alignItems: 'center',
    justifyContent: 'center',
  },
  buttonText: {
    fontSize: 15,
    lineHeight: 21,
    fontWeight: '700',
    color: '#FFFFFF',
    textAlign: 'center',
    flexShrink: 1,
  },
  disabled: { opacity: 0.42 },
  pressed: { opacity: 0.75 },
  reportCard: {
    padding: 22,
    gap: 12,
    backgroundColor: '#FFFFFF',
    borderRadius: 24,
    borderWidth: 1,
    borderColor: '#DBE8DE',
  },
  reportTitle: {
    fontSize: 18,
    lineHeight: 25,
    fontWeight: '700',
    color: '#193E30',
  },
  description: { fontSize: 13, lineHeight: 20, color: '#64766B' },
  report: { fontSize: 14, lineHeight: 22, color: '#3F584B' },
});
