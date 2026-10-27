import React, { useState } from 'react';
import {
  Alert,
  Button,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  View,
  Share,
} from 'react-native';
import {
  SafeAreaProvider,
  SafeAreaView,
} from 'react-native-safe-area-context';
import {
  launchCamera,
  launchImageLibrary,
  type Asset,
} from 'react-native-image-picker';
import TfliteTest from './TfliteTest';
import NativePhotoProcessor from './specs/NativePhotoProcessor';
import {
  testPhotoInference,
  testPhotoCorners,
  testPhotoInput224,
} from './testPhotoInference';
import {
  recognizeLeaf,
  benchmarkFullPhoto,
  benchmarkFirstModelLoad,
  type LeafRecognitionResult,
} from './recognizeLeaf';
import { MODELS, type BenchmarkModelId } from './benchmarkModels';
import { testInt8Parity } from './testInt8Parity';

const MODEL_ORDER: BenchmarkModelId[] = [
  'mobilenetv3small_fp32',
  'mobilenetv2_fp32',
  'mobilenetv2_int8',
  'mobilenetv3small_int8',
];

function App() {
  const [photo, setPhoto] = useState<Asset | null>(null);
  const [busy, setBusy] = useState(false);
  const [recognitionResult, setRecognitionResult] =
    useState<LeafRecognitionResult | null>(null);
  const [showResearchTools, setShowResearchTools] = useState(false);
  const [selectedModelId, setSelectedModelId] =
    useState<BenchmarkModelId>('mobilenetv3small_fp32');

  async function selectPhoto(source: 'camera' | 'gallery') {
    if (busy) {
      return;
    }

    setBusy(true);

    try {
      const result =
        source === 'camera'
          ? await launchCamera({
            mediaType: 'photo',
            cameraType: 'back',
            quality: 1,
            saveToPhotos: true,
            includeBase64: false,
          })
          : await launchImageLibrary({
            mediaType: 'photo',
            selectionLimit: 1,
            quality: 1,
            includeBase64: false,
          });

      if (result.didCancel) {
        return;
      }

      if (result.errorCode) {
        Alert.alert(
          'Не вдалося отримати фото',
          result.errorMessage ?? result.errorCode,
        );
        return;
      }

      const selectedPhoto = result.assets?.[0];

      if (!selectedPhoto?.uri) {
        Alert.alert('Помилка', 'Не вдалося отримати адресу зображення.');
        return;
      }

      setRecognitionResult(null);
      setPhoto(selectedPhoto);
    } catch (error) {
      Alert.alert(
        'Помилка',
        error instanceof Error ? error.message : 'Невідома помилка.',
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.screen}>
        <ScrollView contentContainerStyle={styles.content}>
          <Text style={styles.title}>CropLeafApp</Text>
          <Text style={styles.description}>
            Зроби або вибери фотографію одного листка.
            Листок має бути чітким і добре освітленим.
          </Text>

          <View style={styles.buttons}>
            <Button
              title="Зробити фото"
              onPress={() => selectPhoto('camera')}
              disabled={busy}
              color="#247044"
            />
            <Button
              title="Вибрати з галереї"
              onPress={() => selectPhoto('gallery')}
              disabled={busy}
              color="#247044"
            />
          </View>

          {busy && <Text style={styles.note}>Виконується обробка…</Text>}

          {photo?.uri ? (
            <View style={styles.preview}>
              <Text selectable style={styles.note}>
                {`Файл: ${photo.fileName ?? 'невідомо'}\n`}
                {`Розмір: ${photo.width ?? '?'} × ${photo.height ?? '?'} пікселів\n`}
                {`Обсяг: ${typeof photo.fileSize === 'number'
                  ? `${photo.fileSize} байтів`
                  : 'невідомо'
                  }\n`}
                {`Тип: ${photo.type ?? 'невідомо'}`}
              </Text>
              <Image
                source={{ uri: photo.uri }}
                style={styles.image}
                resizeMode="contain"
                onError={() =>
                  Alert.alert('Помилка', 'Не вдалося відобразити фото.')
                }
              />
              <Button
                title="Прибрати фото"
                onPress={() => {
                  setPhoto(null);
                  setRecognitionResult(null);
                }}
                disabled={busy}
                color="#666666"
              />
            </View>
          ) : (
            <View style={styles.placeholder}>
              <Text style={styles.note}>Тут з’явиться вибране фото</Text>
            </View>
          )}


          <Text style={styles.note}>
            Активна модель: {MODELS[selectedModelId].architecture}{' '}
            {MODELS[selectedModelId].precision}
          </Text>

          {selectedModelId === 'mobilenetv3small_int8' && (
            <Text style={styles.note}>
              Експериментальна модель: під час тестування виявлено значне
              падіння точності. Використовується для дослідницького порівняння.
            </Text>
          )}
          <Button
            title="Розпізнати листок"
            color="#247044"
            disabled={busy || !photo?.uri}
            onPress={async () => {
              const uri = photo?.uri;

              if (!uri || busy) {
                return;
              }

              setBusy(true);

              try {
                setRecognitionResult(null);
                const report = await recognizeLeaf(uri, selectedModelId);
                setRecognitionResult(report);
              } catch (error) {
                Alert.alert(
                  'Помилка розпізнавання',
                  error instanceof Error ? error.message : String(error),
                );
              } finally {
                setBusy(false);
              }
            }}
          />
          {recognitionResult !== null && (
            <View style={styles.resultCard}>
              <Text style={styles.resultTitle}>Прогноз моделі</Text>
              <Text style={styles.note}>{recognitionResult.modelName}</Text>

              <Text style={styles.note}>Культура</Text>
              <Text style={styles.resultTitle}>
                {recognitionResult.prediction.crop}
              </Text>

              <Text style={styles.note}>Стан</Text>
              <Text style={styles.resultText}>
                {recognitionResult.prediction.condition}
              </Text>

              <Text style={styles.resultText}>
                Оцінка впевненості:{' '}
                {(recognitionResult.prediction.probability * 100).toFixed(2)}%
              </Text>

              <Text style={styles.note}>
                Це оцінка для пари «культура та стан» серед підтримуваних
                класів, а не гарантія правильності чи відсоток ураження листка.
              </Text>

              <Text style={styles.resultTitle}>Інші варіанти моделі</Text>

              {recognitionResult.alternatives.map(item => (
                <Text key={item.classId} style={styles.resultText}>
                  {item.crop} — {item.condition}
                  {'\n'}
                  {(item.probability * 100).toFixed(2)}%
                </Text>
              ))}

              <Text style={styles.note}>
                Результат не є підтвердженим діагнозом. Застосунок підтримує
                визначені класи яблуні, перцю й томату та не перевіряє,
                чи є на фотографії листок.
              </Text>
            </View>
          )}
          <Button
            title={
              showResearchTools
                ? 'Приховати дослідницькі інструменти'
                : 'Дослідницькі інструменти'
            }
            color="#59665C"
            disabled={busy}
            onPress={() => setShowResearchTools(value => !value)}
          />

          {showResearchTools && (
            <View style={styles.researchTools}>
              <Button
                title="Порівняння INT8: фіксований вхід"
                color="#247044"
                disabled={busy}
                onPress={async () => {
                  if (busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const result = await testInt8Parity();

                    Alert.alert('Перевірка INT8', result.summary, [
                      { text: 'Закрити', style: 'cancel' },
                      {
                        text: 'Поділитися JSON',
                        onPress: () => {
                          Share.share({ message: result.json }).catch(
                            (error: unknown) => {
                              Alert.alert(
                                'Помилка поширення',
                                error instanceof Error ? error.message : String(error),
                              );
                            },
                          );
                        },
                      },
                    ]);
                  } catch (error: unknown) {
                    Alert.alert(
                      'Помилка перевірки',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <Text style={styles.resultTitle}>Модель для розпізнавання</Text>

              {MODEL_ORDER.map(modelId => {
                const config = MODELS[modelId];
                const selected = selectedModelId === modelId;
                const experimental = modelId === 'mobilenetv3small_int8';

                return (
                  <Button
                    key={modelId}
                    title={
                      `${selected ? '✓ ' : ''}${config.architecture} ${config.precision}` +
                      (experimental ? ' — експериментальна' : '')
                    }
                    color={selected ? '#247044' : '#59665C'}
                    disabled={busy}
                    onPress={() => {
                      if (busy || selectedModelId === modelId) {
                        return;
                      }

                      setSelectedModelId(modelId);
                      setRecognitionResult(null);
                    }}
                  />
                );
              })}

              <Text style={styles.note}>
                Вибір застосовується до кнопки «Розпізнати листок».
                Фото залишається, попередній результат очищається.
              </Text>
              {recognitionResult !== null && (
                <View style={styles.resultCard}>
                  <Text style={styles.resultTitle}>Останнє розпізнавання</Text>
                  <Text selectable style={styles.note}>
                    {recognitionResult.modelName}
                    {'\n\n'}
                    {recognitionResult.timingReport}
                  </Text>
                </View>
              )}
              <Button
                title="Перевірити Android-модуль"
                color="#247044"
                onPress={async () => {
                  try {
                    const message = await NativePhotoProcessor.ping();
                    Alert.alert('Успішно', message);
                  } catch (error) {
                    Alert.alert(
                      'Помилка',
                      error instanceof Error ? error.message : String(error),
                    );
                  }
                }}
              />
              <Button
                title="Перевірити фото через TFLite"
                color="#247044"
                disabled={busy || !photo?.uri}
                onPress={async () => {
                  const uri = photo?.uri;

                  if (!uri || busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const report = await testPhotoInference(uri);
                    Alert.alert('Результат перевірки фото', report);
                  } catch (error) {
                    Alert.alert(
                      'Помилка',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <Button
                title="Перевірити кути тестової картинки"
                color="#247044"
                disabled={busy || !photo?.uri}
                onPress={async () => {
                  const uri = photo?.uri;

                  if (!uri || busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const report = await testPhotoCorners(uri);
                    Alert.alert('Перевірка кутів', report);
                  } catch (error) {
                    Alert.alert(
                      'Помилка',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <Button
                title="Перевірити RGB 224×224"
                color="#247044"
                disabled={busy || !photo?.uri}
                onPress={async () => {
                  const uri = photo?.uri;

                  if (!uri || busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const report = await testPhotoInput224(uri);
                    Alert.alert('Перевірка входу моделі', report);
                  } catch (error) {
                    Alert.alert(
                      'Помилка',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <Button
                title="Завантаження: MobileNetV3Small FP32"
                color="#247044"
                disabled={busy}
                onPress={async () => {
                  if (busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const result = await benchmarkFirstModelLoad();

                    Alert.alert('Завантаження моделі', result.summary, [
                      { text: 'Закрити', style: 'cancel' },
                      {
                        text: 'Поділитися JSON',
                        onPress: () => {
                          Share.share({ message: result.json }).catch(
                            (error: unknown) => {
                              Alert.alert(
                                'Помилка поширення',
                                error instanceof Error ? error.message : String(error),
                              );
                            },
                          );
                        },
                      },
                    ]);
                  } catch (error: unknown) {
                    Alert.alert(
                      'Вимірювання не виконано',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <Button
                title="Повна обробка: MobileNetV3Small FP32"
                color="#247044"
                disabled={busy || !photo?.uri}
                onPress={async () => {
                  const uri = photo?.uri;

                  if (!uri || busy) {
                    return;
                  }

                  setBusy(true);

                  try {
                    const result = await benchmarkFullPhoto(uri);

                    Alert.alert('Вимірювання інференсу', result.summary, [
                      { text: 'Закрити', style: 'cancel' },
                      {
                        text: 'Поділитися JSON',
                        onPress: () => {
                          Share.share({ message: result.json }).catch((error: unknown) => {
                            Alert.alert(
                              'Не вдалося передати результати',
                              error instanceof Error ? error.message : String(error),
                            );
                          });
                        },
                      },
                    ]);
                  } catch (error) {
                    Alert.alert(
                      'Помилка',
                      error instanceof Error ? error.message : String(error),
                    );
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <TfliteTest />   </View>
          )}
          <Text style={styles.note}>
            Підтримувані культури: яблуня, перець і томат.
          </Text>
        </ScrollView>
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  screen: {
    flex: 1,
    backgroundColor: '#F5F8F4',
  },
  content: {
    padding: 20,
    gap: 20,
  },
  title: {
    fontSize: 28,
    fontWeight: '700',
    color: '#193D28',
  },
  description: {
    fontSize: 16,
    lineHeight: 24,
    color: '#37463C',
  },
  buttons: {
    gap: 12,
  },
  preview: {
    gap: 12,
  },
  image: {
    width: '100%',
    height: 320,
    backgroundColor: '#E6ECE5',
    borderRadius: 12,
  },
  placeholder: {
    height: 260,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#E6ECE5',
    borderRadius: 12,
  },
  note: {
    fontSize: 14,
    lineHeight: 21,
    color: '#59665C',
  },
  resultCard: {
    padding: 18,
    gap: 12,
    backgroundColor: '#FFFFFF',
    borderRadius: 16,
    borderWidth: 1,
    borderColor: '#D5E3D5',
  },
  resultTitle: {
    fontSize: 20,
    fontWeight: '700',
    color: '#193D28',
  },
  resultText: {
    fontSize: 16,
    lineHeight: 25,
    color: '#37463C',
  },
  researchTools: {
    gap: 16,
    paddingTop: 16,
    borderTopWidth: 1,
    borderTopColor: '#D5E3D5',
  },
});

export default App;