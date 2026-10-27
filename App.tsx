import React, { useEffect, useState } from 'react';
import {
  Alert,
  Pressable,
  ActivityIndicator,
  BackHandler,
  StatusBar,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  View,
  Share,
} from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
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

type Screen = 'recognition' | 'help' | 'research';

function ActionButton({
  title,
  onPress,
  disabled,
  color,
}: {
  title: string;
  onPress: () => void;
  disabled?: boolean;
  color?: string;
}) {
  const secondary = color === '#59665C' || color === '#666666';
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled: !!disabled }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [
        styles.action,
        secondary && styles.secondaryAction,
        disabled && styles.disabled,
        pressed && styles.pressed,
      ]}
    >
      <Text
        style={[styles.actionText, secondary && styles.secondaryActionText]}
      >
        {title}
      </Text>
    </Pressable>
  );
}

function LeafMark() {
  return (
    <View accessible={false} style={styles.leafCircle}>
      <View style={styles.leafShape} />
    </View>
  );
}

function App() {
  const [photo, setPhoto] = useState<Asset | null>(null);
  const [busy, setBusy] = useState(false);
  const [recognitionResult, setRecognitionResult] =
    useState<LeafRecognitionResult | null>(null);
  const [screen, setScreen] = useState<Screen>('recognition');
  useEffect(() => {
    const subscription = BackHandler.addEventListener(
      'hardwareBackPress',
      () => {
        if (busy) {
          return true;
        }
        if (screen !== 'recognition') {
          setScreen('recognition');
          return true;
        }
        return false;
      },
    );
    return () => subscription.remove();
  }, [screen, busy]);
  const [selectedModelId, setSelectedModelId] = useState<BenchmarkModelId>(
    'mobilenetv3small_fp32',
  );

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
        <StatusBar barStyle="dark-content" />
        <View style={styles.header}>
          <View style={styles.brandRow}>
            <View style={styles.brandDot} />
            <Text style={styles.title}>CropLeaf</Text>
          </View>
          <Text style={styles.offlineBadge}>Локально · офлайн</Text>
        </View>
        {busy && (
          <View style={styles.busyBar} accessibilityLiveRegion="polite">
            <ActivityIndicator color="#17634C" />
            <Text style={styles.note}>Виконується обробка…</Text>
          </View>
        )}
        <ScrollView key={screen} contentContainerStyle={styles.content}>
          {screen === 'recognition' && (
            <>
              <View style={styles.hero}>
                <Text style={styles.eyebrow}>ОДИН ЛИСТОК · ОДНЕ ФОТО</Text>
                <Text style={styles.heroTitle}>
                  Дізнайся більше{'\n'}про свій листок
                </Text>
                <Text style={styles.description}>
                  Сфотографуй листок яблуні, перцю або томату та отримай прогноз
                  моделі.
                </Text>
                <View style={styles.tags}>
                  <Text style={styles.tag}>Яблуня</Text>
                  <Text style={styles.tag}>Перець</Text>
                  <Text style={styles.tag}>Томат</Text>
                </View>
              </View>
              <Text style={styles.sectionTitle}>Додай фотографію</Text>
              <View style={styles.buttons}>
                <ActionButton
                  title="Зробити фото"
                  onPress={() => selectPhoto('camera')}
                  disabled={busy}
                  color="#247044"
                />
                <ActionButton
                  title="Вибрати з галереї"
                  onPress={() => selectPhoto('gallery')}
                  disabled={busy}
                  color="#59665C"
                />
              </View>

              {photo?.uri ? (
                <View style={styles.preview}>
                  <Image
                    source={{ uri: photo.uri }}
                    style={styles.image}
                    resizeMode="contain"
                    onError={() =>
                      Alert.alert('Помилка', 'Не вдалося відобразити фото.')
                    }
                  />
                  <ActionButton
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
                  <LeafMark />
                  <Text style={styles.resultTitle}>Почнемо з листка</Text>
                  <Text style={styles.placeholderText}>
                    Один чіткий листок, добре освітлення та простий фон
                  </Text>
                </View>
              )}

              <Text style={styles.note}>
                Активна модель: {MODELS[selectedModelId].architecture}{' '}
                {MODELS[selectedModelId].precision}
              </Text>

              {selectedModelId === 'mobilenetv3small_int8' && (
                <Text style={styles.note}>
                  Експериментальна модель: під час тестування виявлено значне
                  падіння точності. Використовується для дослідницького
                  порівняння.
                </Text>
              )}
              <ActionButton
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
                    {(recognitionResult.prediction.probability * 100).toFixed(
                      2,
                    )}
                    %
                  </Text>

                  <View style={styles.progressTrack}>
                    <View
                      style={[
                        styles.progressFill,
                        {
                          width: `${Math.max(0, Math.min(100, recognitionResult.prediction.probability * 100))}%`,
                        },
                      ]}
                    />
                  </View>
                  <Text style={styles.note}>
                    Це оцінка для пари «культура та стан» серед підтримуваних
                    класів, а не гарантія правильності чи відсоток ураження
                    листка.
                  </Text>

                  <Text style={styles.resultTitle}>Інші варіанти моделі</Text>

                  {recognitionResult.alternatives.map((item) => (
                    <Text key={item.classId} style={styles.resultText}>
                      {item.crop} — {item.condition}
                      {'\n'}
                      {(item.probability * 100).toFixed(2)}%
                    </Text>
                  ))}

                  <Text style={styles.note}>
                    Результат не є підтвердженим діагнозом. Застосунок підтримує
                    визначені класи яблуні, перцю й томату та не перевіряє, чи є
                    на фотографії листок.
                  </Text>
                </View>
              )}
            </>
          )}

          {screen === 'help' && (
            <>
              <Text style={styles.eyebrow}>КОРИСНО ЗНАТИ</Text>
              <Text style={styles.heroTitle}>
                Хороше фото —{'\n'}кращий початок
              </Text>
              <View style={styles.resultCard}>
                <Text style={styles.resultTitle}>Як фотографувати</Text>
                <Text style={styles.resultText}>
                  01 Обери один листок яблуні, перцю або томату.
                </Text>
                <Text style={styles.resultText}>
                  02 Розташуй його на простому фоні, щоб було видно весь листок.
                </Text>
                <Text style={styles.resultText}>
                  03 Уникай розмиття, різких тіней і відблисків.
                </Text>
              </View>
              <View style={styles.resultCard}>
                <Text style={styles.resultTitle}>Що означає результат</Text>
                <Text style={styles.resultText}>
                  Модель обирає один із 10 підтримуваних класів. Відсоток — її
                  оцінка впевненості для пари «культура та стан», а не точність
                  діагнозу чи площа ураження.
                </Text>
                <Text style={styles.note}>
                  Застосунок не перевіряє, чи є на фото листок. Для сторонніх
                  предметів і непідтримуваних культур він також може показати
                  впевнений, але неправильний прогноз.
                </Text>
              </View>
              <View style={styles.resultCard}>
                <Text style={styles.resultTitle}>
                  Межі дослідного застосунку
                </Text>
                <Text style={styles.resultText}>
                  На зовнішньому наборі Cropped-PlantDoc основна модель
                  MobileNetV3Small FP32 мала accuracy 33,58%. У реальних умовах
                  можливі помилки навіть за високої оцінки впевненості.
                </Text>
                <Text style={styles.note}>
                  Результат не є підтвердженим діагнозом. Розпізнавання
                  виконується локально, без обов’язкового інтернету.
                </Text>
              </View>
            </>
          )}

          {screen === 'research' && (
            <View style={styles.researchTools}>
              <Text style={styles.eyebrow}>ДОСЛІДНИЦЬКИЙ РЕЖИМ</Text>
              <Text style={styles.heroTitle}>Моделі та перевірки</Text>
              <Text style={styles.note}>
                Вибране фото зберігається при переході між екранами. Для
                перевірок зображення спочатку додай його на екрані «Листок».
              </Text>
              <ActionButton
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
                                error instanceof Error
                                  ? error.message
                                  : String(error),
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
              {MODEL_ORDER.map((modelId) => {
                const config = MODELS[modelId];
                const selected = selectedModelId === modelId;
                const experimental = modelId === 'mobilenetv3small_int8';

                return (
                  <ActionButton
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
                Вибір застосовується до кнопки «Розпізнати листок». Фото
                залишається, попередній результат очищається.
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
              <ActionButton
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
              <ActionButton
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
              <ActionButton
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
              <ActionButton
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
              <ActionButton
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
                                error instanceof Error
                                  ? error.message
                                  : String(error),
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
              <ActionButton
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
                          Share.share({ message: result.json }).catch(
                            (error: unknown) => {
                              Alert.alert(
                                'Не вдалося передати результати',
                                error instanceof Error
                                  ? error.message
                                  : String(error),
                              );
                            },
                          );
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
              {photo && (
                <View style={styles.resultCard}>
                  <Text style={styles.resultTitle}>Поточне фото</Text>
                  <Text selectable style={styles.note}>
                    {`Файл: ${photo.fileName ?? 'невідомо'}\n`}
                    {`Розмір: ${photo.width ?? '?'} × ${photo.height ?? '?'} пікселів\n`}
                    {`Обсяг: ${typeof photo.fileSize === 'number'
                      ? `${photo.fileSize} байтів`
                      : 'невідомо'
                      }\n`}
                    {`Тип: ${photo.type ?? 'невідомо'}`}
                  </Text>
                </View>
              )}
              <TfliteTest />{' '}
            </View>
          )}
          <Text style={styles.note}>
            Підтримувані культури: яблуня, перець і томат.
          </Text>
        </ScrollView>
        <View style={styles.navigation}>
          {(
            [
              ['recognition', 'Листок'],
              ['help', 'Довідка'],
              ['research', 'Дослідження'],
            ] as const
          ).map(([id, label]) => (
            <Pressable
              key={id}
              accessibilityRole="tab"
              accessibilityState={{ selected: screen === id, disabled: busy }}
              disabled={busy}
              onPress={() => setScreen(id)}
              style={({ pressed }) => [
                styles.navItem,
                screen === id && styles.navSelected,
                pressed && styles.pressed,
              ]}
            >
              <View
                style={[styles.navDot, screen === id && styles.navDotSelected]}
              />
              <Text
                style={[
                  styles.navText,
                  screen === id && styles.navTextSelected,
                ]}
              >
                {label}
              </Text>
            </Pressable>
          ))}
        </View>
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#F5F9F6' },
  header: {
    paddingHorizontal: 22,
    paddingVertical: 16,
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  brandRow: { flexDirection: 'row', gap: 8, alignItems: 'center' },
  brandDot: {
    width: 17,
    height: 23,
    backgroundColor: '#24775C',
    borderTopLeftRadius: 16,
    borderBottomRightRadius: 16,
  },
  title: {
    fontSize: 24,
    fontWeight: '800',
    color: '#163E31',
    letterSpacing: -0.8,
  },
  offlineBadge: {
    fontSize: 11,
    fontWeight: '600',
    color: '#376451',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 20,
    backgroundColor: '#E4F1E9',
  },
  content: { padding: 20, paddingTop: 8, paddingBottom: 28, gap: 18 },
  hero: { backgroundColor: '#DCEFE3', borderRadius: 26, padding: 24, gap: 16 },
  eyebrow: {
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 1.7,
    color: '#376C54',
  },
  heroTitle: {
    fontSize: 29,
    lineHeight: 35,
    fontWeight: '800',
    color: '#163E31',
    letterSpacing: -0.8,
  },
  description: { fontSize: 15, lineHeight: 23, color: '#476154' },
  tags: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  tag: {
    fontSize: 12,
    color: '#2E624A',
    backgroundColor: '#F4FAF5',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 20,
  },
  sectionTitle: { fontSize: 19, fontWeight: '700', color: '#183D30' },
  buttons: { gap: 10 },
  action: {
    minHeight: 52,
    backgroundColor: '#216B50',
    paddingHorizontal: 18,
    paddingVertical: 15,
    borderRadius: 17,
    alignItems: 'center',
    justifyContent: 'center',
  },
  actionText: {
    fontSize: 15,
    lineHeight: 21,
    fontWeight: '700',
    color: '#FFFFFF',
    textAlign: 'center',
  },
  secondaryAction: {
    backgroundColor: '#E8F0EB',
    borderWidth: 1,
    borderColor: '#D8E5DC',
  },
  secondaryActionText: { color: '#345C48' },
  pressed: { opacity: 0.75 },
  disabled: { opacity: 0.42 },
  preview: {
    gap: 12,
    padding: 10,
    borderRadius: 24,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E1EAE3',
  },
  image: {
    width: '100%',
    height: 300,
    backgroundColor: '#EFF4EF',
    borderRadius: 18,
  },
  placeholder: {
    minHeight: 230,
    padding: 24,
    gap: 15,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#FFFFFF',
    borderRadius: 24,
    borderWidth: 1,
    borderColor: '#D8E5DC',
    borderStyle: 'dashed',
  },
  placeholderText: {
    fontSize: 14,
    lineHeight: 21,
    color: '#6A7D70',
    textAlign: 'center',
  },
  leafCircle: {
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: '#E9F4EB',
    alignItems: 'center',
    justifyContent: 'center',
  },
  leafShape: {
    width: 29,
    height: 40,
    backgroundColor: '#63A579',
    borderTopLeftRadius: 28,
    borderBottomRightRadius: 28,
    transform: [{ rotate: '25deg' }],
  },
  leafStem: {
    position: 'absolute',
    width: 2,
    height: 35,
    top: 25,
    backgroundColor: '#2D6950',
    transform: [{ rotate: '25deg' }],
  },
  note: { fontSize: 13, lineHeight: 20, color: '#64766B' },
  resultCard: {
    padding: 22,
    gap: 12,
    backgroundColor: '#FFFFFF',
    borderRadius: 24,
    borderWidth: 1,
    borderColor: '#DBE8DE',
  },
  resultTitle: {
    fontSize: 20,
    lineHeight: 26,
    fontWeight: '700',
    color: '#193E30',
  },
  resultText: { fontSize: 16, lineHeight: 25, color: '#3F584B' },
  progressTrack: {
    height: 8,
    borderRadius: 4,
    backgroundColor: '#E4EFE7',
    overflow: 'hidden',
  },
  progressFill: { height: 8, backgroundColor: '#3A8C65', borderRadius: 4 },
  researchTools: { gap: 16 },
  busyBar: {
    paddingHorizontal: 20,
    paddingVertical: 10,
    gap: 10,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#E2F0E7',
  },
  navigation: {
    flexDirection: 'row',
    paddingHorizontal: 12,
    paddingVertical: 10,
    gap: 5,
    borderTopWidth: 1,
    borderTopColor: '#E1EAE3',
    backgroundColor: '#FFFFFF',
  },
  navItem: {
    flex: 1,
    minHeight: 55,
    paddingVertical: 9,
    paddingHorizontal: 3,
    gap: 6,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
  },
  navSelected: { backgroundColor: '#E5F1E8' },
  navDot: { width: 6, height: 6, borderRadius: 3, backgroundColor: '#CCD8D0' },
  navDotSelected: { backgroundColor: '#267553' },
  navText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#738278',
    textAlign: 'center',
  },
  navTextSelected: { color: '#245C41' },
});

export default App;
