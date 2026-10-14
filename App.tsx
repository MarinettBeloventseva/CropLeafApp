import React, { useState } from 'react';
import {
  Alert,
  Button,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  View,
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
} from './testPhotoInference';

function App() {
  const [photo, setPhoto] = useState<Asset | null>(null);
  const [busy, setBusy] = useState(false);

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
            saveToPhotos: false,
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

          {busy && <Text style={styles.note}>Отримання фото…</Text>}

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
              <Button
                title="Прибрати фото"
                onPress={() => setPhoto(null)}
                disabled={busy}
                color="#666666"
              />
            </View>
          ) : (
            <View style={styles.placeholder}>
              <Text style={styles.note}>Тут з’явиться вибране фото</Text>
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
          <TfliteTest />
          <Text style={styles.note}>
            Розпізнавання ще не підключено.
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
});

export default App;