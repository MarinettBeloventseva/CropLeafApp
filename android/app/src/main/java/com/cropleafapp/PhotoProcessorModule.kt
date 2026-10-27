package com.cropleafapp

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.module.annotations.ReactModule
import kotlin.concurrent.thread

@ReactModule(name = PhotoProcessorModule.NAME)
class PhotoProcessorModule(
    reactContext: ReactApplicationContext
) : NativePhotoProcessorSpec(reactContext) {

    override fun getName(): String = NAME

    override fun ping(promise: Promise) {
        promise.resolve("Android-модуль обробки фото підключено")
    }

    override fun readRgb8(uri: String, promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
            promise.reject(
                "E_ANDROID_VERSION",
                "Ця реалізація обробки фото потребує Android 9 або новішого."
            )
            return
        }

        // Декодуємо фото поза основним потоком інтерфейсу.
        thread(name = "CropLeafPhotoProcessor") {
            try {
                val photoUri = Uri.parse(uri)

                require(
                    photoUri.scheme == "file" ||
                    photoUri.scheme == "content"
                ) {
                    "Очікується локальна адреса file:// або content://."
                }

                val source = ImageDecoder.createSource(
                    reactApplicationContext.contentResolver,
                    photoUri
                )

                val decoded = ImageDecoder.decodeBitmap(source) {
                    decoder, _, _ ->

                    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE)
                    decoder.setTargetColorSpace(
                        ColorSpace.get(ColorSpace.Named.SRGB)
                    )
                    decoder.setTargetSize(8, 8)
                }

                try {
                    // Білий фон для зображень із прозорістю.
                    val rgbBitmap = Bitmap.createBitmap(
                        8,
                        8,
                        Bitmap.Config.ARGB_8888
                    )

                    try {
                        val canvas = Canvas(rgbBitmap)
                        canvas.drawColor(Color.WHITE)
                        canvas.drawBitmap(decoded, 0f, 0f, null)

                        val pixels = IntArray(8 * 8)
                        rgbBitmap.getPixels(
                            pixels,
                            0,
                            8,
                            0,
                            0,
                            8,
                            8
                        )

                        val result = Arguments.createArray()

                        // Порядок: рядок за рядком, R, G, B для кожного пікселя.
                        for (pixel in pixels) {
                            result.pushDouble(Color.red(pixel) / 255.0)
                            result.pushDouble(Color.green(pixel) / 255.0)
                            result.pushDouble(Color.blue(pixel) / 255.0)
                        }

                        promise.resolve(result)
                    } finally {
                        rgbBitmap.recycle()
                    }
                } finally {
                    decoded.recycle()
                }
            } catch (error: Exception) {
                promise.reject(
                    "E_PHOTO_PROCESSING",
                    error.message ?: "Не вдалося обробити фото.",
                    error
                )
            }
        }
    }

        override fun readRgb224(uri: String, promise: Promise) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) {
            promise.reject(
                "E_ANDROID_VERSION",
                "Обробка фото потребує Android 9 або новішого."
            )
            return
        }

        thread(name = "CropLeafPhotoProcessor224") {
            try {
                val photoUri = Uri.parse(uri)

                require(
                    photoUri.scheme == "file" ||
                    photoUri.scheme == "content"
                ) {
                    "Очікується локальна адреса file:// або content://."
                }

                val source = ImageDecoder.createSource(
                    reactApplicationContext.contentResolver,
                    photoUri
                )

                // Декодуємо без попереднього зменшення розміру.
                val decoded = ImageDecoder.decodeBitmap(source) {
                    decoder, _, _ ->

                    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE)
                    decoder.setTargetColorSpace(
                        ColorSpace.get(ColorSpace.Named.SRGB)
                    )
                }

                try {
                    val width = decoded.width
                    val height = decoded.height
                    require(width > 0 && height > 0) {
                        "Некоректний розмір фотографії."
                    }

                    // RGB на білому фоні до масштабування.
                    val rgbBitmap = Bitmap.createBitmap(
                        width,
                        height,
                        Bitmap.Config.ARGB_8888
                    )

                    try {
                        val canvas = Canvas(rgbBitmap)
                        canvas.drawColor(Color.WHITE)

                        // Явний прямокутник усуває масштабування через density.
                        canvas.drawBitmap(
                            decoded,
                            null,
                            android.graphics.Rect(0, 0, width, height),
                            null
                        )

                        val outputSize = 224
                        val scaleX = width.toFloat() / outputSize.toFloat()
                        val scaleY = height.toFloat() / outputSize.toFloat()

                        // Читаємо лише два рядки за раз.
                        val upperRow = IntArray(width)
                        val lowerRow = IntArray(width)
                        val result = Arguments.createArray()

                        for (outY in 0 until outputSize) {
                            // Координати центрів пікселів, як у TF2 bilinear.
                            val sourceY =
                                (outY.toFloat() + 0.5f) * scaleY - 0.5f
                            val floorY = kotlin.math.floor(
                                sourceY.toDouble()
                            ).toInt()
                            val weightY = sourceY - floorY.toFloat()

                            val y0 = floorY.coerceIn(0, height - 1)
                            val y1 = (floorY + 1).coerceIn(0, height - 1)

                            rgbBitmap.getPixels(
                                upperRow, 0, width, 0, y0, width, 1
                            )
                            rgbBitmap.getPixels(
                                lowerRow, 0, width, 0, y1, width, 1
                            )

                            for (outX in 0 until outputSize) {
                                val sourceX =
                                    (outX.toFloat() + 0.5f) * scaleX - 0.5f
                                val floorX = kotlin.math.floor(
                                    sourceX.toDouble()
                                ).toInt()
                                val weightX = sourceX - floorX.toFloat()

                                val x0 = floorX.coerceIn(0, width - 1)
                                val x1 = (floorX + 1).coerceIn(0, width - 1)

                                val p00 = upperRow[x0]
                                val p01 = upperRow[x1]
                                val p10 = lowerRow[x0]
                                val p11 = lowerRow[x1]

                                // Зсуви 16, 8, 0 відповідають R, G, B.
                                for (channel in 0..2) {
                                    val shift = 16 - channel * 8

                                    val c00 = ((p00 ushr shift) and 255).toFloat()
                                    val c01 = ((p01 ushr shift) and 255).toFloat()
                                    val c10 = ((p10 ushr shift) and 255).toFloat()
                                    val c11 = ((p11 ushr shift) and 255).toFloat()

                                    val upper = c00 + (c01 - c00) * weightX
                                    val lower = c10 + (c11 - c10) * weightX
                                    val value =
                                        upper + (lower - upper) * weightY

                                    // Зберігаємо дробову частину; не ділимо на 255.
                                    result.pushDouble(
                                        value.coerceIn(0f, 255f).toDouble()
                                    )
                                }
                            }
                        }

                        promise.resolve(result)
                    } finally {
                        rgbBitmap.recycle()
                    }
                } finally {
                    decoded.recycle()
                }
            } catch (error: OutOfMemoryError) {
                promise.reject(
                    "E_PHOTO_MEMORY",
                    "Недостатньо пам’яті для декодування фотографії."
                )
            } catch (error: Exception) {
                promise.reject(
                    "E_PHOTO_PROCESSING",
                    error.message ?: "Не вдалося підготувати фото.",
                    error
                )
            }
        }
    }
    companion object {
        const val NAME = "NativePhotoProcessor"
    }
}