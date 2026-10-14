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

    companion object {
        const val NAME = "NativePhotoProcessor"
    }
}