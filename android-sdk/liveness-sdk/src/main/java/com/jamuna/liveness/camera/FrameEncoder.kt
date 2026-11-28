package com.jamuna.liveness.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import androidx.core.graphics.scale

internal object FrameEncoder {
    /** Stream defaults: sharp enough for the server face-ROI quality gate. */
    const val STREAM_JPEG_QUALITY = 88
    const val STREAM_MAX_WIDTH = 720

    /** JPEG bytes → raw base64 (no data-URL prefix). */
    fun bitmapToJpegBase64(
        bitmap: Bitmap,
        quality: Int = STREAM_JPEG_QUALITY,
        maxWidth: Int = STREAM_MAX_WIDTH,
    ): String {
        val scaled = scaleDown(bitmap, maxWidth)
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, quality, out)
        if (scaled !== bitmap) scaled.recycle()
        return android.util.Base64.encodeToString(out.toByteArray(), android.util.Base64.NO_WRAP)
    }

    fun imageProxyToJpegBase64(
        image: ImageProxy,
        quality: Int = STREAM_JPEG_QUALITY,
        maxWidth: Int = STREAM_MAX_WIDTH,
    ): String? {
        val bitmap = imageProxyToBitmap(image) ?: return null
        return try {
            bitmapToJpegBase64(bitmap, quality, maxWidth)
        } finally {
            bitmap.recycle()
        }
    }

    private fun scaleDown(src: Bitmap, maxWidth: Int): Bitmap {
        if (src.width <= maxWidth) return src
        val ratio = maxWidth.toFloat() / src.width
        val h = (src.height * ratio).toInt().coerceAtLeast(1)
        return src.scale(maxWidth, h)
    }

    private fun rotate(bmp: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bmp
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        if (rotated !== bmp) bmp.recycle()
        return rotated
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        return try {
            val bmp = when (image.format) {
                ImageFormat.JPEG -> {
                    val buffer = image.planes[0].buffer
                    val bytes = ByteArray(buffer.remaining())
                    buffer.get(bytes)
                    BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return null
                }
                // CameraX's converter honours row/pixel strides of every plane.
                // The previous hand-rolled NV21 copy ignored them (chroma/row
                // artefacts on many devices) and round-tripped through an extra
                // JPEG encode, so every frame was compressed twice.
                ImageFormat.YUV_420_888 -> image.toBitmap()
                else -> return null
            }
            rotate(bmp, image.imageInfo.rotationDegrees)
        } catch (_: Exception) {
            null
        }
    }
}
