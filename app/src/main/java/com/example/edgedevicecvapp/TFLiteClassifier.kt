package com.example.edgedevicecvapp

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.label.TensorLabel
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.tensorflow.lite.DataType


class TFLiteClassifier(private val context: Context) {

    private var interpreter: Interpreter? = null
    // Remove hardcoded labels as they don't match the model's output
    // private var labels = listOf("not_human", "human") // Hardcoded assuming binary classification for human detection

    // Add variable for number of classes
    private var numClasses: Int = 0

    var isInitialized = false
        private set

    private var inputImageWidth: Int = 0
    private var inputImageHeight: Int = 0
    private var modelInputSize: Int = 0
    private var inputDataType: DataType? = null

    fun initialize(modelName: String) {
        try {
            val model = loadModelFile(modelName)
            val options = Interpreter.Options()
            interpreter = Interpreter(model, options)

            // Read input shape from model
            val inputTensor = interpreter?.getInputTensor(0)
            inputDataType = inputTensor?.dataType()
            val inputShape = inputTensor?.shape()
            inputImageWidth = inputShape?.get(1) ?: 0
            inputImageHeight = inputShape?.get(2) ?: 0
            val numChannels = inputShape?.get(3) ?: 0
            val bytesPerChannel = when (inputDataType) {
                DataType.FLOAT32 -> 4
                DataType.UINT8, DataType.INT8 -> 1
                else -> throw IllegalArgumentException("Unsupported input data type: $inputDataType")
            }
            val batchSize = inputShape?.get(0) ?: 1
            modelInputSize = batchSize * inputImageWidth * inputImageHeight * numChannels * bytesPerChannel

            // Read output shape to determine numClasses
            val outputTensor = interpreter?.getOutputTensor(0)
            val outputShape = outputTensor?.shape()
            numClasses = outputShape?.get(1) ?: 1  // Assuming shape [1, numClasses]

            isInitialized = true
        } catch (e: Exception) {
            isInitialized = false
            e.printStackTrace()
        }
    }

    private fun loadModelFile(modelName: String): ByteBuffer {
        return FileUtil.loadMappedFile(context, modelName)
    }

    fun classify(bitmap: Bitmap): Pair<String, Float> {
        if (!isInitialized) return Pair("Model not initialized", 0.0f)

        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, inputImageWidth, inputImageHeight, true)
        val byteBuffer = convertBitmapToByteBuffer(resizedBitmap)

        val output = Array(1) { FloatArray(numClasses) }

        interpreter?.run(byteBuffer, output)

        val scores = output[0]
        val maxIndex = scores.indices.maxByOrNull { scores[it] } ?: -1
        return if (maxIndex != -1) Pair("Class $maxIndex", scores[maxIndex]) else Pair("Unknown", 0.0f)
    }

    private fun convertBitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(modelInputSize)
        byteBuffer.order(ByteOrder.nativeOrder())

        val pixels = IntArray(inputImageWidth * inputImageHeight)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        for (pixelValue in pixels) {
            val r = (pixelValue shr 16 and 0xFF)
            val g = (pixelValue shr 8 and 0xFF)
            val b = (pixelValue and 0xFF)

            when (inputDataType) {
                DataType.FLOAT32 -> {
                    byteBuffer.putFloat((r - 127.5f) / 127.5f)
                    byteBuffer.putFloat((g - 127.5f) / 127.5f)
                    byteBuffer.putFloat((b - 127.5f) / 127.5f)
                }
                DataType.UINT8 -> {
                    byteBuffer.put(r.toByte())
                    byteBuffer.put(g.toByte())
                    byteBuffer.put(b.toByte())
                }
                DataType.INT8 -> {
                    byteBuffer.put((r - 128).toByte())
                    byteBuffer.put((g - 128).toByte())
                    byteBuffer.put((b - 128).toByte())
                }
                else -> throw IllegalStateException("Unsupported data type")
            }
        }
        return byteBuffer
    }

    fun close() {
        interpreter?.close()
        interpreter = null
        isInitialized = false
    }
}
