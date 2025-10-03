
package com.example.edgedevicecvapp

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import kotlin.system.measureTimeMillis
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.result.ActivityResultLauncher
import android.Manifest
import android.content.pm.PackageManager
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var imageView: ImageView
    private lateinit var btnSelectImage: Button
    private lateinit var btnRunInference: Button
    private lateinit var tvResult: TextView
    private lateinit var tvInferenceTime: TextView
    private lateinit var modelSpinner: Spinner

    private var selectedBitmap: Bitmap? = null
    private lateinit var tfLiteClassifier: TFLiteClassifier

    private val modelFiles = listOf(

        "human_model_float(1).tflite",
        "human_model_pruned_float.tflite",
        "human_model_pruned_quant.tflite",
        "human_model_quant.tflite"
    )

    private lateinit var resultLauncher: ActivityResultLauncher<Intent>

    private val REQUEST_CODE_STORAGE_PERMISSION = 102

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        btnSelectImage = findViewById(R.id.btnSelectImage)
        btnRunInference = findViewById(R.id.btnRunInference)
        tvResult = findViewById(R.id.tvResult)
        tvInferenceTime = findViewById(R.id.tvInferenceTime)
        modelSpinner = findViewById(R.id.modelSpinner)

        resultLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            if (result.resultCode == Activity.RESULT_OK) {
                val data: Intent? = result.data
                data?.data?.let { uri ->
                    contentResolver.openInputStream(uri)?.use { inputStream ->
                        selectedBitmap = BitmapFactory.decodeStream(inputStream)
                        imageView.setImageBitmap(selectedBitmap)
                        tvResult.text = "Result: "
                        tvInferenceTime.text = "Inference Time (FPS): "
                    }
                }
            }
        }

        tfLiteClassifier = TFLiteClassifier(this)

        setupSpinner()
        setupListeners()
        checkStoragePermission()
    }

    private fun setupSpinner() {
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, modelFiles)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        modelSpinner.adapter = adapter
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>, view: View?, position: Int, id: Long) {
                val selectedModel = modelFiles[position]
                Toast.makeText(this@MainActivity, "Loading $selectedModel...", Toast.LENGTH_SHORT).show()
                tfLiteClassifier.close() // Close previous model
                tfLiteClassifier.initialize(selectedModel)
                if (tfLiteClassifier.isInitialized) {
                    Toast.makeText(this@MainActivity, "Model loaded successfully.", Toast.LENGTH_SHORT).show()
                } else {
                    Toast.makeText(this@MainActivity, "Failed to load model.", Toast.LENGTH_LONG).show()
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>) {}
        }
    }

    private fun setupListeners() {
        btnSelectImage.setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
            resultLauncher.launch(intent)
        }

        btnRunInference.setOnClickListener {
            selectedBitmap?.let { bitmap ->
                if (tfLiteClassifier.isInitialized) {
                    runInference(bitmap)
                } else {
                    Toast.makeText(this, "Please select and wait for a model to load.", Toast.LENGTH_SHORT).show()
                }
            }?: Toast.makeText(this, "Please select an image first.", Toast.LENGTH_SHORT).show()
        }
    }

    private fun runInference(bitmap: Bitmap) {
        try {
            var result: Pair<String, Float>
            val time = measureTimeMillis {
                result = tfLiteClassifier.classify(bitmap)
            }
            val fps = 1000f / time
            tvResult.text = "Result: ${result.first} (Confidence: %.2f)".format(result.second)
            tvInferenceTime.text = "Inference Time: $time ms (FPS: %.2f)".format(fps)
        } catch (e: Exception) {
            Toast.makeText(this, "Inference failed: ${e.message}", Toast.LENGTH_LONG).show()
            e.printStackTrace()
        }
    }

    private fun checkStoragePermission() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.READ_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE), REQUEST_CODE_STORAGE_PERMISSION)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_STORAGE_PERMISSION) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                Toast.makeText(this, "Storage permission granted", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Storage permission denied. Cannot select images.", Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onDestroy() {
        tfLiteClassifier.close()
        super.onDestroy()
    }
}