package com.example.namazmateapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.example.namazmateapp.databinding.ActivityMainBinding
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService

    private var poseLandmarker: PoseLandmarker? = null
    private var handLandmarker: HandLandmarker? = null

    private var rakatCount = 0
    private var started = false
    private var sujoodCount = 0
    private var lastSujoodFrame = 0
    private var frameCounter = 0
    private val FRAME_GAP = 30
    private var status = "Raise hands for Takbeer..."

    companion object {
        private const val TAG = "SalahCounter"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()

        setupMediaPipe()

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS
            )
        }

        binding.resetButton.setOnClickListener {
            resetCounter()
        }
    }

    private fun setupMediaPipe() {
        try {
            // Setup Pose Landmarker
            val poseOptions = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("pose_landmarker_lite.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setMinPoseDetectionConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .build()

            poseLandmarker = PoseLandmarker.createFromOptions(this, poseOptions)

            // Setup Hand Landmarker
            val handOptions = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
                .setRunningMode(RunningMode.IMAGE)
                .setMinHandDetectionConfidence(0.5f)
                .setMinTrackingConfidence(0.5f)
                .setNumHands(2)
                .build()

            handLandmarker = HandLandmarker.createFromOptions(this, handOptions)

        } catch (e: Exception) {
            Log.e(TAG, "Error setting up MediaPipe", e)
            Toast.makeText(this, "MediaPipe setup failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor, SalahFrameAnalyzer())
                }

            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalyzer
                )
            } catch (exc: Exception) {
                Log.e(TAG, "Use case binding failed", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private inner class SalahFrameAnalyzer : ImageAnalysis.Analyzer {
        override fun analyze(imageProxy: ImageProxy) {
            try {
                val bitmap = imageProxyToBitmap(imageProxy)
                val mpImage = BitmapImageBuilder(bitmap).build()

                val poseResult = poseLandmarker?.detect(mpImage)
                val handResult = handLandmarker?.detect(mpImage)

                processResults(poseResult, handResult)

            } catch (e: Exception) {
                Log.e(TAG, "Error analyzing frame", e)
            } finally {
                imageProxy.close()
            }
        }
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)

        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 100, out)
        val imageBytes = out.toByteArray()

        return BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
    }

    private fun processResults(poseResult: PoseLandmarkerResult?, handResult: HandLandmarkerResult?) {
        frameCounter++

        // Add logging
        Log.d(TAG, "Frame: $frameCounter")
        Log.d(TAG, "Pose detected: ${poseResult?.landmarks()?.isNotEmpty()}")
        Log.d(TAG, "Hands detected: ${handResult?.landmarks()?.size ?: 0}")

        if (poseResult == null || poseResult.landmarks().isEmpty()) {
            Log.w(TAG, "No pose landmarks detected")
            runOnUiThread {
                status = "No person detected"
                updateUI()
            }
            return
        }

        val poseLandmarks = poseResult.landmarks()[0]
        Log.d(TAG, "Pose landmarks count: ${poseLandmarks.size}")

        if (!started) {
            if (detectTakbeer(handResult, poseLandmarks)) {
                started = true
                rakatCount = 0
                sujoodCount = 0
                lastSujoodFrame = 0
                status = "Started"
                Log.d(TAG, "TAKBEER DETECTED!")
            } else {
                status = "Raise hands for Takbeer..."
            }
        }

        if (started) {
            if (detectSujood(poseLandmarks, handResult) && frameCounter - lastSujoodFrame > FRAME_GAP) {
                sujoodCount++
                lastSujoodFrame = frameCounter
                Log.d(TAG, "SUJOOD DETECTED! Count: $sujoodCount")
            }

            if (sujoodCount == 2 && rakatCount < 4) {
                rakatCount++
                sujoodCount = 0
                status = "Rakat $rakatCount"
                Log.d(TAG, "RAKAT COMPLETE! Count: $rakatCount")
            }

            if (detectLeftSalam(poseLandmarks) && rakatCount > 0) {
                status = "Ended ($rakatCount Rakats)"
                started = false
                Log.d(TAG, "SALAM DETECTED!")
            }
        }

        runOnUiThread {
            updateUI()
        }
    }

    private fun detectTakbeer(handResult: HandLandmarkerResult?, poseLandmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>): Boolean {
        if (handResult == null || handResult.landmarks().isEmpty()) {
            Log.d(TAG, "Takbeer check: No hands detected")
            return false
        }

        val leftShoulder = poseLandmarks[11]
        val rightShoulder = poseLandmarks[12]

        Log.d(TAG, "Shoulder Y - Left: ${leftShoulder.y()}, Right: ${rightShoulder.y()}")

        var handsRaised = 0
        for (hand in handResult.landmarks()) {
            val wrist = hand[0]
            Log.d(TAG, "Wrist Y: ${wrist.y()}")

            // More lenient: hand above shoulder OR close to shoulder
            if (wrist.y() < leftShoulder.y() + 0.1f || wrist.y() < rightShoulder.y() + 0.1f) {
                handsRaised++
            }
        }

        Log.d(TAG, "Hands raised count: $handsRaised")

        // Accept if at least ONE hand is raised (more lenient)
        return handsRaised >= 1
    }

    private fun detectSujood(poseLandmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>, handResult: HandLandmarkerResult?): Boolean {
        val nose = poseLandmarks[0]
        val leftHip = poseLandmarks[23]
        val rightHip = poseLandmarks[24]
        val hipY = (leftHip.y() + rightHip.y()) / 2

        val noseDiff = nose.y() - hipY
        Log.d(TAG, "Sujood check - Nose Y: ${nose.y()}, Hip Y: $hipY, Diff: $noseDiff")

        // Check if nose is significantly lower than hips (person is bending down)
        if (noseDiff > 0.1f) {  // More lenient threshold
            Log.d(TAG, "Sujood position detected!")
            return true
        }

        return false
    }

    private fun detectLeftSalam(poseLandmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>): Boolean {
        val nose = poseLandmarks[0]
        val leftShoulder = poseLandmarks[11]
        val rightShoulder = poseLandmarks[12]
        val shoulderCenterX = (leftShoulder.x() + rightShoulder.x()) / 2

        val diff = nose.x() - shoulderCenterX
        Log.d(TAG, "Salam check - Nose X: ${nose.x()}, Shoulder Center X: $shoulderCenterX, Diff: $diff")

        // More lenient: turning head to either side
        return Math.abs(diff) > 0.05f
    }

    private fun updateUI() {
        binding.rakatCountText.text = "Rakats: $rakatCount"
        binding.statusText.text = status
    }

    private fun resetCounter() {
        rakatCount = 0
        started = false
        sujoodCount = 0
        lastSujoodFrame = 0
        status = "Raise hands for Takbeer..."
        frameCounter = 0
        updateUI()
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show()
                finish()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        poseLandmarker?.close()
        handLandmarker?.close()
    }
}