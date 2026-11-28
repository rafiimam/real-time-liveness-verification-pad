package com.jamuna.liveness.ui

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Size
import android.view.View
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import android.graphics.Color
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import com.jamuna.liveness.LivenessSdk
import com.jamuna.liveness.camera.FrameEncoder
import com.jamuna.liveness.databinding.ActivityLivenessBinding
import com.jamuna.liveness.model.LivenessRequest
import com.jamuna.liveness.model.LivenessResult
import com.jamuna.liveness.net.IdentityPrefetcher
import com.jamuna.liveness.net.LiveWsClient
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import androidx.core.graphics.toColorInt

class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {

    private lateinit var binding: ActivityLivenessBinding
    private lateinit var request: LivenessRequest

    private var imageCapture: ImageCapture? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var wsClient: LiveWsClient? = null

    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private var photoBase64: String? = null
    private var phase: Phase = Phase.PHOTO
    private val streaming = AtomicBoolean(false)
    private val lastFrameSentMs = AtomicLong(0)
    private val frameIntervalMs = 125L // ~8 fps
    private var maxFinishRunnable: Runnable? = null

    private var lastGuidance: FaceGuideChecker.Guidance? = null
    private var pendingGuidance: FaceGuideChecker.Guidance? = null
    private var pendingSince = 0L
    private var consecutiveOkFrames = 0
    private var isCapturing = false

    private enum class Phase { PHOTO, STREAMING, DONE }

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
    }

    @SuppressLint("SetTextI18n")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityLivenessBinding.inflate(layoutInflater)
        setContentView(binding.root)
        applyWindowInsets()

        val req = readRequest()
        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
            return
        }
        request = req
        applyRequestColors(req)

        binding.txtAccount.text = "A/C ${request.accountNumber}"
        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
        // No tap-to-start needed anymore — capture fires automatically once the
        // face is aligned (see updateGuidanceUi). The panel/button row is kept
        // for status text and progress only.
        binding.btnPrimary.visibility = View.GONE

        showGuide(null)
        setStatus("Position your full face in the oval")
        IdentityPrefetcher.prefetchAsync(req.baseUrl, req.apiKey, req.accountNumber)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    @Suppress("DEPRECATION")
    private fun readRequest(): LivenessRequest? {
        return if (Build.VERSION.SDK_INT >= 33) {
            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
        } else {
            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
        }
    }

    // =============== Colors (parametrized via LivenessRequest) ===============

    /**
     * Applies host-app-supplied colors (or the SDK's built-in defaults when not
     * provided) to the top bar, bottom panel, and camera preview background.
     * Also mirrors the top bar color onto the status bar, and the panel color
     * onto the nav bar, so there's no visual seam between system bars and the
     * app's own bars — same reasoning as the standard (non edge-to-edge) bar.
     */
    private fun applyRequestColors(req: LivenessRequest) {
        val topColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
        val panelColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
        val previewColor = req.previewColor ?: Color.TRANSPARENT
        val maskColor = req.maskColor ?: "#B30F1419".toColorInt()

        val textColor = req.textColor ?: Color.WHITE
        binding.txtBrand.setTextColor(textColor)
        binding.txtAccount.setTextColor(textColor)
        binding.btnClose.setColorFilter(textColor)
        binding.txtStatus.setTextColor(textColor)

        binding.topBar.setBackgroundColor(topColor)
        binding.panel.setBackgroundColor(panelColor)
        binding.previewView.setBackgroundColor(previewColor)
        binding.ovalOverlay.maskColor = maskColor

        @Suppress("DEPRECATION")
        window.statusBarColor = topColor
        @Suppress("DEPRECATION")
        window.navigationBarColor = topColor

        val controller = WindowCompat.getInsetsController(window, window.decorView)
        controller.isAppearanceLightNavigationBars = req.darkMode != 1
        controller.isAppearanceLightStatusBars = req.darkMode != 1
    }

    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============

    private var topBarBasePaddingTop = -1

    private fun applyWindowInsets() {
        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop

        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )

            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
            // padding still applies even with a "standard" opaque nav bar configured above.
            binding.panel.updatePadding(bottom = bars.bottom)
            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)

            insets
        }
    }

    // =============== Camera ===============

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            bindUseCases(provider)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindUseCases(provider: ProcessCameraProvider) {
        provider.unbindAll()
        val preview = Preview.Builder().build().also {
            it.surfaceProvider = binding.previewView.surfaceProvider
        }
        //binding.previewView.setBackgroundColor("#FF0E0B23".toColorInt())
        imageCapture = ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()
        imageAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(640, 480),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                        )
                    )
                    .build()
            )
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also { analysis ->
                analysis.setAnalyzer(cameraExecutor) { image ->
                    processFrame(image)
                }
            }

        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
        try {
            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
        } catch (_: Exception) {
            try {
                provider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
                )
            } catch (e2: Exception) {
                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
            }
        }
    }

    // =============== Frame processing (guidance + streaming) ===============

    private fun processFrame(image: ImageProxy) {
        val now = System.currentTimeMillis()

        // Face guidance (runs during PHOTO and STREAMING phases)
        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
            val ovalBounds = binding.ovalOverlay.ovalBounds
            val vw = binding.ovalOverlay.width
            val vh = binding.ovalOverlay.height
            if (vw > 0 && vh > 0) {
                // Restrict the search window to (roughly) where the oval is, so a bright
                // background doesn't dominate the centroid once the face leaves that area.
                val searchCx = ovalBounds.centerX() / vw
                val searchCy = ovalBounds.centerY() / vh
                val searchW = (ovalBounds.width() / vw) * 1.6f   // generous margin around the oval
                val searchH = (ovalBounds.height() / vh) * 1.6f

                val faceBox = detectFaceBox(image, searchCx, searchCy, searchW, searchH)
                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)

                if (guidance == FaceGuideChecker.Guidance.OK) {
                    consecutiveOkFrames++
                } else {
                    consecutiveOkFrames = 0
                }

                if (guidance != pendingGuidance) {
                    pendingGuidance = guidance
                    pendingSince = now
                }
                // Warnings appear promptly. Committing to OK (which triggers auto-capture)
                // needs a longer, genuinely sustained signal — since this is a brightness
                // heuristic (not real face detection), a single noisy/false-positive frame
                // must not be enough to fire an automatic capture.
                val holdMs = if (guidance == FaceGuideChecker.Guidance.OK) 900L else 150L
                val minOkFrames = 12
                val okStable = guidance != FaceGuideChecker.Guidance.OK || consecutiveOkFrames >= minOkFrames
                if (guidance != lastGuidance && now - pendingSince >= holdMs && okStable) {
                    lastGuidance = guidance
                    mainHandler.post { updateGuidanceUi(guidance) }
                }
            }
        }

        // Live frame streaming — sharper encode so Laplacian quality gate can pass
        // without lowering QUALITY_MIN_BLUR (was q68 @ 480, soft on iOS/Android).
        if (streaming.get() && phase == Phase.STREAMING) {
            val last = lastFrameSentMs.get()
            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 82, maxWidth = 640)
                image.close()
                if (!b64.isNullOrBlank()) {
                    wsClient?.sendFrame(b64, now)
                }
                return
            }
        }
        image.close()
    }

    /**
     * Heuristic face-box: looks at luminance center-of-mass within the expected
     * face area (the oval + margin), not the whole frame. Not real face detection —
     * this can be fooled by bright non-face objects and lighting changes.
     */
    private fun detectFaceBox(
        image: ImageProxy,
        searchCx: Float,
        searchCy: Float,
        searchW: Float,
        searchH: Float,
    ): FaceGuideChecker.FaceBox? {
        val w = image.width
        val h = image.height
        if (w == 0 || h == 0) return null

        val plane = image.planes.getOrNull(0) ?: return null
        val buffer = plane.buffer
        val rowStride = plane.rowStride
        if (buffer.remaining() < h * rowStride) return null

        // NOTE: analysis image X is un-mirrored (mirroring is applied to the
        // output centerX below), so convert the mirrored oval center back first.
        val unmirroredSearchCx = 1f - searchCx

        val halfW = (searchW / 2f).coerceIn(0.05f, 0.6f)
        val halfH = (searchH / 2f).coerceIn(0.05f, 0.6f)
        val xMin = ((unmirroredSearchCx - halfW).coerceIn(0f, 1f) * w).toInt()
        val xMax = ((unmirroredSearchCx + halfW).coerceIn(0f, 1f) * w).toInt()
        val yMin = ((searchCy - halfH).coerceIn(0f, 1f) * h).toInt()
        val yMax = ((searchCy + halfH).coerceIn(0f, 1f) * h).toInt()
        if (xMax <= xMin || yMax <= yMin) return null

        val gridCols = 8
        val gridRows = 10
        val cellW = ((xMax - xMin) / gridCols).coerceAtLeast(1)
        val cellH = ((yMax - yMin) / gridRows).coerceAtLeast(1)
        var totalLum = 0L
        var sumX = 0L
        var sumY = 0L
        var brightCells = 0

        for (r in 0 until gridRows) {
            for (c in 0 until gridCols) {
                val px = xMin + c * cellW + cellW / 2
                val py = yMin + r * cellH + cellH / 2
                if (px !in 0 until w || py !in 0 until h) continue
                val idx = py * rowStride + px
                if (idx >= buffer.limit()) continue
                val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
                if (lum > 90) {
                    totalLum += lum
                    sumX += lum * px
                    sumY += lum * py
                    brightCells++
                }
            }
        }

        // Require a solid, substantial cluster within the search window specifically —
        // this is what makes "face left the oval" register as NO_FACE reliably, and
        // (combined with the consecutive-frame gate in processFrame) keeps a stray
        // bright patch from ever being mistaken for a real face.
        val totalCells = gridCols * gridRows
        if (brightCells < totalCells * 0.5f || totalLum < 700) return null

        val cx = (sumX.toFloat() / totalLum) / w
        val cy = (sumY.toFloat() / totalLum) / h
        val approxFaceW = (brightCells.toFloat() / totalCells) * 1.8f
        val approxFaceH = approxFaceW * 1.3f

        // Mirror for front camera
        val mirroredCx = 1f - cx

        return FaceGuideChecker.FaceBox(
            centerX = mirroredCx,
            centerY = cy,
            width = approxFaceW.coerceIn(0.05f, 0.95f),
            height = approxFaceH.coerceIn(0.05f, 0.95f),
        )
    }

    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
        val msg = FaceGuideChecker.guidanceMessage(guidance)
        if (msg != null) {
            showGuide(msg)
            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
        } else {
            showGuide(null)
            binding.ovalOverlay.borderState =
                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
                else FaceOvalOverlayView.BorderState.IDLE

            // Face is aligned (guidance == OK) — auto-fire the capture instead of
            // waiting for a Start button tap.
            if (phase == Phase.PHOTO && !isCapturing) {
                takeReferencePhoto()
            }
        }
    }

    // =============== Photo & stream ===============

    private fun takeReferencePhoto() {
        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
            setStatus("Align your face first")
            return
        }
        val capture = imageCapture ?: return
        isCapturing = true
        setStatus("Capturing…")
        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
                image.close()
                mainHandler.post {
                    if (b64.isNullOrBlank()) {
                        isCapturing = false
                        setStatus("Capture failed — retrying…")
                        retryCaptureSoon()
                        return@post
                    }
                    photoBase64 = b64
                    beginLiveStream(b64)
                }
            }

            override fun onError(exception: ImageCaptureException) {
                mainHandler.post {
                    isCapturing = false
                    setStatus("Capture error, retrying…")
                    retryCaptureSoon()
                }
            }
        })
    }

    /** Automatically retries the capture shortly after a failure — no button tap required. */
    private fun retryCaptureSoon() {
        mainHandler.postDelayed({
            if (phase == Phase.PHOTO && !isCapturing && lastGuidance == FaceGuideChecker.Guidance.OK) {
                takeReferencePhoto()
            }
        }, 1000L)
    }

    private fun beginLiveStream(photoB64: String) {
        phase = Phase.STREAMING
        isCapturing = false
        binding.progress.visibility = View.GONE
        binding.ovalOverlay.progressVisible = true
        binding.ovalOverlay.progress = 0.05f
        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
        showGuide(null)
        setStatus("Connecting…")

        wsClient?.closeQuietly()
        val client = LiveWsClient(
            baseUrl = request.baseUrl,
            apiKey = request.apiKey,
            listener = this,
        )
        wsClient = client
        client.connectAndStart(
            accountNumber = request.accountNumber.trim(),
            photoJpegBase64 = photoB64,
            transactionAmount = request.transactionAmount,
            transactionId = request.transactionId,
        )
    }

    // =============== WS callbacks ===============

    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
        mainHandler.post {
            setStatus("Hold still…")
            streaming.set(true)
            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
            maxFinishRunnable = Runnable {
                if (phase == Phase.STREAMING) {
                    setStatus("Wrapping up…")
                    wsClient?.sendEnd()
                }
            }
            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
        }
    }

    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
        mainHandler.post {
            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
            binding.ovalOverlay.progress = pct / 100f
            if (canFinish && streaming.get()) {
                // Stop uploads immediately — server already has enough (same as web).
                streaming.set(false)
                maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
                setStatus("Checking…")
            } else {
                setStatus(if (canFinish) "Almost done…" else "Streaming · $frames...")
            }
        }
    }

    override fun onStatus(message: String) {
        mainHandler.post {
            setStatus(message)
            binding.ovalOverlay.progress = 0.96f
        }
    }

    override fun onResult(json: JSONObject) {
        mainHandler.post {
            streaming.set(false)
            phase = Phase.DONE
            binding.ovalOverlay.progress = 1f
            clearTimers()
            finishWith(parseResult(json))
        }
    }

    override fun onError(message: String) {
        mainHandler.post {
            streaming.set(false)
            phase = Phase.DONE
            clearTimers()
            finishWith(LivenessResult.Error(message))
        }
    }

    // =============== Helpers ===============

    private fun parseResult(json: JSONObject): LivenessResult {
        val approved = json.optBoolean("is_approved", false)
        val sessionId = json.optString("session_id").ifBlank { null }
        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
        val customerName = json.optString("customer_name").ifBlank { null }
        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
            json.optInt("cbs_faces_detected")
        } else null
        val reasons = mutableListOf<String>()
        json.optJSONArray("reason_codes")?.let { arr ->
            for (i in 0 until arr.length()) reasons += arr.optString(i)
        }
        val trust = json.optString("capture_trust").ifBlank { null }
        val raw = json.toString()
        return if (approved) {
            LivenessResult.Approved(
                sessionId,
                faceMatch,
                liveness,
                reasons,
                trust,
                raw,
                nidPhotoMatch,
                accountPhotoMatch,
                nidVerified,
                customerName,
                faceMatchProvider,
                cbsFacesDetected
            )
        } else {
            LivenessResult.Rejected(
                sessionId,
                faceMatch,
                liveness,
                reasons,
                trust,
                message = reasons.joinToString(", ").ifBlank { "Rejected" },
                rawJson = raw,
                nidPhotoMatch = nidPhotoMatch,
                accountPhotoMatch = accountPhotoMatch,
                nidVerified = nidVerified,
                customerName = customerName,
                faceMatchProvider = faceMatchProvider,
                cbsFacesDetected = cbsFacesDetected
            )
        }
    }

    private fun finishWith(result: LivenessResult) {
        streaming.set(false)
        clearTimers()
        wsClient?.closeQuietly()
        wsClient = null
        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
        val code = when (result) {
            is LivenessResult.Cancelled -> RESULT_CANCELED
            else -> RESULT_OK
        }
        setResult(code, data)
        finish()
    }

    private fun clearTimers() {
        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
        maxFinishRunnable = null
    }

    private fun showGuide(text: String?) {
        binding.txtGuide.apply {
            if (text.isNullOrBlank()) {
                visibility = View.GONE
                this.text = ""
            } else {
                visibility = View.VISIBLE
                this.text = text
            }
        }
    }

    private fun setStatus(text: String) {
        binding.txtStatus.text = text
    }

    override fun onDestroy() {
        clearTimers()
        streaming.set(false)
        wsClient?.closeQuietly()
        cameraExecutor.shutdown()
        cameraProvider?.unbindAll()
        super.onDestroy()
    }
}

//1

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.app.Activity
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.core.content.ContextCompat
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance = FaceGuideChecker.Guidance.NO_FACE
//    private var guidanceSuppressUntil = 0L
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        binding.btnPrimary.setOnClickListener {
//            when (phase) {
//                Phase.PHOTO -> takeReferencePhoto()
//                Phase.STREAMING -> Unit
//                Phase.DONE -> finish()
//            }
//        }
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//        binding.btnPrimary.text = "Start"
//
//        binding.panel.post {
//            binding.ovalOverlay.bottomReservePx = binding.panel.height.toFloat()
//        }
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val faceBox = detectFaceBox(image)
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//                if (guidance != lastGuidance && now > guidanceSuppressUntil) {
//                    lastGuidance = guidance
//                    guidanceSuppressUntil = now + 600
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        // Heuristic face-box: look at luminance center-of-mass in the upper portion.
//        // For production with ML Kit, replace this with FaceDetector.
//        val w = image.width
//        val h = image.height
//        if (w == 0 || h == 0) return null
//
//        val plane = image.planes.getOrNull(0) ?: return null
//        val buffer = plane.buffer
//        val rowStride = plane.rowStride
//        if (buffer.remaining() < h * rowStride) return null
//
//        // Sample a grid to find brightest region (proxy for face presence/position)
//        val gridCols = 8
//        val gridRows = 10
//        val cellW = w / gridCols
//        val cellH = h / gridRows
//        var totalLum = 0L
//        var sumX = 0L
//        var sumY = 0L
//        var brightCells = 0
//
//        for (r in 0 until gridRows) {
//            for (c in 0 until gridCols) {
//                val px = c * cellW + cellW / 2
//                val py = r * cellH + cellH / 2
//                val idx = py * rowStride + px
//                if (idx >= buffer.limit()) continue
//                val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
//                if (lum > 90) {
//                    totalLum += lum
//                    sumX += lum * px
//                    sumY += lum * py
//                    brightCells++
//                }
//            }
//        }
//
//        if (brightCells < 5 || totalLum < 500) return null
//
//        val cx = (sumX.toFloat() / totalLum) / w
//        val cy = (sumY.toFloat() / totalLum) / h
//        val approxFaceW = (brightCells.toFloat() / (gridCols * gridRows)) * 1.8f
//        val approxFaceH = approxFaceW * 1.3f
//
//        // Mirror for front camera
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = approxFaceW.coerceIn(0.05f, 0.95f),
//            height = approxFaceH.coerceIn(0.05f, 0.95f),
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        binding.btnPrimary.isEnabled = false
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        binding.btnPrimary.isEnabled = true
//                        setStatus("Capture failed — try again")
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    binding.btnPrimary.isEnabled = true
//                    setStatus("Capture error: ${exception.message}")
//                }
//            }
//        })
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        binding.btnPrimary.visibility = View.GONE
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> Activity.RESULT_CANCELED
//            else -> Activity.RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        super.onDestroy()
//    }
//}

//2

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.app.Activity
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance = FaceGuideChecker.Guidance.NO_FACE
//    private var guidanceSuppressUntil = 0L
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        WindowCompat.setDecorFitsSystemWindows(window, false)
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        binding.btnPrimary.setOnClickListener {
//            when (phase) {
//                Phase.PHOTO -> takeReferencePhoto()
//                Phase.STREAMING -> Unit
//                Phase.DONE -> finish()
//            }
//        }
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//        binding.btnPrimary.text = "Start"
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Window insets (notch / gesture nav safe area) ===============
//
//    private fun applyWindowInsets() {
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // Keep the action panel (Start button, etc.) clear of the nav bar / gesture
//            // area / bottom cutout by padding it instead of letting it sit flush at 0.
//            binding.panel.updatePadding(bottom = bars.bottom)
//
//            // Also keep the close button / top bar clear of a top cutout or status bar.
//            binding.btnClose.updatePadding(top = bars.top)
//
//            // Re-measure after the padding change lands, since it changes panel.height.
//            binding.panel.post {
//                binding.ovalOverlay.bottomReservePx = binding.panel.height.toFloat()
//            }
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val faceBox = detectFaceBox(image)
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//                if (guidance != lastGuidance && now > guidanceSuppressUntil) {
//                    lastGuidance = guidance
//                    guidanceSuppressUntil = now + 600
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        // Heuristic face-box: look at luminance center-of-mass in the upper portion.
//        // For production with ML Kit, replace this with FaceDetector.
//        val w = image.width
//        val h = image.height
//        if (w == 0 || h == 0) return null
//
//        val plane = image.planes.getOrNull(0) ?: return null
//        val buffer = plane.buffer
//        val rowStride = plane.rowStride
//        if (buffer.remaining() < h * rowStride) return null
//
//        // Sample a grid to find brightest region (proxy for face presence/position)
//        val gridCols = 8
//        val gridRows = 10
//        val cellW = w / gridCols
//        val cellH = h / gridRows
//        var totalLum = 0L
//        var sumX = 0L
//        var sumY = 0L
//        var brightCells = 0
//
//        for (r in 0 until gridRows) {
//            for (c in 0 until gridCols) {
//                val px = c * cellW + cellW / 2
//                val py = r * cellH + cellH / 2
//                val idx = py * rowStride + px
//                if (idx >= buffer.limit()) continue
//                val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
//                if (lum > 90) {
//                    totalLum += lum
//                    sumX += lum * px
//                    sumY += lum * py
//                    brightCells++
//                }
//            }
//        }
//
//        if (brightCells < 5 || totalLum < 500) return null
//
//        val cx = (sumX.toFloat() / totalLum) / w
//        val cy = (sumY.toFloat() / totalLum) / h
//        val approxFaceW = (brightCells.toFloat() / (gridCols * gridRows)) * 1.8f
//        val approxFaceH = approxFaceW * 1.3f
//
//        // Mirror for front camera
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = approxFaceW.coerceIn(0.05f, 0.95f),
//            height = approxFaceH.coerceIn(0.05f, 0.95f),
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        binding.btnPrimary.isEnabled = false
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        binding.btnPrimary.isEnabled = true
//                        setStatus("Capture failed — try again")
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    binding.btnPrimary.isEnabled = true
//                    setStatus("Capture error: ${exception.message}")
//                }
//            }
//        })
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        binding.btnPrimary.visibility = View.GONE
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> Activity.RESULT_CANCELED
//            else -> Activity.RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        super.onDestroy()
//    }
//}

//3

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance = FaceGuideChecker.Guidance.NO_FACE
//    private var guidanceSuppressUntil = 0L
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        setStandardNavigationBar()
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        binding.btnPrimary.setOnClickListener {
//            when (phase) {
//                Phase.PHOTO -> takeReferencePhoto()
//                Phase.STREAMING -> Unit
//                Phase.DONE -> finish()
//            }
//        }
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//        binding.btnPrimary.text = "Start"
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Standard (non edge-to-edge) navigation bar ===============
//
//    /**
//     * Uses a normal, opaque system navigation bar that matches the activity's dark
//     * theme, instead of a transparent/edge-to-edge bar. The system reserves its own
//     * space for it, so app content (like the Start button) is never drawn underneath.
//     */
//    private fun setStandardNavigationBar() {
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = "#0F1419".toColorInt()
//        @Suppress("DEPRECATION")
//        window.statusBarColor = "#0F1419".toColorInt()
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = false
//        controller.isAppearanceLightStatusBars = false
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            binding.panel.post {
//                binding.ovalOverlay.bottomReservePx = binding.panel.height.toFloat()
//            }
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val faceBox = detectFaceBox(image)
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//                if (guidance != lastGuidance && now > guidanceSuppressUntil) {
//                    lastGuidance = guidance
//                    guidanceSuppressUntil = now + 600
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        // Heuristic face-box: look at luminance center-of-mass in the upper portion.
//        // For production with ML Kit, replace this with FaceDetector.
//        val w = image.width
//        val h = image.height
//        if (w == 0 || h == 0) return null
//
//        val plane = image.planes.getOrNull(0) ?: return null
//        val buffer = plane.buffer
//        val rowStride = plane.rowStride
//        if (buffer.remaining() < h * rowStride) return null
//
//        // Sample a grid to find brightest region (proxy for face presence/position)
//        val gridCols = 8
//        val gridRows = 10
//        val cellW = w / gridCols
//        val cellH = h / gridRows
//        var totalLum = 0L
//        var sumX = 0L
//        var sumY = 0L
//        var brightCells = 0
//
//        for (r in 0 until gridRows) {
//            for (c in 0 until gridCols) {
//                val px = c * cellW + cellW / 2
//                val py = r * cellH + cellH / 2
//                val idx = py * rowStride + px
//                if (idx >= buffer.limit()) continue
//                val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
//                if (lum > 90) {
//                    totalLum += lum
//                    sumX += lum * px
//                    sumY += lum * py
//                    brightCells++
//                }
//            }
//        }
//
//        if (brightCells < 5 || totalLum < 500) return null
//
//        val cx = (sumX.toFloat() / totalLum) / w
//        val cy = (sumY.toFloat() / totalLum) / h
//        val approxFaceW = (brightCells.toFloat() / (gridCols * gridRows)) * 1.8f
//        val approxFaceH = approxFaceW * 1.3f
//
//        // Mirror for front camera
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = approxFaceW.coerceIn(0.05f, 0.95f),
//            height = approxFaceH.coerceIn(0.05f, 0.95f),
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        binding.btnPrimary.isEnabled = false
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        binding.btnPrimary.isEnabled = true
//                        setStatus("Capture failed — try again")
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    binding.btnPrimary.isEnabled = true
//                    setStatus("Capture error: ${exception.message}")
//                }
//            }
//        })
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        binding.btnPrimary.visibility = View.GONE
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> RESULT_CANCELED
//            else -> RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        super.onDestroy()
//    }
//}

//4

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.app.Activity
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import android.graphics.Color
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance = FaceGuideChecker.Guidance.NO_FACE
//    private var guidanceSuppressUntil = 0L
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        setStandardNavigationBar()
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        binding.btnPrimary.setOnClickListener {
//            when (phase) {
//                Phase.PHOTO -> takeReferencePhoto()
//                Phase.STREAMING -> Unit
//                Phase.DONE -> finish()
//            }
//        }
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//        binding.btnPrimary.text = "Start"
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Standard (non edge-to-edge) navigation bar ===============
//
//    /**
//     * Uses a normal, opaque system navigation bar that matches the activity's dark
//     * theme, instead of a transparent/edge-to-edge bar. The system reserves its own
//     * space for it, so app content (like the Start button) is never drawn underneath.
//     */
//    private fun setStandardNavigationBar() {
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = "#0F1419".toColorInt()
//        @Suppress("DEPRECATION")
//        window.statusBarColor = "#FF0E0B23".toColorInt()
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = false
//        controller.isAppearanceLightStatusBars = false
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val faceBox = detectFaceBox(image)
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//                if (guidance != lastGuidance && now > guidanceSuppressUntil) {
//                    lastGuidance = guidance
//                    guidanceSuppressUntil = now + 600
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//    val w = image.width
//    val h = image.height
//    if (w == 0 || h == 0) return null
//
//    val plane = image.planes.getOrNull(0) ?: return null
//    val buffer = plane.buffer
//    val rowStride = plane.rowStride
//    if (buffer.remaining() < h * rowStride) return null
//
//    // Increase grid resolution for better accuracy
//    val gridCols = 12
//    val gridRows = 14
//    val cellW = w / gridCols
//    val cellH = h / gridRows
//
//    var totalLum = 0L
//    var sumX = 0L
//    var sumY = 0L
//    var brightCells = 0
//    var maxLum = 0L
//    var minLum = Long.MAX_VALUE
//
//    for (r in 0 until gridRows) {
//        for (c in 0 until gridCols) {
//            val px = c * cellW + cellW / 2
//            val py = r * cellH + cellH / 2
//            val idx = py * rowStride + px
//            if (idx >= buffer.limit()) continue
//
//            val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
//
//            // Track brightness range
//            if (lum > 0) {
//                maxLum = maxOf(maxLum, lum)
//                minLum = minOf(minLum, lum)
//            }
//
//            // Use adaptive threshold based on overall brightness
//            if (lum > 70 && lum > maxLum * 0.25) { // Dynamic threshold
//                totalLum += lum
//                sumX += lum * px
//                sumY += lum * py
//                brightCells++
//            }
//        }
//    }
//
//    // More robust validation
//    val totalCells = gridCols * gridRows
//    val coverage = brightCells.toFloat() / totalCells
//
//    // Require minimum coverage and brightness
//    if (coverage < 0.08 || totalLum < 200 || brightCells < 8) {
//        return null
//    }
//
//    // Check if there's enough contrast (face vs background)
//    if (maxLum - minLum < 40) {
//        return null // Too uniform - likely no face or poor lighting
//    }
//
//    // Calculate center of mass
//    val cx = (sumX.toFloat() / totalLum) / w
//    val cy = (sumY.toFloat() / totalLum) / h
//
//    // Check if center is in a reasonable position (not at edges)
//    if (cx !in 0.1f..0.9f || cy < 0.1f || cy > 0.8f) {
//        return null // Face would be too close to edge
//    }
//
//    // Better size estimation
//    val approxFaceW = coverage * 1.5f
//    val approxFaceH = approxFaceW * 1.25f // More realistic aspect ratio
//
//    // Mirror for front camera
//    val mirroredCx = 1f - cx
//
//    return FaceGuideChecker.FaceBox(
//        centerX = mirroredCx.coerceIn(0.01f, 0.99f),
//        centerY = cy.coerceIn(0.01f, 0.99f),
//        width = approxFaceW.coerceIn(0.05f, 0.9f),
//        height = approxFaceH.coerceIn(0.05f, 0.9f),
//    )
//}
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        binding.btnPrimary.isEnabled = false
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        binding.btnPrimary.isEnabled = true
//                        setStatus("Capture failed — try again")
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    binding.btnPrimary.isEnabled = true
//                    setStatus("Capture error: ${exception.message}")
//                }
//            }
//        })
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        binding.btnPrimary.visibility = View.GONE
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> Activity.RESULT_CANCELED
//            else -> Activity.RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        super.onDestroy()
//    }
//}


//5

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.app.Activity
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance = FaceGuideChecker.Guidance.NO_FACE
//    private var pendingGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingSince = 0L
//    private var isCapturing = false
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        setStandardNavigationBar()
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        // No tap-to-start needed anymore — capture fires automatically once the
//        // face is aligned (see updateGuidanceUi). The panel/button row is kept
//        // for status text and progress only.
//        binding.btnPrimary.visibility = View.GONE
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Standard (non edge-to-edge) navigation bar ===============
//
//    /**
//     * Uses a normal, opaque system navigation bar that matches the activity's dark
//     * theme, instead of a transparent/edge-to-edge bar. The system reserves its own
//     * space for it, so app content (like the Start button) is never drawn underneath.
//     */
//    private fun setStandardNavigationBar() {
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = "#0F1419".toColorInt()
//        @Suppress("DEPRECATION")
//        window.statusBarColor = "#FF0E0B23".toColorInt()
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = false
//        controller.isAppearanceLightStatusBars = false
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        binding.previewView.setBackgroundColor("#FF0E0B23".toColorInt())
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                // Restrict the search window to (roughly) where the oval is, so a bright
//                // background doesn't dominate the centroid once the face leaves that area.
//                val searchCx = ovalBounds.centerX() / vw
//                val searchCy = ovalBounds.centerY() / vh
//                val searchW = (ovalBounds.width() / vw) * 1.6f   // generous margin around the oval
//                val searchH = (ovalBounds.height() / vh) * 1.6f
//
//                val faceBox = detectFaceBox(image, searchCx, searchCy, searchW, searchH)
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//
//                if (guidance != pendingGuidance) {
//                    pendingGuidance = guidance
//                    pendingSince = now
//                }
//                // Warnings should appear promptly; returning to OK needs a slightly
//                // longer hold so a single lucky frame doesn't flash "OK" and back.
//                val holdMs = if (guidance == FaceGuideChecker.Guidance.OK) 350L else 150L
//                if (guidance != lastGuidance && now - pendingSince >= holdMs) {
//                    lastGuidance = guidance
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    private fun detectFaceBox(
//        image: ImageProxy,
//        searchCx: Float,
//        searchCy: Float,
//        searchW: Float,
//        searchH: Float,
//    ): FaceGuideChecker.FaceBox? {
//        // Heuristic face-box: look at luminance center-of-mass within the expected
//        // face area (the oval + margin), not the whole frame. Scanning the whole
//        // frame let bright backgrounds dominate the centroid, so the box barely
//        // moved even when the face had actually left the oval.
//        // For production, replace this with ML Kit Face Detection for real accuracy.
//        val w = image.width
//        val h = image.height
//        if (w == 0 || h == 0) return null
//
//        val plane = image.planes.getOrNull(0) ?: return null
//        val buffer = plane.buffer
//        val rowStride = plane.rowStride
//        if (buffer.remaining() < h * rowStride) return null
//
//        // NOTE: analysis image X is un-mirrored (mirroring is applied to the
//        // output centerX below), so convert the mirrored oval center back first.
//        val unmirroredSearchCx = 1f - searchCx
//
//        val halfW = (searchW / 2f).coerceIn(0.05f, 0.6f)
//        val halfH = (searchH / 2f).coerceIn(0.05f, 0.6f)
//        val xMin = ((unmirroredSearchCx - halfW).coerceIn(0f, 1f) * w).toInt()
//        val xMax = ((unmirroredSearchCx + halfW).coerceIn(0f, 1f) * w).toInt()
//        val yMin = ((searchCy - halfH).coerceIn(0f, 1f) * h).toInt()
//        val yMax = ((searchCy + halfH).coerceIn(0f, 1f) * h).toInt()
//        if (xMax <= xMin || yMax <= yMin) return null
//
//        val gridCols = 8
//        val gridRows = 10
//        val cellW = ((xMax - xMin) / gridCols).coerceAtLeast(1)
//        val cellH = ((yMax - yMin) / gridRows).coerceAtLeast(1)
//        var totalLum = 0L
//        var sumX = 0L
//        var sumY = 0L
//        var brightCells = 0
//
//        for (r in 0 until gridRows) {
//            for (c in 0 until gridCols) {
//                val px = xMin + c * cellW + cellW / 2
//                val py = yMin + r * cellH + cellH / 2
//                if (px !in 0 until w || py !in 0 until h) continue
//                val idx = py * rowStride + px
//                if (idx >= buffer.limit()) continue
//                val lum = (buffer.get(idx).toInt() and 0xFF).toLong()
//                if (lum > 90) {
//                    totalLum += lum
//                    sumX += lum * px
//                    sumY += lum * py
//                    brightCells++
//                }
//            }
//        }
//
//        // Require a reasonably solid cluster within the search window specifically —
//        // this is what makes "face left the oval" actually register as NO_FACE now,
//        // instead of a distant bright wall or window keeping the centroid "valid".
//        val totalCells = gridCols * gridRows
//        if (brightCells < totalCells * 0.35f || totalLum < 500) return null
//
//        val cx = (sumX.toFloat() / totalLum) / w
//        val cy = (sumY.toFloat() / totalLum) / h
//        val approxFaceW = (brightCells.toFloat() / totalCells) * 1.8f
//        val approxFaceH = approxFaceW * 1.3f
//
//        // Mirror for front camera
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = approxFaceW.coerceIn(0.05f, 0.95f),
//            height = approxFaceH.coerceIn(0.05f, 0.95f),
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//
//            // Face is aligned (guidance == OK) — auto-fire the capture instead of
//            // waiting for a Start button tap.
//            if (phase == Phase.PHOTO && !isCapturing) {
//                takeReferencePhoto()
//            }
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        isCapturing = true
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        isCapturing = false
//                        setStatus("Capture failed — retrying…")
//                        retryCaptureSoon()
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    isCapturing = false
//                    setStatus("Capture error, retrying…")
//                    retryCaptureSoon()
//                }
//            }
//        })
//    }
//
//    /** Automatically retries the capture shortly after a failure — no button tap required. */
//    private fun retryCaptureSoon() {
//        mainHandler.postDelayed({
//            if (phase == Phase.PHOTO && !isCapturing && lastGuidance == FaceGuideChecker.Guidance.OK) {
//                takeReferencePhoto()
//            }
//        }, 1000L)
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        isCapturing = false
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> Activity.RESULT_CANCELED
//            else -> Activity.RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        super.onDestroy()
//    }
//}


//6

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.app.Activity
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.camera.core.ExperimentalGetImage
//import com.google.android.gms.tasks.Tasks
//import com.google.mlkit.vision.common.InputImage
//import com.google.mlkit.vision.face.FaceDetection
//import com.google.mlkit.vision.face.FaceDetectorOptions
//import java.util.concurrent.TimeUnit
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//@ExperimentalGetImage
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingSince = 0L
//    private var consecutiveOkFrames = 0
//    private var isCapturing = false
//
//    private val faceDetector by lazy {
//        FaceDetection.getClient(
//            FaceDetectorOptions.Builder()
//                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
//                .setMinFaceSize(0.15f)
//                .build()
//        )
//    }
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        setStandardNavigationBar()
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        // No tap-to-start needed anymore — capture fires automatically once the
//        // face is aligned (see updateGuidanceUi). The panel/button row is kept
//        // for status text and progress only.
//        binding.btnPrimary.visibility = View.GONE
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Standard (non edge-to-edge) navigation bar ===============
//
//    /**
//     * Uses a normal, opaque system navigation bar that matches the activity's dark
//     * theme, instead of a transparent/edge-to-edge bar. The system reserves its own
//     * space for it, so app content (like the Start button) is never drawn underneath.
//     */
//    private fun setStandardNavigationBar() {
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = "#0F1419".toColorInt()
//        @Suppress("DEPRECATION")
//        window.statusBarColor = "#FF0E0B23".toColorInt()
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = false
//        controller.isAppearanceLightStatusBars = false
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        binding.previewView.setBackgroundColor("#FF0E0B23".toColorInt())
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val faceBox = detectFaceBox(image)
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//
//                if (guidance == FaceGuideChecker.Guidance.OK) {
//                    consecutiveOkFrames++
//                } else {
//                    consecutiveOkFrames = 0
//                }
//
//                if (guidance != pendingGuidance) {
//                    pendingGuidance = guidance
//                    pendingSince = now
//                }
//                // Warnings appear promptly. Committing to OK (which triggers auto-capture)
//                // still asks for a short sustained confirmation — now that detection is
//                // real (ML Kit) rather than a brightness guess, this is just to avoid a
//                // single blink/head-turn frame firing capture, not to fight false positives.
//                val holdMs = if (guidance == FaceGuideChecker.Guidance.OK) 500L else 120L
//                val minOkFrames = 6
//                val okStable = guidance != FaceGuideChecker.Guidance.OK || consecutiveOkFrames >= minOkFrames
//                if (guidance != lastGuidance && now - pendingSince >= holdMs && okStable) {
//                    lastGuidance = guidance
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    /**
//     * Real face detection via ML Kit — replaces the old luminance-heuristic guess.
//     * Returns null when ML Kit finds no face at all (or times out this frame),
//     * which is what makes "face outside the box" reliably register as NO_FACE
//     * instead of occasionally reading a stray bright area as a face.
//     *
//     * Runs on the analyzer's background executor thread (never the main thread),
//     * so blocking briefly via Tasks.await() here is safe.
//     */
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        val mediaImage = image.image ?: return null
//        val rotation = image.imageInfo.rotationDegrees
//        val input = InputImage.fromMediaImage(mediaImage, rotation)
//
//        val faces = try {
//            Tasks.await(faceDetector.process(input), 250, TimeUnit.MILLISECONDS)
//        } catch (_: Exception) {
//            // Timeout or detector failure this frame — treat as "no confirmed face
//            // this frame" rather than crashing or blocking indefinitely.
//            return null
//        }
//        if (faces.isEmpty()) return null
//
//        // If more than one face is in frame, use the largest (closest) one.
//        val face = faces.maxByOrNull {
//            it.boundingBox.width().toLong() * it.boundingBox.height().toLong()
//        } ?: return null
//
//        // InputImage.fromMediaImage reports the bounding box in the ROTATED
//        // image's coordinate space, so swap width/height when rotation is 90/270.
//        val rotatedIs0or180 = rotation == 0 || rotation == 180
//        val imgW = if (rotatedIs0or180) image.width else image.height
//        val imgH = if (rotatedIs0or180) image.height else image.width
//        if (imgW <= 0 || imgH <= 0) return null
//
//        val box = face.boundingBox
//        val cx = (box.centerX().toFloat() / imgW).coerceIn(0f, 1f)
//        val cy = (box.centerY().toFloat() / imgH).coerceIn(0f, 1f)
//        val fw = (box.width().toFloat() / imgW).coerceIn(0.02f, 1f)
//        val fh = (box.height().toFloat() / imgH).coerceIn(0.02f, 1f)
//
//        // Mirror horizontally to match the front camera's mirrored preview display.
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = fw,
//            height = fh,
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//
//            // Face is aligned (guidance == OK) — auto-fire the capture instead of
//            // waiting for a Start button tap.
//            if (phase == Phase.PHOTO && !isCapturing) {
//                takeReferencePhoto()
//            }
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        isCapturing = true
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        isCapturing = false
//                        setStatus("Capture failed — retrying…")
//                        retryCaptureSoon()
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    isCapturing = false
//                    setStatus("Capture error, retrying…")
//                    retryCaptureSoon()
//                }
//            }
//        })
//    }
//
//    /** Automatically retries the capture shortly after a failure — no button tap required. */
//    private fun retryCaptureSoon() {
//        mainHandler.postDelayed({
//            if (phase == Phase.PHOTO && !isCapturing && lastGuidance == FaceGuideChecker.Guidance.OK) {
//                takeReferencePhoto()
//            }
//        }, 1000L)
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        isCapturing = false
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId, faceMatch, liveness, reasons, trust, raw,
//                nidPhotoMatch, accountPhotoMatch, nidVerified, customerName,
//                faceMatchProvider, cbsFacesDetected,
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId, faceMatch, liveness, reasons, trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected,
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> Activity.RESULT_CANCELED
//            else -> Activity.RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        faceDetector.close()
//        super.onDestroy()
//    }
//}

//7 Final version

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.camera.core.ExperimentalGetImage
//import com.google.android.gms.tasks.Tasks
//import com.google.mlkit.vision.common.InputImage
//import com.google.mlkit.vision.face.FaceDetection
//import com.google.mlkit.vision.face.FaceDetectorOptions
//import java.util.concurrent.TimeUnit
//import android.graphics.Color
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//@ExperimentalGetImage
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingSince = 0L
//    private var consecutiveOkFrames = 0
//    private var isCapturing = false
//
//    private val faceDetector by lazy {
//        FaceDetection.getClient(
//            FaceDetectorOptions.Builder()
//                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
//                .setMinFaceSize(0.15f)
//                .build()
//        )
//    }
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//        applyRequestColors(req)
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        // No tap-to-start needed anymore — capture fires automatically once the
//        // face is aligned (see updateGuidanceUi). The panel/button row is kept
//        // for status text and progress only.
//        binding.btnPrimary.visibility = View.GONE
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Colors (parametrized via LivenessRequest) ===============
//
//    /**
//     * Applies host-app-supplied colors (or the SDK's built-in defaults when not
//     * provided) to the top bar, bottom panel, and camera preview background.
//     * Also mirrors the top bar color onto the status bar, and the panel color
//     * onto the nav bar, so there's no visual seam between system bars and the
//     * app's own bars — same reasoning as the standard (non edge-to-edge) bar.
//     */
//    private fun applyRequestColors(req: LivenessRequest) {
//        val topColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
//        val panelColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
//        val previewColor = req.previewColor ?: Color.TRANSPARENT
//        val maskColor = req.maskColor ?: "#B30F1419".toColorInt()
//
//        val textColor = req.textColor ?: Color.WHITE;
//        binding.txtBrand.setTextColor(textColor);
//        binding.txtAccount.setTextColor(textColor);
//        binding.btnClose.setColorFilter(textColor);
//        binding.txtStatus.setTextColor(textColor);
//
//        binding.topBar.setBackgroundColor(topColor)
//        binding.panel.setBackgroundColor(panelColor)
//        binding.previewView.setBackgroundColor(previewColor)
//        binding.ovalOverlay.maskColor = maskColor
//
//        @Suppress("DEPRECATION")
//        window.statusBarColor = topColor
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = topColor
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = req.darkMode != 1
//        controller.isAppearanceLightStatusBars = req.darkMode != 1
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        //binding.previewView.setBackgroundColor("#FF0E0B23".toColorInt())
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val faceBox = detectFaceBox(image)
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//
//                if (guidance == FaceGuideChecker.Guidance.OK) {
//                    consecutiveOkFrames++
//                } else {
//                    consecutiveOkFrames = 0
//                }
//
//                if (guidance != pendingGuidance) {
//                    pendingGuidance = guidance
//                    pendingSince = now
//                }
//                // Warnings appear promptly. Committing to OK (which triggers auto-capture)
//                // still asks for a short sustained confirmation — now that detection is
//                // real (ML Kit) rather than a brightness guess, this is just to avoid a
//                // single blink/head-turn frame firing capture, not to fight false positives.
//                val holdMs = if (guidance == FaceGuideChecker.Guidance.OK) 500L else 120L
//                val minOkFrames = 6
//                val okStable = guidance != FaceGuideChecker.Guidance.OK || consecutiveOkFrames >= minOkFrames
//                if (guidance != lastGuidance && now - pendingSince >= holdMs && okStable) {
//                    lastGuidance = guidance
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    /**
//     * Real face detection via ML Kit — replaces the old luminance-heuristic guess.
//     * Returns null when ML Kit finds no face at all (or times out this frame),
//     * which is what makes "face outside the box" reliably register as NO_FACE
//     * instead of occasionally reading a stray bright area as a face.
//     *
//     * Runs on the analyzer's background executor thread (never the main thread),
//     * so blocking briefly via Tasks.await() here is safe.
//     */
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        val mediaImage = image.image ?: return null
//        val rotation = image.imageInfo.rotationDegrees
//        val input = InputImage.fromMediaImage(mediaImage, rotation)
//
//        val faces = try {
//            Tasks.await(faceDetector.process(input), 250, TimeUnit.MILLISECONDS)
//        } catch (_: Exception) {
//            // Timeout or detector failure this frame — treat as "no confirmed face
//            // this frame" rather than crashing or blocking indefinitely.
//            return null
//        }
//        if (faces.isEmpty()) return null
//
//        // If more than one face is in frame, use the largest (closest) one.
//        val face = faces.maxByOrNull {
//            it.boundingBox.width().toLong() * it.boundingBox.height().toLong()
//        } ?: return null
//
//        // InputImage.fromMediaImage reports the bounding box in the ROTATED
//        // image's coordinate space, so swap width/height when rotation is 90/270.
//        val rotatedIs0or180 = rotation == 0 || rotation == 180
//        val imgW = if (rotatedIs0or180) image.width else image.height
//        val imgH = if (rotatedIs0or180) image.height else image.width
//        if (imgW <= 0 || imgH <= 0) return null
//
//        val box = face.boundingBox
//        val cx = (box.centerX().toFloat() / imgW).coerceIn(0f, 1f)
//        val cy = (box.centerY().toFloat() / imgH).coerceIn(0f, 1f)
//        val fw = (box.width().toFloat() / imgW).coerceIn(0.02f, 1f)
//        val fh = (box.height().toFloat() / imgH).coerceIn(0.02f, 1f)
//
//        // Mirror horizontally to match the front camera's mirrored preview display.
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = fw,
//            height = fh,
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//
//            // Face is aligned (guidance == OK) — auto-fire the capture instead of
//            // waiting for a Start button tap.
//            if (phase == Phase.PHOTO && !isCapturing) {
//                takeReferencePhoto()
//            }
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        isCapturing = true
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        isCapturing = false
//                        setStatus("Capture failed — retrying…")
//                        retryCaptureSoon()
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    isCapturing = false
//                    setStatus("Capture error, retrying…")
//                    retryCaptureSoon()
//                }
//            }
//        })
//    }
//
//    /** Automatically retries the capture shortly after a failure — no button tap required. */
//    private fun retryCaptureSoon() {
//        mainHandler.postDelayed({
//            if (phase == Phase.PHOTO && !isCapturing && lastGuidance == FaceGuideChecker.Guidance.OK) {
//                takeReferencePhoto()
//            }
//        }, 1000L)
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        isCapturing = false
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId,
//                faceMatch,
//                liveness,
//                reasons,
//                trust,
//                raw,
//                nidPhotoMatch,
//                accountPhotoMatch,
//                nidVerified,
//                customerName,
//                faceMatchProvider,
//                cbsFacesDetected
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId,
//                faceMatch,
//                liveness,
//                reasons,
//                trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> RESULT_CANCELED
//            else -> RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        faceDetector.close()
//        super.onDestroy()
//    }
//}

//8

//package com.jamuna.liveness.ui
//
//import android.Manifest
//import android.annotation.SuppressLint
//import android.content.Intent
//import android.content.pm.PackageManager
//import android.os.Build
//import android.os.Bundle
//import android.os.Handler
//import android.os.Looper
//import android.util.Size
//import android.view.View
//import androidx.activity.result.contract.ActivityResultContracts
//import androidx.appcompat.app.AppCompatActivity
//import androidx.camera.core.CameraSelector
//import androidx.camera.core.ImageAnalysis
//import androidx.camera.core.ImageCapture
//import androidx.camera.core.ImageCaptureException
//import androidx.camera.core.ImageProxy
//import androidx.camera.core.Preview
//import androidx.camera.lifecycle.ProcessCameraProvider
//import androidx.camera.core.ExperimentalGetImage
//import com.google.android.gms.tasks.Tasks
//import com.google.mlkit.vision.common.InputImage
//import com.google.mlkit.vision.face.FaceDetection
//import com.google.mlkit.vision.face.FaceDetectorOptions
//import java.util.concurrent.TimeUnit
//import android.graphics.Color
//import androidx.core.content.ContextCompat
//import androidx.core.view.WindowCompat
//import androidx.core.view.WindowInsetsCompat
//import androidx.core.view.updatePadding
//import com.jamuna.liveness.LivenessSdk
//import com.jamuna.liveness.camera.FrameEncoder
//import com.jamuna.liveness.databinding.ActivityLivenessBinding
//import com.jamuna.liveness.model.LivenessRequest
//import com.jamuna.liveness.model.LivenessResult
//import com.jamuna.liveness.net.LiveWsClient
//import org.json.JSONObject
//import java.util.concurrent.Executors
//import java.util.concurrent.atomic.AtomicBoolean
//import java.util.concurrent.atomic.AtomicLong
//import androidx.core.graphics.toColorInt
//
//@ExperimentalGetImage
//class LivenessActivity : AppCompatActivity(), LiveWsClient.Listener {
//
//    private lateinit var binding: ActivityLivenessBinding
//    private lateinit var request: LivenessRequest
//
//    private var imageCapture: ImageCapture? = null
//    private var imageAnalysis: ImageAnalysis? = null
//    private var cameraProvider: ProcessCameraProvider? = null
//    private var wsClient: LiveWsClient? = null
//
//    private val cameraExecutor = Executors.newSingleThreadExecutor()
//    private val mainHandler = Handler(Looper.getMainLooper())
//
//    private var photoBase64: String? = null
//    private var phase: Phase = Phase.PHOTO
//    private val streaming = AtomicBoolean(false)
//    private val lastFrameSentMs = AtomicLong(0)
//    private val frameIntervalMs = 125L // ~8 fps
//    private var maxFinishRunnable: Runnable? = null
//
//    private var lastGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingGuidance: FaceGuideChecker.Guidance? = null
//    private var pendingSince = 0L
//    private var consecutiveOkFrames = 0
//    private var isCapturing = false
//
//    private val faceDetector by lazy {
//        FaceDetection.getClient(
//            FaceDetectorOptions.Builder()
//                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
//                .setMinFaceSize(0.15f)
//                .build()
//        )
//    }
//
//    private enum class Phase { PHOTO, STREAMING, DONE }
//
//    private val permissionLauncher = registerForActivityResult(
//        ActivityResultContracts.RequestPermission()
//    ) { granted ->
//        if (granted) startCamera() else finishWith(LivenessResult.Error("Camera permission denied"))
//    }
//
//    @SuppressLint("SetTextI18n")
//    override fun onCreate(savedInstanceState: Bundle?) {
//        super.onCreate(savedInstanceState)
//        binding = ActivityLivenessBinding.inflate(layoutInflater)
//        setContentView(binding.root)
//        applyWindowInsets()
//
//        val req = readRequest()
//        if (req == null || req.accountNumber.isBlank() || req.baseUrl.isBlank()) {
//            finishWith(LivenessResult.Error("Invalid LivenessRequest (baseUrl / accountNumber required)"))
//            return
//        }
//        request = req
//        applyRequestColors(req)
//
//        binding.txtAccount.text = "A/C ${request.accountNumber}"
//        binding.btnClose.setOnClickListener { finishWith(LivenessResult.Cancelled) }
//        // No tap-to-start needed anymore — capture fires automatically once the
//        // face is aligned (see updateGuidanceUi). The panel/button row is kept
//        // for status text and progress only.
//        binding.btnPrimary.visibility = View.GONE
//
//        showGuide(null)
//        setStatus("Position your full face in the oval")
//
//        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
//            == PackageManager.PERMISSION_GRANTED
//        ) {
//            startCamera()
//        } else {
//            permissionLauncher.launch(Manifest.permission.CAMERA)
//        }
//    }
//
//    @Suppress("DEPRECATION")
//    private fun readRequest(): LivenessRequest? {
//        return if (Build.VERSION.SDK_INT >= 33) {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST, LivenessRequest::class.java)
//        } else {
//            intent.getParcelableExtra(LivenessSdk.EXTRA_REQUEST)
//        }
//    }
//
//    // =============== Colors (parametrized via LivenessRequest) ===============
//
//    /**
//     * Applies host-app-supplied colors (or the SDK's built-in defaults when not
//     * provided) to the top bar, bottom panel, and camera preview background.
//     * Also mirrors the top bar color onto the status bar, and the panel color
//     * onto the nav bar, so there's no visual seam between system bars and the
//     * app's own bars — same reasoning as the standard (non edge-to-edge) bar.
//     */
//    private fun applyRequestColors(req: LivenessRequest) {
//        val topColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
//        val panelColor = req.navBarColor ?: "#FF0E0B23".toColorInt()
//        val previewColor = req.previewColor ?: Color.TRANSPARENT
//        val maskColor = req.maskColor ?: "#B30F1419".toColorInt()
//
//        val textColor = req.textColor ?: Color.WHITE;
//        binding.txtBrand.setTextColor(textColor);
//        binding.txtAccount.setTextColor(textColor);
//        binding.btnClose.setColorFilter(textColor);
//        binding.txtStatus.setTextColor(textColor);
//
//        binding.topBar.setBackgroundColor(topColor)
//        binding.panel.setBackgroundColor(panelColor)
//        binding.previewView.setBackgroundColor(previewColor)
//        binding.ovalOverlay.maskColor = maskColor
//
//        @Suppress("DEPRECATION")
//        window.statusBarColor = topColor
//        @Suppress("DEPRECATION")
//        window.navigationBarColor = topColor
//
//        val controller = WindowCompat.getInsetsController(window, window.decorView)
//        controller.isAppearanceLightNavigationBars = req.darkMode != 1
//        controller.isAppearanceLightStatusBars = req.darkMode != 1
//    }
//
//    // =============== Window insets (safety net for API 35+ enforced edge-to-edge) ===============
//
//    private var topBarBasePaddingTop = -1
//
//    private fun applyWindowInsets() {
//        if (topBarBasePaddingTop < 0) topBarBasePaddingTop = binding.topBar.paddingTop
//
//        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(binding.root) { _, insets ->
//            val bars = insets.getInsets(
//                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
//            )
//
//            // On API 35+, the system enforces edge-to-edge regardless of theme, so this
//            // padding still applies even with a "standard" opaque nav bar configured above.
//            binding.panel.updatePadding(bottom = bars.bottom)
//            binding.topBar.updatePadding(top = topBarBasePaddingTop + bars.top)
//
//            insets
//        }
//    }
//
//    // =============== Camera ===============
//
//    private fun startCamera() {
//        val future = ProcessCameraProvider.getInstance(this)
//        future.addListener({
//            val provider = future.get()
//            cameraProvider = provider
//            bindUseCases(provider)
//        }, ContextCompat.getMainExecutor(this))
//    }
//
//    private fun bindUseCases(provider: ProcessCameraProvider) {
//        provider.unbindAll()
//        val preview = Preview.Builder().build().also {
//            it.surfaceProvider = binding.previewView.surfaceProvider
//        }
//        //binding.previewView.setBackgroundColor("#FF0E0B23".toColorInt())
//        imageCapture = ImageCapture.Builder()
//            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
//            .build()
//        imageAnalysis = ImageAnalysis.Builder()
//            .setTargetResolution(Size(640, 480))
//            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
//            .build()
//            .also { analysis ->
//                analysis.setAnalyzer(cameraExecutor) { image ->
//                    processFrame(image)
//                }
//            }
//
//        val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
//        try {
//            provider.bindToLifecycle(this, cameraSelector, preview, imageCapture, imageAnalysis)
//        } catch (_: Exception) {
//            try {
//                provider.bindToLifecycle(
//                    this, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture, imageAnalysis
//                )
//            } catch (e2: Exception) {
//                finishWith(LivenessResult.Error("Cannot open camera: ${e2.message}"))
//            }
//        }
//    }
//
//    // =============== Frame processing (guidance + streaming) ===============
//
//    private fun processFrame(image: ImageProxy) {
//        val now = System.currentTimeMillis()
//
//        // Face guidance (runs during PHOTO and STREAMING phases)
//        if (phase == Phase.PHOTO || phase == Phase.STREAMING) {
//            val ovalBounds = binding.ovalOverlay.ovalBounds
//            val vw = binding.ovalOverlay.width
//            val vh = binding.ovalOverlay.height
//            if (vw > 0 && vh > 0) {
//                val faceBox = detectFaceBox(image)
//                val guidance = FaceGuideChecker.check(faceBox, ovalBounds, vw, vh)
//
//                if (guidance == FaceGuideChecker.Guidance.OK) {
//                    consecutiveOkFrames++
//                } else {
//                    consecutiveOkFrames = 0
//                }
//
//                if (guidance != pendingGuidance) {
//                    pendingGuidance = guidance
//                    pendingSince = now
//                }
//                // Warnings appear promptly. Committing to OK (which triggers auto-capture)
//                // still asks for a short sustained confirmation — now that detection is
//                // real (ML Kit) rather than a brightness guess, this is just to avoid a
//                // single blink/head-turn frame firing capture, not to fight false positives.
//                val holdMs = if (guidance == FaceGuideChecker.Guidance.OK) 500L else 120L
//                val minOkFrames = 6
//                val okStable = guidance != FaceGuideChecker.Guidance.OK || consecutiveOkFrames >= minOkFrames
//                if (guidance != lastGuidance && now - pendingSince >= holdMs && okStable) {
//                    lastGuidance = guidance
//                    mainHandler.post { updateGuidanceUi(guidance) }
//                }
//            }
//        }
//
//        // Live frame streaming
//        if (streaming.get() && phase == Phase.STREAMING) {
//            val last = lastFrameSentMs.get()
//            if (now - last >= frameIntervalMs && lastFrameSentMs.compareAndSet(last, now)) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image)
//                image.close()
//                if (!b64.isNullOrBlank()) {
//                    wsClient?.sendFrame(b64, now)
//                }
//                return
//            }
//        }
//        image.close()
//    }
//
//    /**
//     * Real face detection via ML Kit — replaces the old luminance-heuristic guess.
//     * Returns null when ML Kit finds no face at all (or times out this frame),
//     * which is what makes "face outside the box" reliably register as NO_FACE
//     * instead of occasionally reading a stray bright area as a face.
//     *
//     * Runs on the analyzer's background executor thread (never the main thread),
//     * so blocking briefly via Tasks.await() here is safe.
//     */
//    private fun detectFaceBox(image: ImageProxy): FaceGuideChecker.FaceBox? {
//        val mediaImage = image.image ?: return null
//        val rotation = image.imageInfo.rotationDegrees
//        val input = InputImage.fromMediaImage(mediaImage, rotation)
//
//        val faces = try {
//            Tasks.await(faceDetector.process(input), 250, TimeUnit.MILLISECONDS)
//        } catch (_: Exception) {
//            // Timeout or detector failure this frame — treat as "no confirmed face
//            // this frame" rather than crashing or blocking indefinitely.
//            return null
//        }
//        if (faces.isEmpty()) return null
//
//        // If more than one face is in frame, use the largest (closest) one.
//        val face = faces.maxByOrNull {
//            it.boundingBox.width().toLong() * it.boundingBox.height().toLong()
//        } ?: return null
//
//        // Use InputImage's OWN reported dimensions rather than guessing a
//        // width/height swap from rotationDegrees ourselves. Different devices/OEM
//        // camera stacks (e.g. some Samsung models) can report rotation/coordinate
//        // conventions inconsistently with what a manual swap assumes, which was
//        // silently corrupting the face box's aspect ratio on those devices.
//        // InputImage.getWidth()/getHeight() are guaranteed consistent with the
//        // coordinate system ML Kit actually used to compute the bounding box.
//        val imgW = input.width
//        val imgH = input.height
//        if (imgW <= 0 || imgH <= 0) return null
//
//        val box = face.boundingBox
//        val cx = (box.centerX().toFloat() / imgW).coerceIn(0f, 1f)
//        val cy = (box.centerY().toFloat() / imgH).coerceIn(0f, 1f)
//        val fw = (box.width().toFloat() / imgW).coerceIn(0.02f, 1f)
//        val fh = (box.height().toFloat() / imgH).coerceIn(0.02f, 1f)
//
//        // Mirror horizontally to match the front camera's mirrored preview display.
//        val mirroredCx = 1f - cx
//
//        return FaceGuideChecker.FaceBox(
//            centerX = mirroredCx,
//            centerY = cy,
//            width = fw,
//            height = fh,
//            // Real head-pose angles — used for the "look straight" check instead
//            // of an aspect-ratio guess. Populated by default (no extra detector
//            // mode/config needed), and correct regardless of device/rotation quirks.
//            headYawDeg = face.headEulerAngleY,
//            headRollDeg = face.headEulerAngleZ,
//        )
//    }
//
//    private fun updateGuidanceUi(guidance: FaceGuideChecker.Guidance) {
//        val msg = FaceGuideChecker.guidanceMessage(guidance)
//        if (msg != null) {
//            showGuide(msg)
//            binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.WARNING
//        } else {
//            showGuide(null)
//            binding.ovalOverlay.borderState =
//                if (phase == Phase.STREAMING) FaceOvalOverlayView.BorderState.ACTIVE
//                else FaceOvalOverlayView.BorderState.IDLE
//
//            // Face is aligned (guidance == OK) — auto-fire the capture instead of
//            // waiting for a Start button tap.
//            if (phase == Phase.PHOTO && !isCapturing) {
//                takeReferencePhoto()
//            }
//        }
//    }
//
//    // =============== Photo & stream ===============
//
//    private fun takeReferencePhoto() {
//        if (lastGuidance != FaceGuideChecker.Guidance.OK) {
//            setStatus("Align your face first")
//            return
//        }
//        val capture = imageCapture ?: return
//        isCapturing = true
//        setStatus("Capturing…")
//        capture.takePicture(cameraExecutor, object : ImageCapture.OnImageCapturedCallback() {
//            override fun onCaptureSuccess(image: ImageProxy) {
//                val b64 = FrameEncoder.imageProxyToJpegBase64(image, quality = 85, maxWidth = 960)
//                image.close()
//                mainHandler.post {
//                    if (b64.isNullOrBlank()) {
//                        isCapturing = false
//                        setStatus("Capture failed — retrying…")
//                        retryCaptureSoon()
//                        return@post
//                    }
//                    photoBase64 = b64
//                    beginLiveStream(b64)
//                }
//            }
//
//            override fun onError(exception: ImageCaptureException) {
//                mainHandler.post {
//                    isCapturing = false
//                    setStatus("Capture error, retrying…")
//                    retryCaptureSoon()
//                }
//            }
//        })
//    }
//
//    /** Automatically retries the capture shortly after a failure — no button tap required. */
//    private fun retryCaptureSoon() {
//        mainHandler.postDelayed({
//            if (phase == Phase.PHOTO && !isCapturing && lastGuidance == FaceGuideChecker.Guidance.OK) {
//                takeReferencePhoto()
//            }
//        }, 1000L)
//    }
//
//    private fun beginLiveStream(photoB64: String) {
//        phase = Phase.STREAMING
//        isCapturing = false
//        binding.progress.visibility = View.VISIBLE
//        binding.progress.progress = 5
//        binding.ovalOverlay.borderState = FaceOvalOverlayView.BorderState.ACTIVE
//        showGuide(null)
//        setStatus("Connecting…")
//
//        wsClient?.closeQuietly()
//        val client = LiveWsClient(
//            baseUrl = request.baseUrl,
//            apiKey = request.apiKey,
//            listener = this,
//        )
//        wsClient = client
//        client.connectAndStart(
//            accountNumber = request.accountNumber.trim(),
//            photoJpegBase64 = photoB64,
//            transactionAmount = request.transactionAmount,
//            transactionId = request.transactionId,
//        )
//    }
//
//    // =============== WS callbacks ===============
//
//    override fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double) {
//        mainHandler.post {
//            setStatus("Hold still…")
//            streaming.set(true)
//            maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//            maxFinishRunnable = Runnable {
//                if (phase == Phase.STREAMING) {
//                    setStatus("Wrapping up…")
//                    wsClient?.sendEnd()
//                }
//            }
//            mainHandler.postDelayed(maxFinishRunnable!!, (maxSeconds * 1000).toLong().coerceAtLeast(4000))
//        }
//    }
//
//    override fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long) {
//        mainHandler.post {
//            val pct = if (canFinish) 92 else (5 + (frames.coerceAtMost(40) * 2)).coerceAtMost(90)
//            binding.progress.progress = pct
//            setStatus(if (canFinish) "Almost done…" else "Recording · $frames")
//        }
//    }
//
//    override fun onStatus(message: String) {
//        mainHandler.post {
//            setStatus(message)
//            binding.progress.progress = 96
//        }
//    }
//
//    override fun onResult(json: JSONObject) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            binding.progress.progress = 100
//            clearTimers()
//            finishWith(parseResult(json))
//        }
//    }
//
//    override fun onError(message: String) {
//        mainHandler.post {
//            streaming.set(false)
//            phase = Phase.DONE
//            clearTimers()
//            finishWith(LivenessResult.Error(message))
//        }
//    }
//
//    // =============== Helpers ===============
//
//    private fun parseResult(json: JSONObject): LivenessResult {
//        val approved = json.optBoolean("is_approved", false)
//        val sessionId = json.optString("session_id").ifBlank { null }
//        val faceMatch = if (json.has("face_match")) json.optBoolean("face_match") else null
//        val liveness = if (json.has("liveness")) json.optBoolean("liveness") else null
//        val nidPhotoMatch = if (json.has("nid_photo_match")) json.optBoolean("nid_photo_match") else null
//        val accountPhotoMatch = if (json.has("account_photo_match")) json.optBoolean("account_photo_match") else null
//        val nidVerified = if (json.has("nid_verified")) json.optBoolean("nid_verified") else null
//        val customerName = json.optString("customer_name").ifBlank { null }
//        val faceMatchProvider = json.optString("face_match_provider").ifBlank { null }
//        val cbsFacesDetected = if (json.has("cbs_faces_detected") && !json.isNull("cbs_faces_detected")) {
//            json.optInt("cbs_faces_detected")
//        } else null
//        val reasons = mutableListOf<String>()
//        json.optJSONArray("reason_codes")?.let { arr ->
//            for (i in 0 until arr.length()) reasons += arr.optString(i)
//        }
//        val trust = json.optString("capture_trust").ifBlank { null }
//        val raw = json.toString()
//        return if (approved) {
//            LivenessResult.Approved(
//                sessionId,
//                faceMatch,
//                liveness,
//                reasons,
//                trust,
//                raw,
//                nidPhotoMatch,
//                accountPhotoMatch,
//                nidVerified,
//                customerName,
//                faceMatchProvider,
//                cbsFacesDetected
//            )
//        } else {
//            LivenessResult.Rejected(
//                sessionId,
//                faceMatch,
//                liveness,
//                reasons,
//                trust,
//                message = reasons.joinToString(", ").ifBlank { "Rejected" },
//                rawJson = raw,
//                nidPhotoMatch = nidPhotoMatch,
//                accountPhotoMatch = accountPhotoMatch,
//                nidVerified = nidVerified,
//                customerName = customerName,
//                faceMatchProvider = faceMatchProvider,
//                cbsFacesDetected = cbsFacesDetected
//            )
//        }
//    }
//
//    private fun finishWith(result: LivenessResult) {
//        streaming.set(false)
//        clearTimers()
//        wsClient?.closeQuietly()
//        wsClient = null
//        val data = Intent().putExtra(LivenessSdk.EXTRA_RESULT, result)
//        val code = when (result) {
//            is LivenessResult.Cancelled -> RESULT_CANCELED
//            else -> RESULT_OK
//        }
//        setResult(code, data)
//        finish()
//    }
//
//    private fun clearTimers() {
//        maxFinishRunnable?.let { mainHandler.removeCallbacks(it) }
//        maxFinishRunnable = null
//    }
//
//    private fun showGuide(text: String?) {
//        binding.txtGuide.apply {
//            if (text.isNullOrBlank()) {
//                visibility = View.GONE
//                this.text = ""
//            } else {
//                visibility = View.VISIBLE
//                this.text = text
//            }
//        }
//    }
//
//    private fun setStatus(text: String) {
//        binding.txtStatus.text = text
//    }
//
//    override fun onDestroy() {
//        clearTimers()
//        streaming.set(false)
//        wsClient?.closeQuietly()
//        cameraExecutor.shutdown()
//        cameraProvider?.unbindAll()
//        faceDetector.close()
//        super.onDestroy()
//    }
//}