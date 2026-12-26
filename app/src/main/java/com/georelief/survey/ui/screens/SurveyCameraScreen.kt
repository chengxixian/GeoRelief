package com.georelief.survey.ui.screens

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.ImageReader
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
import android.view.TextureView
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.filled.FlashAuto
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.LocationOn
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.georelief.survey.data.SlamCameraIntrinsics
import com.georelief.survey.data.SlamCaptureWriter
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.CameraAttitudeState
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.sensor.SlamImuRecorder
import com.georelief.survey.ui.SurveyViewModel
import com.georelief.survey.ui.components.RollingCountText
import com.georelief.survey.ui.components.pressScale
import com.georelief.survey.ui.theme.GeoMotion
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

private enum class CameraFlashMode(val label: String) {
    AUTO("自动"),
    ON("开启"),
    OFF("关闭")
}

private enum class CameraCaptureMode(val label: String) {
    PHOTO("定向拍照"),
    SLAM("SLAM 扫描")
}

private data class CameraHardwareInfo(
    val cameraId: String,
    val sensorOrientation: Int,
    val sensorRect: Rect?,
    val sensorWidthMm: Double?,
    val sensorHeightMm: Double?,
    val lensIntrinsicCalibration: FloatArray?,
    val lensDistortion: FloatArray?,
    val baseFocalMm: Double,
    val baseEq35Mm: Double,
    val minZoom: Float,
    val maxZoom: Float,
    val supportsZoomRatioControl: Boolean,
    val previewSize: Size,
    val captureSize: Size,
    val videoSize: Size,
    val zoomPresets: List<Float>
)

/**
 * Full-screen in-app Camera2 viewfinder that keeps GeoRelief in the foreground so GNSS,
 * Barometer, and RotationVector telemetry stay uninterrupted and bind directly to each photo
 * or synchronized KV-SLAM video scan.
 */
@Composable
fun SurveyCameraScreen(
    telemetryFlow: StateFlow<LiveTelemetry>,
    orientationFlow: StateFlow<CameraAttitudeState>,
    onSnapshotTelemetry: () -> LiveTelemetry,
    photoCount: Int,
    slamCount: Int = 0,
    onPrepareSlamTarget: suspend (Long) -> SurveyViewModel.PreparedSlamTarget? = { null },
    onSlamCaptureFinished: (
        SurveyViewModel.PreparedSlamTarget,
        Long,
        Int,
        Int,
        Int,
        SlamCaptureWriter.FinishStats
    ) -> Unit = { _, _, _, _, _, _ -> },
    onClose: () -> Unit,
    onPhotoCaptured: (
        jpegBytes: ByteArray,
        shutterTelemetry: LiveTelemetry,
        physicalFocalMm: Double?,
        equivFocal35mm: Double,
        shutterTimeMs: Long
    ) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val cs = MaterialTheme.colorScheme
    val scope = rememberCoroutineScope()
    val latestOnPhotoCaptured by rememberUpdatedState(onPhotoCaptured)
    val latestOnSnapshot by rememberUpdatedState(onSnapshotTelemetry)
    val latestOnPrepareSlam by rememberUpdatedState(onPrepareSlamTarget)
    val latestOnSlamFinished by rememberUpdatedState(onSlamCaptureFinished)

    val hwInfo = remember { queryBackCameraHardware(context) }
    var captureMode by remember { mutableStateOf(CameraCaptureMode.PHOTO) }
    var zoomRatio by remember { mutableFloatStateOf(1.0f) }
    var flashMode by remember { mutableStateOf(CameraFlashMode.AUTO) }
    var isCapturing by remember { mutableStateOf(false) }
    var isSlamRecording by remember { mutableStateOf(false) }
    var isSlamBusy by remember { mutableStateOf(false) }
    var slamElapsedSec by remember { mutableIntStateOf(0) }
    var slamSampleCount by remember { mutableIntStateOf(0) }
    var slamStartMs by remember { mutableLongStateOf(0L) }
    var activeSlamWriter by remember { mutableStateOf<SlamCaptureWriter?>(null) }
    var activeSlamTarget by remember { mutableStateOf<SurveyViewModel.PreparedSlamTarget?>(null) }
    var activeImuRecorder by remember { mutableStateOf<SlamImuRecorder?>(null) }
    var flashPulse by remember { mutableStateOf(false) }
    var cameraError by remember { mutableStateOf<String?>(null) }

    val flashOverlayAlpha by animateFloatAsState(
        targetValue = if (flashPulse) 0.55f else 0f,
        animationSpec = tween(durationMillis = 120),
        label = "shutterFlash"
    )
    val shutterInnerScale by animateFloatAsState(
        targetValue = if (isCapturing) 0.80f else if (isSlamRecording) 0.62f else 1f,
        animationSpec = GeoMotion.press(),
        label = "shutterScale"
    )
    val shutterInnerColor by animateColorAsState(
        targetValue = when {
            isSlamRecording -> Color(0xFFFF4D4F)
            captureMode == CameraCaptureMode.SLAM -> Color(0xFFFF6B6B)
            isCapturing -> Color(0xFF7AD7C0)
            else -> Color.White
        },
        animationSpec = GeoMotion.fade(),
        label = "shutterColor"
    )

    LaunchedEffect(flashPulse) {
        if (flashPulse) {
            delay(130L)
            flashPulse = false
        }
    }

    val controller = remember {
        Camera2SessionController(
            context = context,
            hwInfo = hwInfo,
            onError = { msg -> cameraError = msg }
        )
    }

    // 30 Hz synchronized GNSS + Barometer + 3D Attitude logger matching 30 FPS video 1:1
    // (paired with dedicated 100 Hz hardware-timestamped SlamImuRecorder in imu.jsonl!)
    LaunchedEffect(isSlamRecording, activeSlamWriter) {
        val writer = activeSlamWriter
        if (!isSlamRecording || writer == null) return@LaunchedEffect
        var count = 0
        while (isSlamRecording) {
            val snap = latestOnSnapshot()
            val orient = orientationFlow.value
            val nowMono = SystemClock.elapsedRealtimeNanos()
            val nowUtc = System.currentTimeMillis()
            writer.appendTelemetry(
                telemetry = snap,
                azimuthDeg = if (orient.isValid) orient.azimuthDeg else snap.cameraAzimuthDeg,
                pitchDeg = if (orient.isValid) orient.pitchDeg else snap.cameraPitchDeg,
                rollDeg = if (orient.isValid) orient.rollDeg else snap.cameraRollDeg,
                orientationValid = orient.isValid || snap.cameraOrientationValid,
                focalLengthMm = controller.currentActualFocalMm(),
                nowMonoNs = nowMono,
                nowUtcMs = nowUtc
            )
            count++
            slamSampleCount = count
            slamElapsedSec = ((nowUtc - slamStartMs) / 1000L).toInt().coerceAtLeast(0)
            delay(33L)
        }
    }

    fun finishActiveSlamScan() {
        val writer = activeSlamWriter
        val target = activeSlamTarget
        val imuRec = activeImuRecorder
        if (!isSlamRecording || writer == null || target == null || isSlamBusy) return
        isSlamBusy = true
        isSlamRecording = false
        val videoW = hwInfo?.videoSize?.width ?: 1280
        val videoH = hwInfo?.videoSize?.height ?: 720
        val started = slamStartMs
        controller.stopSlamRecording { ok ->
            val imuSamples = imuRec?.stop() ?: 0
            val ended = System.currentTimeMillis()
            val stats = writer.finish(
                endedAtMs = ended,
                width = videoW,
                height = videoH,
                fps = 30,
                imuSampleCount = imuSamples
            )
            activeSlamWriter = null
            activeSlamTarget = null
            activeImuRecorder = null
            isSlamBusy = false
            if (ok && stats.videoSizeBytes > 0L) {
                latestOnSlamFinished(target, started, videoW, videoH, 30, stats)
            } else {
                writer.abortAndCleanup()
                cameraError = "SLAM 扫描录制时间过短或编码失败，已取消"
            }
        }
    }

    DisposableEffect(controller) {
        controller.start()
        onDispose {
            if (isSlamRecording) {
                runCatching { controller.stopSlamRecordingSync() }
                runCatching { activeImuRecorder?.stop() }
                activeSlamWriter?.abortAndCleanup()
                activeSlamWriter = null
                activeSlamTarget = null
                activeImuRecorder = null
            }
            controller.release()
        }
    }

    LaunchedEffect(zoomRatio, flashMode, isSlamRecording) {
        if (!isSlamRecording) {
            controller.updateControls(zoomRatio, flashMode)
        }
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black)
    ) {
        // Camera2 Preview TextureView + pinch zoom (completely isolated from sensor recompositions!)
        AndroidView(
            factory = { ctx ->
                TextureView(ctx).also { tv ->
                    controller.attachTextureView(tv)
                }
            },
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(hwInfo, isSlamRecording) {
                    val minZ = hwInfo?.minZoom ?: 1f
                    val maxZ = min(hwInfo?.maxZoom ?: 5f, 10f)
                    detectTransformGestures { _, _, zoom, _ ->
                        if (!isSlamRecording && abs(zoom - 1f) > 0.005f) {
                            zoomRatio = (zoomRatio * zoom).coerceIn(minZ, maxZ)
                        }
                    }
                }
        )

        // Subtle shutter flash visual feedback
        if (flashOverlayAlpha > 0.01f) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.White.copy(alpha = flashOverlayAlpha))
            )
        }

        // Isolated artificial horizon HUD with emerald level-lock indicator
        CameraHorizonHud(
            orientationFlow = orientationFlow,
            modifier = Modifier.fillMaxSize()
        )

        // Top Bar: Close + Isolated Live Position/Altitude Pill + Flash
        Column(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                FilledTonalIconButton(
                    onClick = onClose,
                    shape = CircleShape,
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = Color.Black.copy(alpha = 0.56f),
                        contentColor = Color.White
                    ),
                    modifier = Modifier
                        .size(42.dp)
                        .pressScale()
                ) {
                    Icon(Icons.Default.Close, contentDescription = "关闭相机", modifier = Modifier.size(20.dp))
                }

                CameraTopTelemetryPill(telemetryFlow = telemetryFlow)

                FilledTonalIconButton(
                    onClick = {
                        flashMode = when (flashMode) {
                            CameraFlashMode.AUTO -> CameraFlashMode.ON
                            CameraFlashMode.ON -> CameraFlashMode.OFF
                            CameraFlashMode.OFF -> CameraFlashMode.AUTO
                        }
                    },
                    shape = CircleShape,
                    colors = IconButtonDefaults.filledTonalIconButtonColors(
                        containerColor = Color.Black.copy(alpha = 0.56f),
                        contentColor = Color.White
                    ),
                    modifier = Modifier
                        .size(42.dp)
                        .pressScale()
                ) {
                    val flashIcon = when (flashMode) {
                        CameraFlashMode.AUTO -> Icons.Default.FlashAuto
                        CameraFlashMode.ON -> Icons.Default.FlashOn
                        CameraFlashMode.OFF -> Icons.Default.FlashOff
                    }
                    Icon(flashIcon, contentDescription = "闪光灯: ${flashMode.label}", modifier = Modifier.size(20.dp))
                }
            }

            // Isolated Live 3D Shooting Orientation Pill
            val baseEq = hwInfo?.baseEq35Mm ?: 24.0
            val liveEq35 = baseEq * zoomRatio.toDouble()
            CameraOrientationPill(
                orientationFlow = orientationFlow,
                liveEq35 = liveEq35,
                modifier = Modifier.align(Alignment.CenterHorizontally)
            )

            if (isSlamRecording) {
                val mm = slamElapsedSec / 60
                val ss = slamElapsedSec % 60
                Surface(
                    color = Color(0xFFD92D20).copy(alpha = 0.88f),
                    shape = CircleShape,
                    modifier = Modifier.align(Alignment.CenterHorizontally)
                ) {
                    Text(
                        text = String.format(
                            Locale.US,
                            "● SLAM 扫描 %02d:%02d · %d 遥测 · 焦距已锁定",
                            mm,
                            ss,
                            slamSampleCount
                        ),
                        color = Color.White,
                        fontFamily = FontFamily.Monospace,
                        style = TextStyle(fontFeatureSettings = "tnum"),
                        fontWeight = FontWeight.Bold,
                        fontSize = 11.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)
                    )
                }
            }
        }

        cameraError?.let { err ->
            Surface(
                color = cs.errorContainer.copy(alpha = 0.92f),
                shape = RoundedCornerShape(18.dp),
                modifier = Modifier
                    .align(Alignment.Center)
                    .padding(horizontal = 24.dp)
            ) {
                Text(
                    text = err,
                    color = cs.onErrorContainer,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)
                )
            }
        }

        // Bottom Controls: Zoom/Focal Presets + Animated Shutter + Saved Photo Counter
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.48f))
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            // M3E Mode Selector Pill: Still Photo vs KV-SLAM Scan
            Surface(
                color = Color.Black.copy(alpha = 0.56f),
                shape = CircleShape
            ) {
                Row(
                    modifier = Modifier.padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CameraCaptureMode.entries.forEach { mode ->
                        val selected = captureMode == mode
                        val bg by animateColorAsState(
                            targetValue = if (selected) cs.primaryContainer else Color.Transparent,
                            animationSpec = GeoMotion.fade(),
                            label = "capModeBg_${mode.name}"
                        )
                        Surface(
                            color = bg,
                            shape = CircleShape,
                            modifier = Modifier
                                .clip(CircleShape)
                                .clickable(enabled = !isSlamRecording && !isSlamBusy) {
                                    captureMode = mode
                                }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    imageVector = if (mode == CameraCaptureMode.PHOTO) Icons.Default.PhotoCamera else Icons.Default.Videocam,
                                    contentDescription = null,
                                    tint = if (selected) cs.onPrimaryContainer else Color.White.copy(alpha = 0.8f),
                                    modifier = Modifier.size(14.dp)
                                )
                                Text(
                                    text = mode.label,
                                    color = if (selected) cs.onPrimaryContainer else Color.White.copy(alpha = 0.85f),
                                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                    fontSize = 11.sp
                                )
                            }
                        }
                    }
                }
            }

            val presets = hwInfo?.zoomPresets ?: listOf(1.0f, 2.0f)
            val baseEq = hwInfo?.baseEq35Mm ?: 24.0
            Surface(
                color = Color.Black.copy(alpha = 0.56f),
                shape = CircleShape
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    presets.forEach { preset ->
                        val active = abs(zoomRatio - preset) < 0.12f
                        val pillBg by animateColorAsState(
                            targetValue = if (active) Color(0xFFFFD54F) else Color.Transparent,
                            animationSpec = GeoMotion.fade(),
                            label = "zoomPillBg_$preset"
                        )
                        val pillScale by animateFloatAsState(
                            targetValue = if (active) 1.04f else 1f,
                            animationSpec = GeoMotion.pop(),
                            label = "zoomPillScale_$preset"
                        )
                        val eqMm = (baseEq * preset).roundToInt()
                        val zLabel = if (abs(preset - preset.roundToInt()) < 0.05f) {
                            "${preset.roundToInt()}×"
                        } else {
                            String.format(Locale.US, "%.1f×", preset)
                        }
                        Surface(
                            color = pillBg,
                            shape = CircleShape,
                            modifier = Modifier
                                .graphicsLayer {
                                    scaleX = pillScale
                                    scaleY = pillScale
                                }
                                .clip(CircleShape)
                                .clickable(enabled = !isSlamRecording) { zoomRatio = preset }
                        ) {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                            ) {
                                Text(
                                    text = zLabel,
                                    color = if (active) Color.Black else Color.White,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.Bold,
                                    fontSize = 12.sp
                                )
                                Text(
                                    text = "${eqMm}mm",
                                    color = if (active) Color.Black.copy(alpha = 0.78f) else Color.White.copy(alpha = 0.72f),
                                    fontFamily = FontFamily.Monospace,
                                    fontSize = 9.sp
                                )
                            }
                        }
                    }
                }
            }

            // Shutter Row
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    color = Color.White.copy(alpha = 0.16f),
                    shape = CircleShape,
                    modifier = Modifier.width(92.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = if (captureMode == CameraCaptureMode.SLAM) Icons.Default.Videocam else Icons.Default.PhotoLibrary,
                            contentDescription = null,
                            tint = Color.White,
                            modifier = Modifier.size(15.dp)
                        )
                        Spacer(Modifier.width(5.dp))
                        RollingCountText(
                            count = if (captureMode == CameraCaptureMode.SLAM) slamCount else photoCount,
                            suffix = if (captureMode == CameraCaptureMode.SLAM) "扫描" else "图",
                            color = Color.White,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }

                // Expressive Spring Camera Shutter / SLAM Scan Button
                val innerShape = if (isSlamRecording) RoundedCornerShape(10.dp) else CircleShape
                Box(
                    modifier = Modifier
                        .size(76.dp)
                        .clip(CircleShape)
                        .border(3.5.dp, Color.White, CircleShape)
                        .padding(6.dp)
                        .pressScale(enabled = !isCapturing && !isSlamBusy, pressedScale = 0.88f)
                        .graphicsLayer {
                            scaleX = shutterInnerScale
                            scaleY = shutterInnerScale
                        }
                        .clip(innerShape)
                        .background(shutterInnerColor)
                        .clickable(enabled = !isCapturing && !isSlamBusy) {
                            if (captureMode == CameraCaptureMode.PHOTO) {
                                isCapturing = true
                                flashPulse = true
                                val shutterTelemetry = latestOnSnapshot()
                                val shutterZoom = zoomRatio
                                val shutterTimeMs = System.currentTimeMillis()
                                val estEq35 = (hwInfo?.baseEq35Mm ?: 24.0) * shutterZoom.toDouble()
                                controller.captureStill(
                                    zoomRatio = shutterZoom,
                                    flashMode = flashMode
                                ) { bytes, actualFocalMm ->
                                    isCapturing = false
                                    if (bytes != null) {
                                        latestOnPhotoCaptured(
                                            bytes,
                                            shutterTelemetry,
                                            actualFocalMm ?: hwInfo?.baseFocalMm,
                                            estEq35,
                                            shutterTimeMs
                                        )
                                    }
                                }
                            } else if (isSlamRecording) {
                                finishActiveSlamScan()
                            } else {
                                val info = hwInfo ?: run {
                                    cameraError = "未检测到后置摄像头"
                                    return@clickable
                                }
                                isSlamBusy = true
                                cameraError = null
                                scope.launch {
                                    val startedMs = System.currentTimeMillis()
                                    val startedMono = SystemClock.elapsedRealtimeNanos()
                                    val target = latestOnPrepareSlam(startedMs)
                                    if (target == null) {
                                        isSlamBusy = false
                                        cameraError = "无法创建 SLAM 扫描目录"
                                        return@launch
                                    }
                                    val writer = SlamCaptureWriter(
                                        captureDir = target.captureDir,
                                        captureCode = target.captureCode,
                                        sessionId = target.session.id,
                                        originLat = target.session.originLat,
                                        originLon = target.session.originLon,
                                        startedAtMs = startedMs,
                                        startedMonoNs = startedMono
                                    )
                                    val recOrient = controller.computeVideoOrientationHint()
                                    val intrinsics = SlamCameraIntrinsics(
                                        captureCode = target.captureCode,
                                        sessionId = target.session.id,
                                        sessionName = target.session.name,
                                        originLat = target.session.originLat,
                                        originLon = target.session.originLon,
                                        videoWidth = info.videoSize.width,
                                        videoHeight = info.videoSize.height,
                                        fps = 30,
                                        sensorOrientationDeg = info.sensorOrientation,
                                        deviceOrientationDeg = controller.currentDeviceOrientationDeg(),
                                        videoRotationHintDeg = recOrient,
                                        focalLengthMm = controller.currentActualFocalMm() ?: info.baseFocalMm,
                                        equivFocal35mm = info.baseEq35Mm * zoomRatio.toDouble(),
                                        zoomRatio = zoomRatio.toDouble(),
                                        sensorWidthMm = info.sensorWidthMm,
                                        sensorHeightMm = info.sensorHeightMm,
                                        lensIntrinsicCalibration = info.lensIntrinsicCalibration,
                                        lensDistortion = info.lensDistortion,
                                        activeArrayWidth = info.sensorRect?.width(),
                                        activeArrayHeight = info.sensorRect?.height()
                                    )
                                    runCatching { writer.open(intrinsics) }.onFailure { err ->
                                        writer.abortAndCleanup()
                                        isSlamBusy = false
                                        cameraError = "初始化 SLAM 日志失败：${err.message}"
                                        return@launch
                                    }
                                    val imuRec = SlamImuRecorder(context, writer.imuFile)
                                    runCatching { imuRec.start() }
                                    activeSlamTarget = target
                                    activeSlamWriter = writer
                                    activeImuRecorder = imuRec
                                    slamStartMs = startedMs
                                    slamElapsedSec = 0
                                    slamSampleCount = 0
                                    controller.startSlamRecording(
                                        outputVideoFile = writer.videoFile,
                                        zoomRatio = zoomRatio,
                                        flashMode = flashMode,
                                        orientationHintDeg = recOrient,
                                        onRecorderStarted = { recMonoNs ->
                                            writer.markRecorderStarted(recMonoNs)
                                        },
                                        onFrameTimestamp = { frameMonoNs ->
                                            writer.recordVideoFrame(frameMonoNs)
                                        },
                                        onStarted = {
                                            isSlamBusy = false
                                            isSlamRecording = true
                                        },
                                        onFailed = { errMsg ->
                                            runCatching { imuRec.stop() }
                                            writer.abortAndCleanup()
                                            activeSlamWriter = null
                                            activeSlamTarget = null
                                            activeImuRecorder = null
                                            isSlamBusy = false
                                            isSlamRecording = false
                                            cameraError = errMsg
                                        }
                                    )
                                }
                            }
                        }
                )

                CameraLockStatusPill(
                    telemetryFlow = telemetryFlow,
                    isSlamMode = captureMode == CameraCaptureMode.SLAM
                )
            }
        }
    }
}

@Composable
private fun CameraHorizonHud(
    orientationFlow: StateFlow<CameraAttitudeState>,
    modifier: Modifier = Modifier
) {
    val orientation by orientationFlow.collectAsState()
    val smoothRoll by animateFloatAsState(
        targetValue = orientation.rollDeg.toFloat(),
        animationSpec = GeoMotion.snappy(),
        label = "horizonRoll"
    )
    val isLevel = orientation.isValid && abs(smoothRoll) <= 1.5f
    val horizonColor by animateColorAsState(
        targetValue = if (isLevel) Color(0xFF52F29D) else Color(0xFF40E8FF),
        animationSpec = GeoMotion.fade(),
        label = "horizonLevelColor"
    )

    Canvas(modifier = modifier) {
        val cx = size.width * 0.5f
        val cy = size.height * 0.46f
        val reticleColor = if (isLevel) Color(0xFF52F29D).copy(alpha = 0.90f) else Color.White.copy(alpha = 0.72f)
        val rollRad = Math.toRadians(-smoothRoll.toDouble())
        val levelHalf = 56f
        val dx = (cos(rollRad) * levelHalf).toFloat()
        val dy = (sin(rollRad) * levelHalf).toFloat()

        drawLine(
            color = horizonColor.copy(alpha = 0.88f),
            start = Offset(cx - dx, cy - dy),
            end = Offset(cx - dx * 0.36f, cy - dy * 0.36f),
            strokeWidth = if (isLevel) 3.6f else 3f,
            cap = StrokeCap.Round
        )
        drawLine(
            color = horizonColor.copy(alpha = 0.88f),
            start = Offset(cx + dx * 0.36f, cy + dy * 0.36f),
            end = Offset(cx + dx, cy + dy),
            strokeWidth = if (isLevel) 3.6f else 3f,
            cap = StrokeCap.Round
        )
        drawLine(reticleColor, Offset(cx - 12f, cy), Offset(cx + 12f, cy), strokeWidth = 2f)
        drawLine(reticleColor, Offset(cx, cy - 12f), Offset(cx, cy + 12f), strokeWidth = 2f)
    }
}

@Composable
private fun CameraTopTelemetryPill(telemetryFlow: StateFlow<LiveTelemetry>) {
    val telemetry by telemetryFlow.collectAsState()
    Surface(
        color = Color.Black.copy(alpha = 0.62f),
        shape = RoundedCornerShape(20.dp),
        border = BorderStroke(1.dp, Color.White.copy(alpha = 0.16f))
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(
                Icons.Default.LocationOn,
                contentDescription = null,
                tint = if (telemetry.hasGnssFix) Color(0xFF7AD7C0) else Color(0xFFFFB74D),
                modifier = Modifier.size(15.dp)
            )
            Column {
                val coordStr = if (telemetry.hasGnssFix) {
                    String.format(Locale.US, "%.6f°, %.6f°", telemetry.latitude, telemetry.longitude)
                } else {
                    "等待卫星定位 (${telemetry.constellations.usedInFix}/${telemetry.constellations.totalVisible}星)"
                }
                val altStr = if (telemetry.hasValidAltitude) {
                    String.format(
                        Locale.US,
                        "海拔 %.2fm (±H%.1fm ±V%.2fm)",
                        telemetry.fusedAltM,
                        telemetry.hAccuracyM,
                        telemetry.fusedVUncertaintyM
                    )
                } else {
                    "等待海拔校准"
                }
                Text(
                    text = coordStr,
                    color = Color.White,
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 11.sp
                )
                Text(
                    text = altStr,
                    color = Color(0xFFB2EBE0),
                    fontFamily = FontFamily.Monospace,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    fontSize = 10.sp
                )
            }
        }
    }
}

@Composable
private fun CameraOrientationPill(
    orientationFlow: StateFlow<CameraAttitudeState>,
    liveEq35: Double,
    modifier: Modifier = Modifier
) {
    val orientation by orientationFlow.collectAsState()
    Surface(
        color = Color.Black.copy(alpha = 0.56f),
        shape = CircleShape,
        modifier = modifier
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Icon(Icons.Default.Explore, contentDescription = null, tint = Color(0xFF40E8FF), modifier = Modifier.size(14.dp))
            val dirText = if (orientation.isValid) {
                "${orientation.directionLabel} · ${OrientationMath.formatPitchSummary(orientation.pitchDeg)}"
            } else {
                "姿态初始化中…"
            }
            Text(
                text = "$dirText · 等效 ${String.format(Locale.US, "%.0f", liveEq35)}mm",
                color = Color.White,
                fontFamily = FontFamily.Monospace,
                style = TextStyle(fontFeatureSettings = "tnum"),
                fontSize = 11.sp
            )
        }
    }
}

@Composable
private fun CameraLockStatusPill(
    telemetryFlow: StateFlow<LiveTelemetry>,
    isSlamMode: Boolean = false
) {
    val telemetry by telemetryFlow.collectAsState()
    Surface(
        color = Color.White.copy(alpha = 0.14f),
        shape = RoundedCornerShape(14.dp),
        modifier = Modifier.width(92.dp)
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 6.dp)
        ) {
            Text(
                if (isSlamMode) "GNSS 锚定" else "经纬命名",
                color = Color.White.copy(alpha = 0.72f),
                fontSize = 9.sp
            )
            Text(
                text = if (telemetry.hasGnssFix) "已锁定" else if (isSlamMode) "纯视觉" else "待定位",
                color = if (telemetry.hasGnssFix) Color(0xFF7AD7C0) else Color(0xFFFFB74D),
                fontWeight = FontWeight.SemiBold,
                fontSize = 11.sp
            )
        }
    }
}

private fun queryBackCameraHardware(context: Context): CameraHardwareInfo? {
    return runCatching {
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        for (camId in cm.cameraIdList) {
            val chars = cm.getCameraCharacteristics(camId)
            if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue

            val sensorOrient = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
            val sensorRect = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val sensorSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val focalLengths = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
            val baseFocal = focalLengths?.firstOrNull()?.toDouble() ?: 6.8
            val baseEq35 = if (sensorSize != null && sensorSize.width > 0.5f && sensorSize.height > 0.5f) {
                OrientationMath.equivalent35mmFocalLength(
                    physicalFocalMm = baseFocal,
                    sensorWidthMm = sensorSize.width.toDouble(),
                    sensorHeightMm = sensorSize.height.toDouble(),
                    zoomRatio = 1.0
                )
            } else {
                24.0
            }

            var minZoom = 1.0f
            var maxZoom = chars.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM) ?: 4.0f
            var supportsZoomControl = false
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val range = chars.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
                if (range != null) {
                    minZoom = range.lower
                    maxZoom = range.upper
                    supportsZoomControl = true
                }
            }

            val presets = buildList {
                if (minZoom <= 0.65f) add((minZoom * 10f).roundToInt() / 10f)
                add(1.0f)
                if (maxZoom >= 2.0f) add(2.0f)
                if (maxZoom >= 3.0f) add(3.0f)
                if (maxZoom >= 4.3f) add(4.3f) else if (maxZoom >= 4.0f) add(4.0f)
            }.distinct()

            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val previewChoices = map?.getOutputSizes(SurfaceTexture::class.java)?.toList().orEmpty()
            val jpegChoices = map?.getOutputSizes(ImageFormat.JPEG)?.toList().orEmpty()
            val videoChoices = map?.getOutputSizes(MediaRecorder::class.java)?.toList().orEmpty()

            val previewSize = chooseBest43Size(previewChoices, maxW = 1920, targetW = 1440) ?: Size(1280, 960)
            val captureSize = chooseBest43Size(jpegChoices, maxW = 4096, targetW = 4000) ?: Size(4000, 3000)
            val videoSize = chooseBestSlamVideoSize(videoChoices) ?: Size(1280, 720)

            val lensIntrinsics = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            val lensDistortion = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                chars.get(CameraCharacteristics.LENS_DISTORTION)
            } else {
                @Suppress("DEPRECATION")
                chars.get(CameraCharacteristics.LENS_RADIAL_DISTORTION)
            }

            return@runCatching CameraHardwareInfo(
                cameraId = camId,
                sensorOrientation = sensorOrient,
                sensorRect = sensorRect,
                sensorWidthMm = sensorSize?.width?.toDouble(),
                sensorHeightMm = sensorSize?.height?.toDouble(),
                lensIntrinsicCalibration = lensIntrinsics,
                lensDistortion = lensDistortion,
                baseFocalMm = baseFocal,
                baseEq35Mm = baseEq35,
                minZoom = minZoom,
                maxZoom = maxZoom,
                supportsZoomRatioControl = supportsZoomControl,
                previewSize = previewSize,
                captureSize = captureSize,
                videoSize = videoSize,
                zoomPresets = presets
            )
        }
        null
    }.getOrNull()
}

private fun chooseBestSlamVideoSize(choices: List<Size>): Size? {
    if (choices.isEmpty()) return null
    val bounded = choices.filter { it.width in 640..1920 && it.height in 480..1080 }.ifEmpty { choices }
    // Prefer 1280x720 or 1280x960 for sharp KV-SLAM geometry with compact MP4 transfer size
    return bounded.minByOrNull { abs(it.width - 1280) + abs(it.height - 720) }
}

private fun chooseBest43Size(choices: List<Size>, maxW: Int, targetW: Int): Size? {
    if (choices.isEmpty()) return null
    val bounded = choices.filter { it.width <= maxW && it.height <= maxW }.ifEmpty { choices }
    val fourThree = bounded.filter {
        val ratio = it.width.toDouble() / max(1, it.height)
        abs(ratio - 4.0 / 3.0) < 0.08
    }.ifEmpty { bounded }
    return fourThree.minByOrNull { abs(it.width - targetW) }
}

private class Camera2SessionController(
    private val context: Context,
    private val hwInfo: CameraHardwareInfo?,
    private val onError: (String) -> Unit
) {
    private val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private var handlerThread: HandlerThread? = null
    private var bgHandler: Handler? = null

    private var textureView: TextureView? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var mediaRecorder: MediaRecorder? = null
    private var isVideoRecording = false

    private var currentZoom = 1.0f
    private var currentFlash = CameraFlashMode.AUTO
    private var snappedDeviceOrientDeg = 0
    private var released = false

    private val lastFrameFocalMm = AtomicReference<Double?>(null)
    private val pendingCaptureLock = Any()
    private var pendingCallback: ((ByteArray?, Double?) -> Unit)? = null

    fun currentActualFocalMm(): Double? = lastFrameFocalMm.get()
    fun currentDeviceOrientationDeg(): Int = snappedDeviceOrientDeg
    fun computeVideoOrientationHint(): Int {
        val sensor = hwInfo?.sensorOrientation ?: 90
        return (sensor + snappedDeviceOrientDeg) % 360
    }

    private val orientationListener = object : OrientationEventListener(context) {
        override fun onOrientationChanged(orientation: Int) {
            if (orientation == ORIENTATION_UNKNOWN) return
            snappedDeviceOrientDeg = when {
                orientation >= 315 || orientation < 45 -> 0
                orientation < 135 -> 90
                orientation < 225 -> 180
                else -> 270
            }
        }
    }

    fun start() {
        released = false
        val thread = HandlerThread("GeoReliefCamera").apply { start() }
        handlerThread = thread
        bgHandler = Handler(thread.looper)
        if (orientationListener.canDetectOrientation()) {
            orientationListener.enable()
        }
        val tv = textureView
        if (tv != null && tv.isAvailable) {
            openCamera(tv.width, tv.height)
        }
    }

    fun attachTextureView(tv: TextureView) {
        textureView = tv
        tv.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
                openCamera(width, height)
            }

            override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
                configurePreviewTransform(tv, width, height)
            }

            override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean = true
            override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
        }
        if (tv.isAvailable) {
            openCamera(tv.width, tv.height)
        }
    }

    @SuppressLint("MissingPermission")
    private fun openCamera(viewW: Int, viewH: Int) {
        if (released || cameraDevice != null) return
        val info = hwInfo ?: run {
            onError("未检测到后置摄像头")
            return
        }
        val handler = bgHandler ?: return
        textureView?.let { configurePreviewTransform(it, viewW, viewH) }

        imageReader?.close()
        imageReader = ImageReader.newInstance(
            info.captureSize.width,
            info.captureSize.height,
            ImageFormat.JPEG,
            2
        ).apply {
            setOnImageAvailableListener({ reader ->
                val img = reader.acquireLatestImage() ?: return@setOnImageAvailableListener
                val bytes = try {
                    val buf = img.planes[0].buffer
                    ByteArray(buf.remaining()).also { buf.get(it) }
                } catch (_: Exception) {
                    null
                } finally {
                    img.close()
                }
                val cb = synchronized(pendingCaptureLock) {
                    val c = pendingCallback
                    pendingCallback = null
                    c
                }
                val focal = lastFrameFocalMm.get() ?: info.baseFocalMm
                Handler(context.mainLooper).post {
                    cb?.invoke(bytes, focal)
                }
            }, handler)
        }

        try {
            cameraManager.openCamera(
                info.cameraId,
                object : CameraDevice.StateCallback() {
                    override fun onOpened(device: CameraDevice) {
                        if (released) {
                            device.close()
                            return
                        }
                        cameraDevice = device
                        createPreviewSession(device)
                    }

                    override fun onDisconnected(device: CameraDevice) {
                        device.close()
                        if (cameraDevice === device) cameraDevice = null
                    }

                    override fun onError(device: CameraDevice, error: Int) {
                        device.close()
                        if (cameraDevice === device) cameraDevice = null
                        this@Camera2SessionController.onError("相机打开失败 (错误码 $error)")
                    }
                },
                handler
            )
        } catch (se: SecurityException) {
            onError("缺少相机权限：请在系统设置中允许 GeoRelief 使用相机")
        } catch (e: Exception) {
            onError("相机初始化异常：${e.message}")
        }
    }

    private fun createPreviewSession(device: CameraDevice) {
        val info = hwInfo ?: return
        val tv = textureView ?: return
        val st = tv.surfaceTexture ?: return
        val reader = imageReader ?: return
        val handler = bgHandler ?: return

        st.setDefaultBufferSize(info.previewSize.width, info.previewSize.height)
        val previewSurface = Surface(st)

        try {
            @Suppress("DEPRECATION")
            device.createCaptureSession(
                listOf(previewSurface, reader.surface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        if (released) {
                            session.close()
                            return
                        }
                        captureSession = session
                        applyRepeatingPreview(previewSurface)
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        onError("相机会话配置失败")
                    }
                },
                handler
            )
        } catch (e: Exception) {
            onError("创建预览会话失败：${e.message}")
        }
    }

    fun updateControls(zoomRatio: Float, flashMode: CameraFlashMode) {
        currentZoom = zoomRatio
        currentFlash = flashMode
        val tv = textureView ?: return
        val st = tv.surfaceTexture ?: return
        if (captureSession != null && cameraDevice != null) {
            applyRepeatingPreview(Surface(st))
        }
    }

    private fun applyRepeatingPreview(previewSurface: Surface) {
        val device = cameraDevice ?: return
        val session = captureSession ?: return
        val handler = bgHandler ?: return
        try {
            val builder = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                addTarget(previewSurface)
                configureCommonRequest(this, currentZoom, currentFlash)
            }
            session.setRepeatingRequest(
                builder.build(),
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        result.get(CaptureResult.LENS_FOCAL_LENGTH)?.let { f ->
                            lastFrameFocalMm.set(f.toDouble())
                        }
                    }
                },
                handler
            )
        } catch (_: Exception) {
        }
    }

    fun captureStill(
        zoomRatio: Float,
        flashMode: CameraFlashMode,
        onResult: (ByteArray?, Double?) -> Unit
    ) {
        val device = cameraDevice
        val session = captureSession
        val reader = imageReader
        val info = hwInfo
        val handler = bgHandler
        if (device == null || session == null || reader == null || info == null || handler == null) {
            onResult(null, null)
            return
        }

        synchronized(pendingCaptureLock) {
            pendingCallback = onResult
        }

        try {
            val still = device.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE).apply {
                addTarget(reader.surface)
                configureCommonRequest(this, zoomRatio, flashMode)
                val jpegOrientation = (info.sensorOrientation + snappedDeviceOrientDeg) % 360
                set(CaptureRequest.JPEG_ORIENTATION, jpegOrientation)
                set(CaptureRequest.JPEG_QUALITY, 94.toByte())
            }
            session.capture(
                still.build(),
                object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(
                        session: CameraCaptureSession,
                        request: CaptureRequest,
                        result: TotalCaptureResult
                    ) {
                        result.get(CaptureResult.LENS_FOCAL_LENGTH)?.let { f ->
                            lastFrameFocalMm.set(f.toDouble())
                        }
                    }
                },
                handler
            )
        } catch (_: Exception) {
            val cb = synchronized(pendingCaptureLock) {
                val c = pendingCallback
                pendingCallback = null
                c
            }
            cb?.invoke(null, null)
        }
    }

    private fun configureCommonRequest(
        builder: CaptureRequest.Builder,
        zoomRatio: Float,
        flashMode: CameraFlashMode
    ) {
        val info = hwInfo ?: return
        builder.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO)
        builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        builder.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)

        when (flashMode) {
            CameraFlashMode.AUTO -> {
                builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON_AUTO_FLASH)
                builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
            }
            CameraFlashMode.ON -> {
                builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON_ALWAYS_FLASH)
            }
            CameraFlashMode.OFF -> {
                builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                builder.set(CaptureRequest.FLASH_MODE, CaptureRequest.FLASH_MODE_OFF)
            }
        }

        val clampedZoom = zoomRatio.coerceIn(info.minZoom, info.maxZoom)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && info.supportsZoomRatioControl) {
            builder.set(CaptureRequest.CONTROL_ZOOM_RATIO, clampedZoom)
        } else if (info.sensorRect != null && clampedZoom >= 1.0f) {
            val r = info.sensorRect
            val cropW = (r.width() / clampedZoom).roundToInt().coerceAtLeast(16)
            val cropH = (r.height() / clampedZoom).roundToInt().coerceAtLeast(16)
            val left = (r.width() - cropW) / 2
            val top = (r.height() - cropH) / 2
            builder.set(
                CaptureRequest.SCALER_CROP_REGION,
                Rect(left, top, left + cropW, top + cropH)
            )
        }
    }

    private fun configurePreviewTransform(tv: TextureView, viewWidth: Int, viewHeight: Int) {
        val info = hwInfo ?: return
        if (viewWidth <= 0 || viewHeight <= 0) return
        val matrix = Matrix()
        val viewRect = RectF(0f, 0f, viewWidth.toFloat(), viewHeight.toFloat())
        // Camera sensor buffer is landscape (width > height); rotated by 90/270 in portrait
        val isPortrait = viewHeight >= viewWidth
        val bufW = if (isPortrait) info.previewSize.height.toFloat() else info.previewSize.width.toFloat()
        val bufH = if (isPortrait) info.previewSize.width.toFloat() else info.previewSize.height.toFloat()
        val bufRect = RectF(0f, 0f, bufW, bufH)

        val centerX = viewRect.centerX()
        val centerY = viewRect.centerY()
        bufRect.offset(centerX - bufRect.centerX(), centerY - bufRect.centerY())
        matrix.setRectToRect(viewRect, bufRect, Matrix.ScaleToFit.FILL)
        val scale = min(viewWidth / bufW, viewHeight / bufH)
        matrix.postScale(scale, scale, centerX, centerY)
        tv.post { tv.setTransform(matrix) }
    }

    fun startSlamRecording(
        outputVideoFile: File,
        zoomRatio: Float,
        flashMode: CameraFlashMode,
        orientationHintDeg: Int,
        onRecorderStarted: (Long) -> Unit = {},
        onFrameTimestamp: (Long) -> Unit = {},
        onStarted: () -> Unit,
        onFailed: (String) -> Unit
    ) {
        val device = cameraDevice
        val info = hwInfo
        val tv = textureView
        val st = tv?.surfaceTexture
        val handler = bgHandler
        if (device == null || info == null || st == null || handler == null) {
            onFailed("相机尚未就绪，请稍后再试")
            return
        }
        currentZoom = zoomRatio
        currentFlash = flashMode
        handler.post {
            try {
                runCatching { captureSession?.close() }
                captureSession = null

                val recorder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    MediaRecorder(context)
                } else {
                    @Suppress("DEPRECATION")
                    MediaRecorder()
                }
                recorder.setVideoSource(MediaRecorder.VideoSource.SURFACE)
                recorder.setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
                recorder.setOutputFile(outputVideoFile.absolutePath)
                recorder.setVideoEncodingBitRate(4_500_000)
                recorder.setVideoFrameRate(30)
                recorder.setVideoSize(info.videoSize.width, info.videoSize.height)
                recorder.setVideoEncoder(MediaRecorder.VideoEncoder.H264)
                recorder.setOrientationHint(orientationHintDeg)
                recorder.prepare()
                mediaRecorder = recorder

                st.setDefaultBufferSize(info.previewSize.width, info.previewSize.height)
                val previewSurface = Surface(st)
                val recordSurface = recorder.surface

                @Suppress("DEPRECATION")
                device.createCaptureSession(
                    listOf(previewSurface, recordSurface),
                    object : CameraCaptureSession.StateCallback() {
                        override fun onConfigured(session: CameraCaptureSession) {
                            if (released) {
                                session.close()
                                return
                            }
                            captureSession = session
                            try {
                                val req = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                                    addTarget(previewSurface)
                                    addTarget(recordSurface)
                                    configureCommonRequest(this, currentZoom, currentFlash)
                                    set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                                    // Disable EIS so SLAM lens geometry stays undistorted
                                    set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
                                    // Lock steady 30 FPS if supported so frame cadence matches 100 Hz IMU cleanly
                                    runCatching {
                                        val chars = cameraManager.getCameraCharacteristics(info.cameraId)
                                        val ranges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                                        val exact30 = ranges?.firstOrNull { it.lower == 30 && it.upper == 30 }
                                        if (exact30 != null) {
                                            set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, exact30)
                                        }
                                    }
                                }
                                session.setRepeatingRequest(
                                    req.build(),
                                    object : CameraCaptureSession.CaptureCallback() {
                                        override fun onCaptureStarted(
                                            session: CameraCaptureSession,
                                            request: CaptureRequest,
                                            timestamp: Long,
                                            frameNumber: Long
                                        ) {
                                            if (isVideoRecording) {
                                                onFrameTimestamp(timestamp)
                                            }
                                        }

                                        override fun onCaptureCompleted(
                                            session: CameraCaptureSession,
                                            request: CaptureRequest,
                                            result: TotalCaptureResult
                                        ) {
                                            result.get(CaptureResult.LENS_FOCAL_LENGTH)?.let { f ->
                                                lastFrameFocalMm.set(f.toDouble())
                                            }
                                        }
                                    },
                                    handler
                                )
                                recorder.start()
                                val recMonoNs = SystemClock.elapsedRealtimeNanos()
                                isVideoRecording = true
                                onRecorderStarted(recMonoNs)
                                Handler(context.mainLooper).post { onStarted() }
                            } catch (e: Exception) {
                                cleanupRecorderQuietly()
                                createPreviewSession(device)
                                Handler(context.mainLooper).post { onFailed("启动 SLAM 录制失败：${e.message}") }
                            }
                        }

                        override fun onConfigureFailed(session: CameraCaptureSession) {
                            cleanupRecorderQuietly()
                            createPreviewSession(device)
                            Handler(context.mainLooper).post { onFailed("配置 SLAM 录像会话失败") }
                        }
                    },
                    handler
                )
            } catch (e: Exception) {
                cleanupRecorderQuietly()
                createPreviewSession(device)
                Handler(context.mainLooper).post { onFailed("初始化录像编码器失败：${e.message}") }
            }
        }
    }

    fun stopSlamRecording(onFinished: (Boolean) -> Unit) {
        val handler = bgHandler
        if (handler == null) {
            onFinished(stopSlamRecordingSync())
            return
        }
        handler.post {
            val ok = stopSlamRecordingSync()
            val device = cameraDevice
            if (!released && device != null) {
                createPreviewSession(device)
            }
            Handler(context.mainLooper).post { onFinished(ok) }
        }
    }

    fun stopSlamRecordingSync(): Boolean {
        if (!isVideoRecording && mediaRecorder == null) return false
        isVideoRecording = false
        runCatching { captureSession?.stopRepeating() }
        runCatching { captureSession?.abortCaptures() }
        runCatching { captureSession?.close() }
        captureSession = null
        val ok = runCatching {
            mediaRecorder?.stop()
            true
        }.getOrDefault(false)
        cleanupRecorderQuietly()
        return ok
    }

    private fun cleanupRecorderQuietly() {
        runCatching { mediaRecorder?.reset() }
        runCatching { mediaRecorder?.release() }
        mediaRecorder = null
        isVideoRecording = false
    }

    fun release() {
        released = true
        orientationListener.disable()
        if (isVideoRecording || mediaRecorder != null) {
            stopSlamRecordingSync()
        }
        runCatching { captureSession?.close() }
        captureSession = null
        runCatching { cameraDevice?.close() }
        cameraDevice = null
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { handlerThread?.quitSafely() }
        handlerThread = null
        bgHandler = null
        synchronized(pendingCaptureLock) {
            pendingCallback = null
        }
    }
}
