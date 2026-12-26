package com.georelief.survey.data

import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.LiveTelemetry
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.tan

data class SlamCameraIntrinsics(
    val captureCode: String,
    val sessionId: Long,
    val sessionName: String,
    val originLat: Double,
    val originLon: Double,
    val videoWidth: Int,
    val videoHeight: Int,
    val fps: Int,
    val sensorOrientationDeg: Int,
    val deviceOrientationDeg: Int,
    val videoRotationHintDeg: Int,
    val focalLengthMm: Double,
    val equivFocal35mm: Double,
    val zoomRatio: Double,
    val sensorWidthMm: Double?,
    val sensorHeightMm: Double?,
    val lensIntrinsicCalibration: FloatArray?,
    val lensDistortion: FloatArray?,
    val activeArrayWidth: Int?,
    val activeArrayHeight: Int?
)

data class SlamTelemetrySample(
    val relTimeMs: Long,
    val monoTimeNs: Long,
    val utcTimeMs: Long,
    val hasGnssFix: Boolean,
    val latitude: Double,
    val longitude: Double,
    val eastM: Double,
    val northM: Double,
    val fusedAltM: Double,
    val rawGnssAltM: Double,
    val ellipsoidAltM: Double,
    val baroAltM: Double?,
    val hAccuracyM: Float,
    val vAccuracyM: Float,
    val isStationary: Boolean,
    val fixQuality: String,
    val azimuthDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
    val orientationValid: Boolean,
    val focalLengthMm: Double?,
    val gnssUpdateMs: Long = 0L,
    val speedMps: Float = 0f,
    val bearingDeg: Float = 0f
)

/**
 * Writes synchronized KV-SLAM capture bundles (video.mp4 + video_frames.jsonl + imu.jsonl +
 * telemetry.jsonl + camera_intrinsics.json + manifest.json) for GeoRelief Desktop reconstruction.
 * Uses allocation-light pure Kotlin JSON serialization (zero org.json dependency).
 */
class SlamCaptureWriter(
    val captureDir: File,
    val captureCode: String,
    val sessionId: Long,
    val originLat: Double,
    val originLon: Double,
    val startedAtMs: Long,
    val startedMonoNs: Long
) {
    val videoFile: File = File(captureDir, VIDEO_FILE_NAME)
    val telemetryFile: File = File(captureDir, TELEMETRY_FILE_NAME)
    val imuFile: File = File(captureDir, IMU_FILE_NAME)
    val framesFile: File = File(captureDir, FRAMES_FILE_NAME)
    val intrinsicsFile: File = File(captureDir, INTRINSICS_FILE_NAME)
    val manifestFile: File = File(captureDir, MANIFEST_FILE_NAME)

    private var writer: BufferedWriter? = null
    private var framesWriter: BufferedWriter? = null
    private var sampleCount: Int = 0
    private var videoFrameCount: Int = 0
    private var recorderStartedMonoNs: Long = 0L
    private var firstFrameMonoNs: Long = 0L
    private var hasAnyGnss: Boolean = false
    private var effectiveOriginLat: Double = originLat
    private var effectiveOriginLon: Double = originLon

    fun open(intrinsics: SlamCameraIntrinsics) {
        captureDir.mkdirs()
        intrinsicsFile.writeText(buildIntrinsicsJson(intrinsics), Charsets.UTF_8)
        writer = BufferedWriter(OutputStreamWriter(FileOutputStream(telemetryFile, false), Charsets.UTF_8))
        framesWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(framesFile, false), Charsets.UTF_8))
    }

    @Synchronized
    fun markRecorderStarted(monoNs: Long) {
        if (recorderStartedMonoNs == 0L) {
            recorderStartedMonoNs = monoNs
        }
    }

    @Synchronized
    fun recordVideoFrame(sensorMonoNs: Long) {
        val fw = framesWriter ?: return
        if (firstFrameMonoNs == 0L) {
            firstFrameMonoNs = sensorMonoNs
        }
        val idx = videoFrameCount++
        val relMs = (sensorMonoNs - firstFrameMonoNs) / 1_000_000.0
        runCatching {
            fw.write("{\"i\":$idx,\"t_mono_ns\":$sensorMonoNs,\"t_ms\":${String.format(Locale.US, "%.2f", relMs)}}")
            fw.newLine()
            if (videoFrameCount % 30 == 0) fw.flush()
        }
    }

    @Synchronized
    fun appendTelemetry(
        telemetry: LiveTelemetry,
        azimuthDeg: Double,
        pitchDeg: Double,
        rollDeg: Double,
        orientationValid: Boolean,
        focalLengthMm: Double?,
        nowMonoNs: Long,
        nowUtcMs: Long
    ) {
        val w = writer ?: return
        val hasGnss = telemetry.hasGnssFix
        if (hasGnss) {
            hasAnyGnss = true
            if (effectiveOriginLat == 0.0 && effectiveOriginLon == 0.0) {
                effectiveOriginLat = telemetry.latitude
                effectiveOriginLon = telemetry.longitude
            }
        }
        val (eastM, northM) = if (hasGnss && (effectiveOriginLat != 0.0 || effectiveOriginLon != 0.0)) {
            GeoProjection.toLocalEnuMeters(
                telemetry.latitude,
                telemetry.longitude,
                effectiveOriginLat,
                effectiveOriginLon
            )
        } else {
            0.0 to 0.0
        }
        val relMs = ((nowMonoNs - startedMonoNs) / 1_000_000L).coerceAtLeast(0L)
        val sample = SlamTelemetrySample(
            relTimeMs = relMs,
            monoTimeNs = nowMonoNs,
            utcTimeMs = nowUtcMs,
            hasGnssFix = hasGnss,
            latitude = if (hasGnss) telemetry.latitude else 0.0,
            longitude = if (hasGnss) telemetry.longitude else 0.0,
            eastM = eastM,
            northM = northM,
            fusedAltM = telemetry.fusedAltM,
            rawGnssAltM = if (hasGnss) telemetry.rawGnssMslM else 0.0,
            ellipsoidAltM = if (hasGnss) telemetry.ellipsoidAltM else 0.0,
            baroAltM = telemetry.baroAltM,
            hAccuracyM = telemetry.hAccuracyM,
            vAccuracyM = telemetry.fusedVUncertaintyM.toFloat(),
            isStationary = telemetry.isStationary,
            fixQuality = telemetry.fixQuality.name,
            azimuthDeg = azimuthDeg,
            pitchDeg = pitchDeg,
            rollDeg = rollDeg,
            orientationValid = orientationValid,
            focalLengthMm = focalLengthMm,
            gnssUpdateMs = telemetry.lastUpdateMs,
            speedMps = telemetry.speedMps,
            bearingDeg = telemetry.bearingDeg
        )
        w.write(formatTelemetryJsonLine(sample))
        w.newLine()
        sampleCount++
        if (sampleCount % 30 == 0) {
            w.flush()
        }
    }

    @Synchronized
    fun finish(
        endedAtMs: Long,
        width: Int,
        height: Int,
        fps: Int,
        imuSampleCount: Int = 0
    ): FinishStats {
        runCatching {
            writer?.flush()
            writer?.close()
        }
        writer = null
        runCatching {
            framesWriter?.flush()
            framesWriter?.close()
        }
        framesWriter = null
        val durationMs = (endedAtMs - startedAtMs).coerceAtLeast(0L)
        val videoSize = if (videoFile.isFile) videoFile.length() else 0L
        manifestFile.writeText(
            buildManifestJson(
                captureCode = captureCode,
                sessionId = sessionId,
                startedAtMs = startedAtMs,
                endedAtMs = endedAtMs,
                durationMs = durationMs,
                width = width,
                height = height,
                fps = fps,
                telemetrySampleCount = sampleCount,
                imuSampleCount = imuSampleCount,
                videoFrameCount = videoFrameCount,
                startedMonoNs = startedMonoNs,
                recorderStartedMonoNs = recorderStartedMonoNs,
                firstFrameMonoNs = firstFrameMonoNs,
                hasGnssAnchor = hasAnyGnss,
                originLat = effectiveOriginLat,
                originLon = effectiveOriginLon,
                videoSizeBytes = videoSize
            ),
            Charsets.UTF_8
        )
        return FinishStats(
            durationMs = durationMs,
            telemetrySampleCount = sampleCount,
            hasGnssAnchor = hasAnyGnss,
            videoSizeBytes = videoSize,
            effectiveOriginLat = effectiveOriginLat,
            effectiveOriginLon = effectiveOriginLon
        )
    }

    @Synchronized
    fun abortAndCleanup() {
        runCatching { writer?.close() }
        writer = null
        runCatching { framesWriter?.close() }
        framesWriter = null
        runCatching { captureDir.deleteRecursively() }
    }

    data class FinishStats(
        val durationMs: Long,
        val telemetrySampleCount: Int,
        val hasGnssAnchor: Boolean,
        val videoSizeBytes: Long,
        val effectiveOriginLat: Double,
        val effectiveOriginLon: Double
    )

    companion object {
        const val VIDEO_FILE_NAME = "video.mp4"
        const val TELEMETRY_FILE_NAME = "telemetry.jsonl"
        const val IMU_FILE_NAME = "imu.jsonl"
        const val FRAMES_FILE_NAME = "video_frames.jsonl"
        const val INTRINSICS_FILE_NAME = "camera_intrinsics.json"
        const val MANIFEST_FILE_NAME = "manifest.json"
        const val SCHEMA_VERSION = 2

        fun createCaptureDirectoryName(captureCode: String, startedAtMs: Long): String {
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date(startedAtMs))
            return "${captureCode}_$stamp"
        }

        private fun jStr(s: String): String {
            val sb = StringBuilder(s.length + 2)
            sb.append('"')
            for (ch in s) {
                when (ch) {
                    '"' -> sb.append("\\\"")
                    '\\' -> sb.append("\\\\")
                    '\b' -> sb.append("\\b")
                    '\u000C' -> sb.append("\\f")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> if (ch.code < 0x20) sb.append(String.format(Locale.US, "\\u%04x", ch.code)) else sb.append(ch)
                }
            }
            sb.append('"')
            return sb.toString()
        }

        private fun jNum(v: Double): String = if (v.isFinite()) String.format(Locale.US, "%.8g", v) else "0.0"

        private fun jFloatArr(arr: FloatArray): String =
            arr.joinToString(prefix = "[", postfix = "]") { jNum(it.toDouble()) }

        fun formatTelemetryJsonLine(s: SlamTelemetrySample): String {
            val fields = mutableListOf(
                "\"t_rel_ms\":${s.relTimeMs}",
                "\"t_mono_ns\":${s.monoTimeNs}",
                "\"t_utc_ms\":${s.utcTimeMs}",
                "\"has_gnss\":${s.hasGnssFix}",
                "\"lat\":${String.format(Locale.US, "%.8f", s.latitude)}",
                "\"lon\":${String.format(Locale.US, "%.8f", s.longitude)}",
                "\"east_m\":${String.format(Locale.US, "%.4f", s.eastM)}",
                "\"north_m\":${String.format(Locale.US, "%.4f", s.northM)}",
                "\"fused_alt_m\":${String.format(Locale.US, "%.4f", s.fusedAltM)}",
                "\"raw_gnss_alt_m\":${String.format(Locale.US, "%.4f", s.rawGnssAltM)}",
                "\"ellipsoid_alt_m\":${String.format(Locale.US, "%.4f", s.ellipsoidAltM)}"
            )
            if (s.baroAltM != null) {
                fields += "\"baro_alt_m\":${String.format(Locale.US, "%.4f", s.baroAltM)}"
            }
            fields += "\"h_acc_m\":${String.format(Locale.US, "%.3f", s.hAccuracyM.toDouble())}"
            fields += "\"v_acc_m\":${String.format(Locale.US, "%.3f", s.vAccuracyM.toDouble())}"
            fields += "\"is_stationary\":${s.isStationary}"
            fields += "\"fix_quality\":${jStr(s.fixQuality)}"
            fields += "\"azimuth_deg\":${String.format(Locale.US, "%.3f", s.azimuthDeg)}"
            fields += "\"pitch_deg\":${String.format(Locale.US, "%.3f", s.pitchDeg)}"
            fields += "\"roll_deg\":${String.format(Locale.US, "%.3f", s.rollDeg)}"
            fields += "\"orientation_valid\":${s.orientationValid}"
            if (s.focalLengthMm != null) {
                fields += "\"focal_mm\":${String.format(Locale.US, "%.3f", s.focalLengthMm)}"
            }
            if (s.gnssUpdateMs > 0L) {
                fields += "\"gnss_update_ms\":${s.gnssUpdateMs}"
            }
            fields += "\"speed_mps\":${String.format(Locale.US, "%.3f", s.speedMps.toDouble())}"
            fields += "\"bearing_deg\":${String.format(Locale.US, "%.2f", s.bearingDeg.toDouble())}"
            return "{${fields.joinToString(",")}}"
        }

        fun buildIntrinsicsJson(info: SlamCameraIntrinsics): String {
            val estFx: Double
            val estFy: Double
            val estCx = info.videoWidth * 0.5
            val estCy = info.videoHeight * 0.5
            if (info.sensorWidthMm != null && info.sensorWidthMm > 0.1 &&
                info.sensorHeightMm != null && info.sensorHeightMm > 0.1
            ) {
                estFx = (info.focalLengthMm * info.zoomRatio / info.sensorWidthMm) * info.videoWidth
                estFy = (info.focalLengthMm * info.zoomRatio / info.sensorHeightMm) * info.videoHeight
            } else {
                val hFovRad = 2.0 * kotlin.math.atan(18.0 / info.equivFocal35mm.coerceAtLeast(10.0))
                estFx = info.videoWidth / (2.0 * tan(hFovRad * 0.5))
                estFy = estFx
            }

            val entries = mutableListOf(
                "  \"schema_version\": $SCHEMA_VERSION",
                "  \"capture_code\": ${jStr(info.captureCode)}",
                "  \"session_id\": ${info.sessionId}",
                "  \"session_name\": ${jStr(info.sessionName)}",
                "  \"origin_lat\": ${String.format(Locale.US, "%.8f", info.originLat)}",
                "  \"origin_lon\": ${String.format(Locale.US, "%.8f", info.originLon)}",
                "  \"video_width\": ${info.videoWidth}",
                "  \"video_height\": ${info.videoHeight}",
                "  \"fps\": ${info.fps}",
                "  \"sensor_orientation_deg\": ${info.sensorOrientationDeg}",
                "  \"device_orientation_deg\": ${info.deviceOrientationDeg}",
                "  \"video_rotation_hint_deg\": ${info.videoRotationHintDeg}",
                "  \"focal_length_mm\": ${jNum(info.focalLengthMm)}",
                "  \"equiv_focal_35mm\": ${jNum(info.equivFocal35mm)}",
                "  \"zoom_ratio\": ${jNum(info.zoomRatio)}"
            )
            info.sensorWidthMm?.let { entries += "  \"sensor_width_mm\": ${jNum(it)}" }
            info.sensorHeightMm?.let { entries += "  \"sensor_height_mm\": ${jNum(it)}" }
            info.activeArrayWidth?.let { entries += "  \"active_array_width\": $it" }
            info.activeArrayHeight?.let { entries += "  \"active_array_height\": $it" }
            entries += "  \"estimated_pinhole\": {\"fx\": ${jNum(estFx)}, \"fy\": ${jNum(estFy)}, \"cx\": ${jNum(estCx)}, \"cy\": ${jNum(estCy)}}"
            info.lensIntrinsicCalibration?.let {
                entries += "  \"camera2_lens_intrinsic_calibration\": ${jFloatArr(it)}"
            }
            info.lensDistortion?.let {
                entries += "  \"camera2_lens_distortion\": ${jFloatArr(it)}"
            }
            return "{\n${entries.joinToString(",\n")}\n}\n"
        }

        fun buildManifestJson(
            captureCode: String,
            sessionId: Long,
            startedAtMs: Long,
            endedAtMs: Long,
            durationMs: Long,
            width: Int,
            height: Int,
            fps: Int,
            telemetrySampleCount: Int,
            imuSampleCount: Int = 0,
            videoFrameCount: Int = 0,
            startedMonoNs: Long = 0L,
            recorderStartedMonoNs: Long = 0L,
            firstFrameMonoNs: Long = 0L,
            hasGnssAnchor: Boolean,
            originLat: Double,
            originLon: Double,
            videoSizeBytes: Long
        ): String {
            return """
                {
                  "schema_version": $SCHEMA_VERSION,
                  "format": "georelief-kvslam-capture",
                  "license": "GPL-3.0-or-later",
                  "capture_code": ${jStr(captureCode)},
                  "session_id": $sessionId,
                  "started_at_ms": $startedAtMs,
                  "ended_at_ms": $endedAtMs,
                  "duration_ms": $durationMs,
                  "started_mono_ns": $startedMonoNs,
                  "recorder_started_mono_ns": $recorderStartedMonoNs,
                  "first_frame_mono_ns": $firstFrameMonoNs,
                  "width": $width,
                  "height": $height,
                  "fps": $fps,
                  "video_frame_count": $videoFrameCount,
                  "telemetry_sample_count": $telemetrySampleCount,
                  "imu_sample_count": $imuSampleCount,
                  "has_gnss_anchor": $hasGnssAnchor,
                  "origin_lat": ${String.format(Locale.US, "%.8f", originLat)},
                  "origin_lon": ${String.format(Locale.US, "%.8f", originLon)},
                  "video_file": ${jStr(VIDEO_FILE_NAME)},
                  "frames_file": ${jStr(FRAMES_FILE_NAME)},
                  "imu_file": ${jStr(IMU_FILE_NAME)},
                  "telemetry_file": ${jStr(TELEMETRY_FILE_NAME)},
                  "intrinsics_file": ${jStr(INTRINSICS_FILE_NAME)},
                  "video_size_bytes": $videoSizeBytes
                }
            """.trimIndent() + "\n"
        }
    }
}
