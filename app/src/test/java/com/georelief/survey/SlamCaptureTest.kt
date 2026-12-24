package com.georelief.survey

import com.georelief.survey.data.ExportFormat
import com.georelief.survey.data.SlamCameraIntrinsics
import com.georelief.survey.data.SlamCaptureWriter
import com.georelief.survey.data.SurveyExporter
import com.georelief.survey.domain.model.FixQuality
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SlamCapture
import com.georelief.survey.domain.model.SurveySession
import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipInputStream

class SlamCaptureTest {

    @Test
    fun slamCaptureWriterAndZipBundleRoundTrip() {
        val tempRoot = java.nio.file.Files.createTempDirectory("georelief_slam_test").toFile()
        try {
            val photoDir = File(tempRoot, "photos").apply { mkdirs() }
            val slamDir = File(tempRoot, "slam/S001_20261224_150000").apply { mkdirs() }
            val startMs = 1_766_559_000_000L
            val startMono = 50_000_000_000L

            val writer = SlamCaptureWriter(
                captureDir = slamDir,
                captureCode = "S001",
                sessionId = 7L,
                originLat = 30.25,
                originLon = 120.16,
                startedAtMs = startMs,
                startedMonoNs = startMono
            )
            writer.open(
                SlamCameraIntrinsics(
                    captureCode = "S001",
                    sessionId = 7L,
                    sessionName = "测试测区",
                    originLat = 30.25,
                    originLon = 120.16,
                    videoWidth = 1280,
                    videoHeight = 720,
                    fps = 30,
                    sensorOrientationDeg = 90,
                    deviceOrientationDeg = 0,
                    videoRotationHintDeg = 90,
                    focalLengthMm = 6.8,
                    equivFocal35mm = 24.0,
                    zoomRatio = 1.0,
                    sensorWidthMm = 9.6,
                    sensorHeightMm = 7.2,
                    lensIntrinsicCalibration = floatArrayOf(1000f, 1000f, 640f, 360f, 0f),
                    lensDistortion = floatArrayOf(0.01f, -0.02f, 0f, 0f, 0f),
                    activeArrayWidth = 4000,
                    activeArrayHeight = 3000
                )
            )
            // Simulate fake mp4 payload
            writer.videoFile.writeBytes(ByteArray(4096) { (it % 251).toByte() })

            val sampleTelemetry = LiveTelemetry(
                latitude = 30.2501,
                longitude = 120.1602,
                fusedAltM = 125.4,
                rawGnssMslM = 125.6,
                ellipsoidAltM = 134.0,
                hAccuracyM = 1.8f,
                vAccuracyM = 0.6f,
                fusedVUncertaintyM = 0.45,
                fixQuality = FixQuality.GNSS_SINGLE,
                hasGnssFix = true,
                hasValidAltitude = true
            )
            writer.appendTelemetry(
                telemetry = sampleTelemetry,
                azimuthDeg = 123.4,
                pitchDeg = -8.5,
                rollDeg = 0.3,
                orientationValid = true,
                focalLengthMm = 6.8,
                nowMonoNs = startMono + 100_000_000L,
                nowUtcMs = startMs + 100L
            )
            writer.appendTelemetry(
                telemetry = sampleTelemetry.copy(latitude = 30.2502, fusedAltM = 125.9),
                azimuthDeg = 124.0,
                pitchDeg = -8.0,
                rollDeg = 0.2,
                orientationValid = true,
                focalLengthMm = 6.8,
                nowMonoNs = startMono + 200_000_000L,
                nowUtcMs = startMs + 200L
            )

            val stats = writer.finish(
                endedAtMs = startMs + 2500L,
                width = 1280,
                height = 720,
                fps = 30
            )
            assertEquals(2500L, stats.durationMs)
            assertEquals(2, stats.telemetrySampleCount)
            assertTrue(stats.hasGnssAnchor)
            assertEquals(4096L, stats.videoSizeBytes)
            assertTrue(writer.intrinsicsFile.readText().contains("estimated_pinhole"))
            assertTrue(writer.manifestFile.readText().contains("georelief-kvslam-capture"))
            assertEquals(2, writer.telemetryFile.readLines().filter { it.isNotBlank() }.size)

            val session = SurveySession(
                id = 7L,
                name = "测试测区",
                createdAtMs = startMs,
                updatedAtMs = startMs + 2500L,
                originLat = 30.25,
                originLon = 120.16,
                slamCount = 1
            )
            val capture = SlamCapture(
                id = 1L,
                sessionId = 7L,
                captureNumber = 1,
                captureCode = "S001",
                directoryName = slamDir.name,
                directoryPath = slamDir.absolutePath,
                startedAtMs = startMs,
                durationMs = stats.durationMs,
                width = 1280,
                height = 720,
                fps = 30,
                telemetrySampleCount = stats.telemetrySampleCount,
                hasGnssAnchor = stats.hasGnssAnchor,
                videoSizeBytes = stats.videoSizeBytes
            )

            val out = ByteArrayOutputStream()
            val slamEntries = listOf(
                "slam/${slamDir.name}/video.mp4" to writer.videoFile,
                "slam/${slamDir.name}/telemetry.jsonl" to writer.telemetryFile,
                "slam/${slamDir.name}/camera_intrinsics.json" to writer.intrinsicsFile,
                "slam/${slamDir.name}/manifest.json" to writer.manifestFile
            )
            SurveyExporter.writeArchiveWithSlam(
                output = out,
                files = emptyList(),
                formats = listOf(ExportFormat.CSV, ExportFormat.PHOTOS_CSV),
                slamEntries = slamEntries,
                slamSummaryCsv = "capture_code\n${capture.captureCode}\n"
            ) { "stub-${it.ext}" }

            val entries = mutableMapOf<String, ByteArray>()
            ZipInputStream(out.toByteArray().inputStream()).use { zis ->
                var e = zis.nextEntry
                while (e != null) {
                    entries[e.name] = zis.readBytes()
                    e = zis.nextEntry
                }
            }
            assertTrue(entries.containsKey("survey.slam.csv"))
            assertTrue(entries.containsKey("slam/${slamDir.name}/video.mp4"))
            assertTrue(entries.containsKey("slam/${slamDir.name}/telemetry.jsonl"))
            assertTrue(entries.containsKey("slam/${slamDir.name}/camera_intrinsics.json"))
            assertTrue(entries.containsKey("slam/${slamDir.name}/manifest.json"))
            assertEquals(4096, entries["slam/${slamDir.name}/video.mp4"]!!.size)
            assertTrue(entries["survey.slam.csv"]!!.decodeToString().contains("S001"))
        } finally {
            tempRoot.deleteRecursively()
        }
    }
}
