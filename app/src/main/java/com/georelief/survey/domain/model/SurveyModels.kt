package com.georelief.survey.domain.model

import androidx.compose.runtime.Immutable

enum class FixQuality(val code: Int, val label: String) {
    INVALID(0, "无定位"),
    GNSS_SINGLE(1, "单点 GNSS"),
    DGPS(2, "差分 DGPS"),
    PPS(3, "PPS 精密"),
    RTK_FIXED(4, "RTK 固定解"),
    RTK_FLOAT(5, "RTK 浮点解"),
    ESTIMATED(6, "惯导/气压推算"),
    SIMULATED(99, "模拟演练");

    val isHighPrecision: Boolean
        get() = this == RTK_FIXED || this == RTK_FLOAT || this == DGPS

    companion object {
        fun fromNmeaCode(code: Int): FixQuality =
            entries.firstOrNull { it.code == code } ?: INVALID
    }
}

@Immutable
data class ConstellationStats(
    val totalVisible: Int = 0,
    val usedInFix: Int = 0,
    val gpsCount: Int = 0,
    val bdsCount: Int = 0,
    val galileoCount: Int = 0,
    val glonassCount: Int = 0,
    val qzssCount: Int = 0,
    val avgCn0DbHz: Double = 0.0,
    val maxCn0DbHz: Double = 0.0,
    val hasDualFrequency: Boolean = false
)

/**
 * Isolated high-frequency 3D camera attitude state so compass / horizon HUD updates
 * never trigger recomposition of GNSS, map, 3D, or list screens.
 */
@Immutable
data class CameraAttitudeState(
    val azimuthDeg: Double = 0.0,
    val pitchDeg: Double = 0.0,
    val rollDeg: Double = 0.0,
    val directionLabel: String = "--",
    val isValid: Boolean = false
)

@Immutable
data class LiveTelemetry(
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val fusedAltM: Double = 0.0,
    val rawGnssMslM: Double = 0.0,
    val ellipsoidAltM: Double = 0.0,
    val geoidOffsetM: Double = 0.0,
    val geoidSource: String = "未校正",
    val baroAltM: Double? = null,
    val pressureHpa: Double? = null,
    val baroAvailable: Boolean = false,
    val baroBiasM: Double = 0.0,
    val isStationary: Boolean = false,
    val hAccuracyM: Float = 999f,
    val vAccuracyM: Float = 999f,
    val fusedVUncertaintyM: Double = 99.0,
    val hdop: Double? = null,
    val speedMps: Float = 0f,
    val bearingDeg: Float = 0f,
    val fixQuality: FixQuality = FixQuality.INVALID,
    val constellations: ConstellationStats = ConstellationStats(),
    val rawMeasurementsSupported: Boolean = false,
    val hasGnssFix: Boolean = false,
    val hasValidAltitude: Boolean = false,
    val lastUpdateMs: Long = 0L,
    val cameraAzimuthDeg: Double = 0.0,
    val cameraPitchDeg: Double = 0.0,
    val cameraRollDeg: Double = 0.0,
    val cameraDirectionLabel: String = "--",
    val cameraOrientationValid: Boolean = false
)

@Immutable
data class SurveySession(
    val id: Long = 0L,
    val name: String,
    val createdAtMs: Long,
    val updatedAtMs: Long,
    val originLat: Double,
    val originLon: Double,
    val isSimulated: Boolean = false,
    val notes: String = "",
    val pointCount: Int = 0,
    val photoCount: Int = 0,
    val slamCount: Int = 0
)

@Immutable
data class SlamCapture(
    val id: Long = 0L,
    val sessionId: Long,
    val captureNumber: Int,
    val captureCode: String,
    val directoryName: String,
    val directoryPath: String,
    val videoFileName: String = "video.mp4",
    val telemetryFileName: String = "telemetry.jsonl",
    val intrinsicsFileName: String = "camera_intrinsics.json",
    val startedAtMs: Long,
    val durationMs: Long,
    val width: Int,
    val height: Int,
    val fps: Int,
    val telemetrySampleCount: Int,
    val hasGnssAnchor: Boolean,
    val videoSizeBytes: Long = 0L,
    val note: String = ""
)

@Immutable
data class SurveyPhoto(
    val id: Long = 0L,
    val sessionId: Long,
    val pointId: Long? = null,
    val photoNumber: Int,
    val photoCode: String,
    val fileName: String,
    val filePath: String,
    val timestampMs: Long,
    val latitude: Double,
    val longitude: Double,
    val eastM: Double,
    val northM: Double,
    val fusedAltM: Double,
    val rawGnssAltM: Double,
    val ellipsoidAltM: Double,
    val azimuthDeg: Double,
    val directionLabel: String,
    val pitchDeg: Double,
    val rollDeg: Double = 0.0,
    val focalLengthMm: Double? = null,
    val equivFocal35mm: Double? = null,
    val hAccuracyM: Float = 999f,
    val vAccuracyM: Float = 999f
)

@Immutable
data class SurveyPoint(
    val id: Long = 0L,
    val sessionId: Long,
    val timestampMs: Long,
    val latitude: Double,
    val longitude: Double,
    val eastM: Double,
    val northM: Double,
    val fusedAltM: Double,
    val rawGnssAltM: Double,
    val ellipsoidAltM: Double,
    val geoidOffsetM: Double,
    val baroAltM: Double? = null,
    val pressureHpa: Double? = null,
    val hAccuracyM: Float,
    val vAccuracyM: Float,
    val hdop: Double? = null,
    val satellitesUsed: Int = 0,
    val avgCn0: Double = 0.0,
    val fixQuality: FixQuality = FixQuality.GNSS_SINGLE,
    val isControlPoint: Boolean = false,
    val note: String = ""
)

enum class ThemeMode(val label: String) {
    SYSTEM("跟随系统"),
    LIGHT("浅色"),
    DARK("深色")
}

enum class ColorPalette(val label: String, val seedColorHex: Long) {
    MONET("莫奈动态", 0xFF5B8C7A),
    FOREST_TEAL("森野青", 0xFF006B58),
    ALPINE_BLUE("松石蓝", 0xFF00639B),
    CANYON_AMBER("落日赭", 0xFF9A4520),
    TWILIGHT_VIOLET("暮山紫", 0xFF6B4FA2)
}

@Immutable
data class SurveySettings(
    val minDistanceM: Double = 1.5,
    val minElevDeltaM: Double = 0.25,
    val maxPointIntervalMs: Long = 5000L,
    val maxVAccuracyFilterM: Float = 25f,
    val staticAverageDurationSec: Int = 8,
    val gridCellSizeM: Double = 2.0,
    val contourIntervalM: Double = 0.5,
    val themeMode: ThemeMode = ThemeMode.SYSTEM,
    val colorPalette: ColorPalette = ColorPalette.MONET
)

@Immutable
data class StaticAverageProgress(
    val isRunning: Boolean = false,
    val elapsedSec: Int = 0,
    val targetSec: Int = 8,
    val sampleCount: Int = 0,
    val currentLat: Double = 0.0,
    val currentLon: Double = 0.0,
    val currentAltM: Double = 0.0,
    val estimatedSigmaH: Double = 0.0,
    val estimatedSigmaV: Double = 0.0
)

/**
 * State of satellite + barometer absolute MSL altitude calibration before and during surveying.
 */
@Immutable
data class AltitudeCalibrationState(
    val isCalibrating: Boolean = false,
    val waitingForFix: Boolean = false,
    val isCalibrated: Boolean = false,
    val elapsedSec: Int = 0,
    val targetSec: Int = 5,
    val gnssSampleCount: Int = 0,
    val baroSampleCount: Int = 0,
    val liveEstimateAltM: Double? = null,
    val calibratedAltM: Double? = null,
    val calibratedSigmaM: Double? = null,
    val calibratedPressureHpa: Double? = null,
    val calibratedBaroBiasM: Double? = null,
    val usedBarometer: Boolean = false,
    val calibrationCount: Int = 0,
    val lastCalibratedAtMs: Long = 0L,
    val autoStartAfterCalibration: Boolean = false,
    val isMidSurveyCalibration: Boolean = false
)

enum class SurfacePatchType(val label: String) {
    FLAT("平地"),
    SLOPE("坡面");

    companion object {
        fun fromName(name: String): SurfacePatchType =
            entries.firstOrNull { it.name == name } ?: FLAT
    }
}

@Immutable
data class SurfaceVertex2D(
    val eastM: Double,
    val northM: Double
)

/**
 * A user-defined flat plane (z = c) or sloped plane (z = a*E + b*N + c)
 * fitted from 3 or more measured/selected survey points.
 */
@Immutable
data class SurfacePatch(
    val id: Long = 0L,
    val sessionId: Long,
    val type: SurfacePatchType,
    val name: String,
    val polygonVertices: List<SurfaceVertex2D>,
    val sourcePointIds: List<Long>,
    val planeA: Double,
    val planeB: Double,
    val planeC: Double,
    val slopeDeg: Double,
    val aspectDeg: Double,
    val areaM2: Double,
    val rmseM: Double,
    val createdAtMs: Long = System.currentTimeMillis()
) {
    fun evaluateElevation(eastM: Double, northM: Double): Double =
        planeA * eastM + planeB * northM + planeC
}

/**
 * Interactive state when the user is measuring 3+ points in the field
 * to generate a flat area or a sloped surface.
 */
@Immutable
data class SurfaceMeasureState(
    val isActive: Boolean = false,
    val type: SurfacePatchType = SurfacePatchType.FLAT,
    val collectedPoints: List<SurveyPoint> = emptyList()
)
