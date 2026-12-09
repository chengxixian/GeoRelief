package com.georelief.survey.domain.model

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
    val lastUpdateMs: Long = 0L
)

data class SurveySession(
    val id: Long = 0L,
    val name: String,
    val createdAtMs: Long,
    val updatedAtMs: Long,
    val originLat: Double,
    val originLon: Double,
    val isSimulated: Boolean = false,
    val notes: String = "",
    val pointCount: Int = 0
)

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
