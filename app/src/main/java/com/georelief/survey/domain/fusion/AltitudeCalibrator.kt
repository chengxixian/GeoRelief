package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.model.FixQuality
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

data class AltitudeCalibrationResult(
    val calibratedAltM: Double,
    val sigmaVerticalM: Double,
    val meanBaroAltM: Double?,
    val meanPressureHpa: Double?,
    val baroBiasM: Double?,
    val gnssSampleCount: Int,
    val baroSampleCount: Int,
    val usedBarometer: Boolean,
    val calibratedLat: Double? = null,
    val calibratedLon: Double? = null,
    val sigmaHorizontalM: Double? = null
)

/**
 * Accumulates synchronous GNSS orthometric altitude + barometric pressure observations
 * to compute a robust, outlier-filtered baseline elevation and lock the barometer bias.
 */
class AltitudeCalibrator {

    private data class GnssSample(
        val mslAltM: Double,
        val effectiveSigmaM: Double,
        val lat: Double? = null,
        val lon: Double? = null,
        val effectiveHSigmaM: Double? = null
    )

    private data class BaroSample(
        val baroAltM: Double,
        val pressureHpa: Double
    )

    private val gnssSamples = mutableListOf<GnssSample>()
    private val baroSamples = mutableListOf<BaroSample>()

    val gnssCount: Int get() = gnssSamples.size
    val baroCount: Int get() = baroSamples.size

    fun clear() {
        gnssSamples.clear()
        baroSamples.clear()
    }

    fun addGnssSample(
        gnssMslAltM: Double,
        verticalAccuracyM: Float,
        hdop: Double?,
        satellitesUsed: Int,
        avgCn0DbHz: Double,
        fixQuality: FixQuality,
        hasDualFrequency: Boolean = false,
        lat: Double? = null,
        lon: Double? = null,
        hAccuracyM: Float? = null
    ) {
        val sigma = ElevationKalmanFilter.computeEffectiveGnssSigma(
            verticalAccuracyM = verticalAccuracyM,
            hdop = hdop,
            satellitesUsed = satellitesUsed,
            avgCn0DbHz = avgCn0DbHz,
            fixQuality = fixQuality,
            hasDualFrequency = hasDualFrequency
        )
        val hSigma = hAccuracyM?.let {
            HorizontalKalmanFilter.computeEffectiveHorizontalSigma(
                hAccuracyM = it,
                hdop = hdop,
                satellitesUsed = satellitesUsed,
                avgCn0DbHz = avgCn0DbHz,
                hasDualFrequency = hasDualFrequency,
                fixQuality = fixQuality
            )
        }
        gnssSamples += GnssSample(
            mslAltM = gnssMslAltM,
            effectiveSigmaM = sigma,
            lat = lat,
            lon = lon,
            effectiveHSigmaM = hSigma
        )
    }

    fun addBaroSample(baroAltM: Double, pressureHpa: Double) {
        baroSamples += BaroSample(baroAltM = baroAltM, pressureHpa = pressureHpa)
    }

    fun computeResult(): AltitudeCalibrationResult? {
        if (gnssSamples.isEmpty()) return null

        // Robust MAD outlier filtering when >= 4 GNSS samples are available
        val filteredGnss = if (gnssSamples.size >= 4) {
            val sortedAlts = gnssSamples.map { it.mslAltM }.sorted()
            val median = sortedAlts[sortedAlts.size / 2]
            val deviations = sortedAlts.map { abs(it - median) }.sorted()
            val mad = deviations[deviations.size / 2]
            val threshold = max(2.5 * 1.4826 * mad, 3.0)
            val kept = gnssSamples.filter { abs(it.mslAltM - median) <= threshold }
            if (kept.isNotEmpty()) kept else gnssSamples
        } else {
            gnssSamples
        }

        var wSum = 0.0
        var wzSum = 0.0
        for (s in filteredGnss) {
            val w = 1.0 / (s.effectiveSigmaM * s.effectiveSigmaM)
            wSum += w
            wzSum += w * s.mslAltM
        }
        val meanAlt = wzSum / wSum
        val formalSigma = sqrt(1.0 / wSum)

        val empiricalSigma = if (filteredGnss.size >= 2) {
            var sumSq = 0.0
            for (s in filteredGnss) {
                val d = s.mslAltM - meanAlt
                sumSq += d * d
            }
            val n = filteredGnss.size.toDouble()
            sqrt(sumSq / (n * (n - 1.0)))
        } else {
            0.0
        }
        val combinedSigma = max(formalSigma, empiricalSigma).coerceIn(0.15, 20.0)

        // Barometer trimmed mean for wind-gust immunity
        val meanBaroAlt: Double?
        val meanPressure: Double?
        if (baroSamples.isNotEmpty()) {
            val sortedBaro = baroSamples.sortedBy { it.baroAltM }
            val trimmed = if (sortedBaro.size >= 4) {
                sortedBaro.subList(1, sortedBaro.size - 1)
            } else {
                sortedBaro
            }
            meanBaroAlt = trimmed.map { it.baroAltM }.average()
            meanPressure = trimmed.map { it.pressureHpa }.average()
        } else {
            meanBaroAlt = null
            meanPressure = null
        }

        val bias = meanBaroAlt?.let { it - meanAlt }

        // Optional horizontal static coordinate refinement across calibration samples
        val horizSamples = gnssSamples.filter { it.lat != null && it.lon != null && it.effectiveHSigmaM != null }
        var calLat: Double? = null
        var calLon: Double? = null
        var sigmaH: Double? = null
        if (horizSamples.isNotEmpty()) {
            var hwSum = 0.0
            var hLatSum = 0.0
            var hLonSum = 0.0
            for (s in horizSamples) {
                val hs = s.effectiveHSigmaM!!.coerceAtLeast(0.05)
                val w = 1.0 / (hs * hs)
                hwSum += w
                hLatSum += w * s.lat!!
                hLonSum += w * s.lon!!
            }
            calLat = hLatSum / hwSum
            calLon = hLonSum / hwSum
            sigmaH = sqrt(1.0 / hwSum).coerceIn(0.05, 25.0)
        }

        return AltitudeCalibrationResult(
            calibratedAltM = meanAlt,
            sigmaVerticalM = combinedSigma,
            meanBaroAltM = meanBaroAlt,
            meanPressureHpa = meanPressure,
            baroBiasM = bias,
            gnssSampleCount = filteredGnss.size,
            baroSampleCount = baroSamples.size,
            usedBarometer = meanBaroAlt != null,
            calibratedLat = calLat,
            calibratedLon = calLon,
            sigmaHorizontalM = sigmaH
        )
    }
}
