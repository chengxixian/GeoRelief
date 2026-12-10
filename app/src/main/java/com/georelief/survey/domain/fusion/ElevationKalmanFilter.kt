package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.model.FixQuality
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * 2-State Elevation Kalman Filter fusing GNSS orthometric (MSL) altitude with
 * high-rate Barometric altimeter readings.
 *
 * State vector x = [h, b]^T:
 *   h : true orthometric elevation (meters above MSL)
 *   b : barometric altitude bias (h_baro = h + b) caused by ambient atmospheric pressure drift
 *
 * High-rate barometer updates instantaneously capture relative slope/step changes (0.05-0.15 m),
 * while quality-weighted GNSS updates continuously anchor absolute height and track slow weather drift in b.
 *
 * Accelerometer data is NEVER used to compute altitude; only a binary stationary flag from the
 * accelerometer anti-drift guard is accepted to freeze random-walk elevation drift while standing still.
 */
class ElevationKalmanFilter {

    private var h = 0.0
    private var b = 0.0

    // 2x2 symmetric covariance matrix P = [[p00, p01], [p10, p11]]
    private var p00 = 100.0
    private var p01 = 0.0
    private var p11 = 100.0

    private var initialized = false
    private var stationary = false
    private var lastBaroAltM: Double? = null
    private var lastUpdateMs = 0L
    private var consecutiveGnssOutliers = 0

    // Process noise spectral densities (tuned for pedestrian/field terrain surveying)
    private val qElevationWalkM2PerSec = 0.85   // allows natural walking climbs/descents (~0.92 m/sqrt(s))
    private val qBaroBiasDriftM2PerSec = 0.0004 // atmospheric drift ~2 cm/sqrt(s)
    private val rBaroBaseM2 = 0.09 * 0.09        // barometer measurement noise ~9 cm 1-sigma

    val isInitialized: Boolean get() = initialized
    val isStationary: Boolean get() = stationary
    val elevationM: Double get() = h
    val baroBiasM: Double get() = b
    val elevationStdM: Double get() = sqrt(max(0.001, p00))

    @Synchronized
    fun reset() {
        initialized = false
        stationary = false
        h = 0.0
        b = 0.0
        p00 = 100.0
        p01 = 0.0
        p11 = 100.0
        lastBaroAltM = null
        lastUpdateMs = 0L
        consecutiveGnssOutliers = 0
    }

    /**
     * Updates the stationary anti-drift flag from the accelerometer drift guard.
     * Does NOT alter altitude directly; only suppresses elevation drift while stationary.
     */
    @Synchronized
    fun setStationary(isStationary: Boolean) {
        stationary = isStationary
    }

    /**
     * Calibrates the filter to a known benchmark elevation (e.g., survey control monument).
     */
    @Synchronized
    fun calibrateBenchmark(knownElevationM: Double) {
        h = knownElevationM
        p00 = 0.04 // 0.2m 1-sigma trust at calibrated point
        lastBaroAltM?.let { baro ->
            b = baro - knownElevationM
            p01 = 0.0
            p11 = 0.25
        }
        initialized = true
        consecutiveGnssOutliers = 0
    }

    /**
     * Calibrates the filter using a joint GNSS + Barometer static calibration result.
     * Anchors absolute orthometric elevation and locks the ambient barometric altitude bias.
     */
    @Synchronized
    fun calibrateWithSatelliteAndBarometer(
        calibratedElevationM: Double,
        elevationSigmaM: Double,
        meanBaroAltM: Double?,
        timestampMs: Long = System.currentTimeMillis()
    ) {
        h = calibratedElevationM
        p00 = (elevationSigmaM * elevationSigmaM).coerceIn(0.04, 4.0)
        val baroRef = meanBaroAltM ?: lastBaroAltM
        if (baroRef != null) {
            lastBaroAltM = baroRef
            b = baroRef - calibratedElevationM
            p01 = 0.0
            p11 = 0.16
        }
        initialized = true
        lastUpdateMs = timestampMs
        consecutiveGnssOutliers = 0
    }

    @Synchronized
    fun updateBarometer(baroAltM: Double, timestampMs: Long): Double {
        lastBaroAltM = baroAltM
        if (!initialized) {
            // Wait for first GNSS anchor or initialize bias once GNSS arrives
            lastUpdateMs = timestampMs
            return baroAltM
        }

        predictTo(timestampMs)

        // Anti-drift guard: while stationary, absorb small barometric wind/weather fluctuations
        // into the pressure bias b instead of drifting the locked elevation h.
        if (stationary) {
            val innovation = baroAltM - (h + b)
            b += 0.15 * innovation
            return h
        }

        // Measurement model: z = h + b + v, H = [1, 1]
        val y = baroAltM - (h + b)
        val s = p00 + 2.0 * p01 + p11 + rBaroBaseM2
        if (s <= 1e-9) return h

        val k0 = (p00 + p01) / s
        val k1 = (p01 + p11) / s

        h += k0 * y
        b += k1 * y

        val newP00 = p00 - k0 * (p00 + p01)
        val newP01 = p01 - k0 * (p01 + p11)
        val newP11 = p11 - k1 * (p01 + p11)

        p00 = max(1e-4, newP00)
        p01 = newP01
        p11 = max(1e-4, newP11)

        return h
    }

    /**
     * Updates filter with a GNSS orthometric altitude observation.
     * Returns true if the observation was accepted, false if rejected as a multipath outlier.
     */
    @Synchronized
    fun updateGnss(
        gnssMslAltM: Double,
        verticalAccuracyM: Float,
        hdop: Double?,
        satellitesUsed: Int,
        avgCn0DbHz: Double,
        fixQuality: FixQuality,
        timestampMs: Long
    ): Boolean {
        val effectiveSigma = computeEffectiveGnssSigma(
            verticalAccuracyM = verticalAccuracyM,
            hdop = hdop,
            satellitesUsed = satellitesUsed,
            avgCn0DbHz = avgCn0DbHz,
            fixQuality = fixQuality
        )
        val rGnss = effectiveSigma * effectiveSigma

        if (!initialized) {
            h = gnssMslAltM
            p00 = rGnss.coerceAtLeast(0.25)
            p01 = 0.0
            lastBaroAltM?.let { baro ->
                b = baro - gnssMslAltM
                p11 = rGnss.coerceAtLeast(1.0)
            } ?: run {
                b = 0.0
                p11 = 100.0
            }
            initialized = true
            lastUpdateMs = timestampMs
            consecutiveGnssOutliers = 0
            return true
        }

        predictTo(timestampMs)

        // Measurement model: z = h + v, H = [1, 0]
        val y = gnssMslAltM - h
        val s = p00 + rGnss
        if (s <= 1e-9) return false

        // Innovation gating: reject sudden multipath jumps (> 3.5 sigma),
        // unless 4 consecutive fixes agree (indicates real re-convergence / post-tunnel shift).
        val mahalanobisSq = (y * y) / s
        if (mahalanobisSq > 12.25 && abs(y) > 3.0) {
            consecutiveGnssOutliers++
            if (consecutiveGnssOutliers < 4) {
                return false
            }
            // Re-converge gently when persistent offset occurs
            p00 += rGnss * 0.5
        }
        consecutiveGnssOutliers = 0

        val k0 = p00 / (p00 + rGnss)
        val k1 = p01 / (p00 + rGnss)

        h += k0 * y
        b += k1 * y

        val oldP00 = p00
        val oldP01 = p01
        p00 = max(1e-4, oldP00 - k0 * oldP00)
        p01 = oldP01 - k0 * oldP01
        p11 = max(1e-4, p11 - k1 * oldP01)

        return true
    }

    private fun predictTo(timestampMs: Long) {
        if (lastUpdateMs == 0L) {
            lastUpdateMs = timestampMs
            return
        }
        val dt = ((timestampMs - lastUpdateMs) / 1000.0).coerceIn(0.0, 10.0)
        lastUpdateMs = timestampMs
        if (dt <= 0.0) return

        // When stationary (detected by accelerometer anti-drift guard), freeze elevation
        // random-walk growth so height does not drift while standing still.
        val elevNoise = when {
            stationary -> 0.0
            lastBaroAltM != null -> qElevationWalkM2PerSec
            else -> 0.35
        }
        p00 += elevNoise * dt
        p11 += qBaroBiasDriftM2PerSec * dt
    }

    companion object {
        fun computeEffectiveGnssSigma(
            verticalAccuracyM: Float,
            hdop: Double?,
            satellitesUsed: Int,
            avgCn0DbHz: Double,
            fixQuality: FixQuality
        ): Double {
            val baseSigma = when {
                fixQuality == FixQuality.RTK_FIXED -> 0.05
                fixQuality == FixQuality.RTK_FLOAT -> 0.35
                verticalAccuracyM in 0.05f..150f -> verticalAccuracyM.toDouble()
                else -> 12.0
            }

            var penalty = 1.0
            if (hdop != null && hdop > 2.0) {
                penalty *= (hdop / 2.0).coerceAtMost(3.0)
            }
            if (satellitesUsed in 1..5) {
                penalty *= (6.0 / satellitesUsed).pow(0.7)
            }
            if (avgCn0DbHz in 1.0..24.0) {
                penalty *= 1.6
            } else if (avgCn0DbHz >= 34.0) {
                penalty *= 0.85
            }
            return (baseSigma * penalty).coerceIn(0.03, 60.0)
        }
    }
}
