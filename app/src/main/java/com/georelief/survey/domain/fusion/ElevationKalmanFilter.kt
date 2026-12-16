package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.model.FixQuality
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Barometer-Anchored Decoupled Elevation Filter.
 *
 * Design principles:
 * 1. **Barometer as primary real-time anchor**: Once calibrated/initialized, altitude is strictly
 *    anchored to the stable barometer: `h = baroAltM - b`. Vertical movement (`updateBarometer`)
 *    NEVER leaks into or mutates the barometric bias `b`, guaranteeing zero cumulative drift
 *    even after dozens of repeated up-and-down cycles.
 * 2. **Barometer-calibrated GNSS bias tracking**: Incoming GNSS orthometric altitudes are
 *    continuously validated against the barometer anchor (`b_obs = baroAltM - gnssAltM`).
 *    Multipath spikes and GNSS lag during vertical motion (`|dz/dt| > 0.35 m/s`) are rejected;
 *    only consistent GNSS observations slowly track real atmospheric pressure drift in `b`
 *    via a decoupled 1D Kalman bias filter with strict per-update rate limiting.
 * 3. **Accelerometer strictly for anti-drift**: Accelerometer data NEVER computes altitude.
 *    The binary `stationary` flag only suppresses micro-jitter when standing still without
 *    corrupting `b`.
 */
class ElevationKalmanFilter {

    private var h = 0.0
    private var b = 0.0

    // Standalone GNSS variance (used only when no barometer is present)
    private var pHeightGnssOnly = 100.0
    // Decoupled 1D variance for barometric pressure bias b (m^2)
    private var pBias = 16.0

    private var initialized = false
    private var stationary = false
    private var lastBaroAltM: Double? = null
    private var prevBaroAltM: Double? = null
    private var lastBaroMs = 0L
    private var lastGnssMs = 0L
    private var baroVerticalSpeedMps = 0.0
    private var consecutiveGnssOutliers = 0
    private var isCalibratedAnchor = false

    // Ultra-slow weather pressure drift variance (~0.01 m/sqrt(s), ~0.08 m/min)
    private val qWeatherBiasDriftM2PerSec = 0.0001
    // Barometer repeatability floor (~5 cm 1-sigma)
    private val rBaroNoiseM2 = 0.05 * 0.05

    val isInitialized: Boolean get() = initialized
    val isStationary: Boolean get() = stationary
    val elevationM: Double get() = h
    val baroBiasM: Double get() = b
    val elevationStdM: Double
        get() = if (lastBaroAltM != null) {
            sqrt(max(rBaroNoiseM2, pBias + rBaroNoiseM2))
        } else {
            sqrt(max(0.01, pHeightGnssOnly))
        }

    @Synchronized
    fun reset() {
        initialized = false
        stationary = false
        isCalibratedAnchor = false
        h = 0.0
        b = 0.0
        pHeightGnssOnly = 100.0
        pBias = 16.0
        lastBaroAltM = null
        prevBaroAltM = null
        lastBaroMs = 0L
        lastGnssMs = 0L
        baroVerticalSpeedMps = 0.0
        consecutiveGnssOutliers = 0
    }

    /**
     * Updates the stationary anti-drift flag from the accelerometer drift guard.
     * Accelerometer NEVER participates in altitude calculation.
     */
    @Synchronized
    fun setStationary(isStationary: Boolean) {
        stationary = isStationary
        if (isStationary) {
            baroVerticalSpeedMps = 0.0
        }
    }

    /**
     * Calibrates the filter to a known benchmark MSL elevation and locks the barometer anchor.
     */
    @Synchronized
    fun calibrateBenchmark(knownElevationM: Double) {
        h = knownElevationM
        pHeightGnssOnly = 0.04
        lastBaroAltM?.let { baro ->
            b = baro - knownElevationM
            pBias = 0.04
        }
        initialized = true
        isCalibratedAnchor = true
        consecutiveGnssOutliers = 0
    }

    /**
     * Calibrates the filter using a joint Satellite (GNSS MSL) + Barometer calibration result.
     * Locks absolute MSL altitude and establishes the barometer anchor offset `b = baroAlt - mslAlt`.
     */
    @Synchronized
    fun calibrateWithSatelliteAndBarometer(
        calibratedElevationM: Double,
        elevationSigmaM: Double,
        meanBaroAltM: Double?,
        timestampMs: Long = System.currentTimeMillis()
    ) {
        val sigmaSq = (elevationSigmaM * elevationSigmaM).coerceIn(0.04, 4.0)
        h = calibratedElevationM
        pHeightGnssOnly = sigmaSq
        val baroRef = meanBaroAltM ?: lastBaroAltM
        if (baroRef != null) {
            lastBaroAltM = baroRef
            prevBaroAltM = baroRef
            lastBaroMs = timestampMs
            b = baroRef - calibratedElevationM
            pBias = sigmaSq.coerceAtMost(0.64)
        }
        initialized = true
        isCalibratedAnchor = true
        lastGnssMs = timestampMs
        baroVerticalSpeedMps = 0.0
        consecutiveGnssOutliers = 0
    }

    /**
     * Primary real-time elevation update anchored to the barometer.
     * Vertical motion NEVER alters `b`, eliminating cumulative up/down drift.
     */
    @Synchronized
    fun updateBarometer(baroAltM: Double, timestampMs: Long): Double {
        val prev = prevBaroAltM
        if (prev != null && lastBaroMs > 0L) {
            val dt = ((timestampMs - lastBaroMs) / 1000.0).coerceIn(0.02, 5.0)
            val instVz = (baroAltM - prev) / dt
            baroVerticalSpeedMps = 0.35 * instVz + 0.65 * baroVerticalSpeedMps
        }
        prevBaroAltM = baroAltM
        lastBaroAltM = baroAltM
        lastBaroMs = timestampMs

        if (!initialized) {
            return baroAltM
        }

        val anchoredAlt = baroAltM - b
        if (stationary) {
            // While completely stationary, suppress tiny wind-gust jitter (< 0.12 m)
            // without ever mutating the barometer bias `b`.
            if (abs(anchoredAlt - h) < 0.12) {
                return h
            }
        }
        h = anchoredAlt
        return h
    }

    /**
     * Calibrates GNSS altitude observations against the stable barometer anchor.
     * Returns true if accepted, false if rejected as a multipath spike or motion-lag outlier.
     */
    @Synchronized
    fun updateGnss(
        gnssMslAltM: Double,
        verticalAccuracyM: Float,
        hdop: Double?,
        satellitesUsed: Int,
        avgCn0DbHz: Double,
        fixQuality: FixQuality,
        timestampMs: Long,
        hasDualFrequency: Boolean = false
    ): Boolean {
        val effectiveSigma = computeEffectiveGnssSigma(
            verticalAccuracyM = verticalAccuracyM,
            hdop = hdop,
            satellitesUsed = satellitesUsed,
            avgCn0DbHz = avgCn0DbHz,
            fixQuality = fixQuality,
            hasDualFrequency = hasDualFrequency
        )
        val rGnss = effectiveSigma * effectiveSigma

        if (!initialized) {
            h = gnssMslAltM
            pHeightGnssOnly = rGnss.coerceAtLeast(0.25)
            lastBaroAltM?.let { baro ->
                b = baro - gnssMslAltM
                pBias = rGnss.coerceIn(0.25, 16.0)
            } ?: run {
                b = 0.0
                pBias = 16.0
            }
            initialized = true
            lastGnssMs = timestampMs
            consecutiveGnssOutliers = 0
            return true
        }

        val dtGnss = if (lastGnssMs > 0L) {
            ((timestampMs - lastGnssMs) / 1000.0).coerceIn(0.0, 15.0)
        } else {
            1.0
        }
        lastGnssMs = timestampMs

        val baro = lastBaroAltM
        if (baro != null) {
            // Barometer-anchored mode: use GNSS ONLY to slowly calibrate atmospheric bias `b`.
            // 1. Predict slow weather drift on bias variance
            pBias = (pBias + qWeatherBiasDriftM2PerSec * dtGnss).coerceAtMost(25.0)

            // 2. Compute residual against the barometer-anchored altitude
            val baroAnchoredAlt = baro - b
            val residual = gnssMslAltM - baroAnchoredAlt
            val innovationVar = pBias + rGnss
            if (innovationVar <= 1e-9) return false

            // 3. Reject GNSS lag during active vertical climbs/descents (barometer is authoritative)
            if (abs(baroVerticalSpeedMps) > 0.35 && abs(residual) > 0.8) {
                return false
            }

            // 4. Mahalanobis gating anchored on barometer: reject GNSS multipath spikes (> 3.0 sigma)
            val mahalanobisSq = (residual * residual) / innovationVar
            if (mahalanobisSq > 9.0 && abs(residual) > 2.5) {
                consecutiveGnssOutliers++
                if (consecutiveGnssOutliers < 5) {
                    return false
                }
                // Only gently relax if 5 consecutive fixes agree on a persistent shift
                pBias += rGnss * 0.15
            }
            consecutiveGnssOutliers = 0

            // 5. Decoupled ultra-slow 1D Kalman update on barometer bias `b`
            //    b_obs = baro - gnssMslAltM, so (b_obs - b) = -residual
            val kBias = pBias / (pBias + rGnss)
            val rawDeltaB = -kBias * residual

            // Clamp single-step bias shift when calibrated so noisy GNSS cannot pull the anchor
            val maxStep = if (isCalibratedAnchor) {
                (0.04 * dtGnss.coerceAtLeast(0.5)).coerceIn(0.02, 0.15)
            } else {
                (0.25 * dtGnss.coerceAtLeast(0.5)).coerceIn(0.10, 1.0)
            }
            val deltaB = rawDeltaB.coerceIn(-maxStep, maxStep)

            b += deltaB
            pBias = max(0.02, (1.0 - kBias) * pBias)

            // Re-anchor altitude strictly to barometer - b
            h = baro - b
            return true
        } else {
            // Fallback when device has no barometer: 1D GNSS Kalman filter with stationary lock
            val elevNoise = if (stationary) 0.0 else 0.35
            pHeightGnssOnly += elevNoise * dtGnss

            val y = gnssMslAltM - h
            val s = pHeightGnssOnly + rGnss
            if (s <= 1e-9) return false

            val mahalanobisSq = (y * y) / s
            if (mahalanobisSq > 12.25 && abs(y) > 3.0) {
                consecutiveGnssOutliers++
                if (consecutiveGnssOutliers < 4) return false
                pHeightGnssOnly += rGnss * 0.5
            }
            consecutiveGnssOutliers = 0

            val k = pHeightGnssOnly / (pHeightGnssOnly + rGnss)
            h += k * y
            pHeightGnssOnly = max(0.01, (1.0 - k) * pHeightGnssOnly)
            return true
        }
    }

    companion object {
        fun computeEffectiveGnssSigma(
            verticalAccuracyM: Float,
            hdop: Double?,
            satellitesUsed: Int,
            avgCn0DbHz: Double,
            fixQuality: FixQuality,
            hasDualFrequency: Boolean = false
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
            if (hasDualFrequency && fixQuality != FixQuality.RTK_FIXED) {
                penalty *= 0.78
            }
            return (baseSigma * penalty).coerceIn(0.03, 60.0)
        }
    }
}
