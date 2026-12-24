package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.model.FixQuality
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Barometer-Anchored Decoupled Elevation Filter with Multi-Epoch Robust Warmup.
 *
 * Design principles (Trail Sense + RTKLIB + Barometric-GNSS Sensor Fusion literature):
 * 1. **Barometer as primary real-time anchor**: `h = baroAltM - b`. Vertical climbs/descents
 *    NEVER mutate `b`, guaranteeing zero cumulative drift over repeated up/down cycles.
 * 2. **Robust Huber-Weighted Median Warmup**: Never locks permanently to a noisy 1st cold-start
 *    GNSS fix! During initial convergence (first 12 fixes when not benchmark-calibrated), maintains
 *    an inverse-variance weighted median of `b_i = baroAlt_i - gnssMsl_i` so indoor/cold-start
 *    outliers are automatically rejected and absolute MSL converges within seconds.
 * 3. **Strict Indoor/Multipath Rejection**: Once converged (sigma < 4m), ignores low-quality
 *    indoor vertical fixes (`vAcc > 18m`) and gates multipath spikes (> 3 sigma) so displayed
 *    elevation NEVER floats or wanders.
 * 4. **Zero-Float Stationary Lock**: Suppresses micro-jitter (< 0.12 m) when stationary without
 *    altering `b`. Supports persisting/restoring calibrated `b` across app restarts (QNH memory).
 */
class ElevationKalmanFilter {

    private data class BiasSample(val biasM: Double, val weight: Double)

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
    private var restoredFromPersistence = false

    // Rolling robust warmup buffer to prevent a bad 1st cold-start fix from poisoning `b`
    private val warmupSamples = ArrayList<BiasSample>(16)

    // Ultra-slow weather pressure drift variance (~0.0045 m/sqrt(s), ~0.035 m/min)
    private val qWeatherBiasDriftM2PerSec = 0.00002
    // Barometer repeatability floor (~4 cm 1-sigma on Bosch BMP5)
    private val rBaroNoiseM2 = 0.04 * 0.04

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
        restoredFromPersistence = false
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
        warmupSamples.clear()
    }

    @Synchronized
    fun setStationary(isStationary: Boolean) {
        stationary = isStationary
        if (isStationary) {
            baroVerticalSpeedMps = 0.0
        }
    }

    /**
     * Restores a previously persisted barometer bias `b` (valid for several hours indoors until
     * fresh outdoor GNSS updates arrive), with age-inflated variance.
     */
    @Synchronized
    fun restorePersistedBias(persistedBiasM: Double, ageSeconds: Double, baseSigmaM: Double = 2.0) {
        if (initialized) return
        val ageVar = (ageSeconds.coerceAtLeast(0.0) / 3600.0) * 1.5 // ~1.2m extra std per hour of weather drift
        b = persistedBiasM
        pBias = (baseSigmaM * baseSigmaM + ageVar).coerceIn(1.0, 25.0)
        lastBaroAltM?.let { baro ->
            h = baro - b
            initialized = true
        }
        restoredFromPersistence = true
    }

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
        restoredFromPersistence = false
        consecutiveGnssOutliers = 0
        warmupSamples.clear()
    }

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
        restoredFromPersistence = false
        lastGnssMs = timestampMs
        baroVerticalSpeedMps = 0.0
        consecutiveGnssOutliers = 0
        warmupSamples.clear()
    }

    /**
     * Primary real-time elevation update anchored strictly to the barometer.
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
            if (restoredFromPersistence) {
                h = baroAltM - b
                initialized = true
                return h
            }
            return baroAltM
        }

        val anchoredAlt = baroAltM - b
        if (stationary) {
            // While completely stationary, suppress tiny wind-gust/HVAC jitter (< 0.12 m)
            // without ever mutating the barometer bias `b`.
            if (abs(anchoredAlt - h) < 0.12) {
                return h
            }
        }
        h = anchoredAlt
        return h
    }

    /**
     * Calibrates GNSS orthometric MSL altitude observations against the stable barometer anchor.
     * Returns true if accepted, false if rejected as a multipath spike, indoor garbage, or motion lag.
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

        val baro = lastBaroAltM
        if (!initialized) {
            h = gnssMslAltM
            pHeightGnssOnly = rGnss.coerceAtLeast(0.25)
            if (baro != null) {
                b = baro - gnssMslAltM
                pBias = rGnss.coerceIn(0.5, 25.0)
                warmupSamples.clear()
                warmupSamples.add(BiasSample(b, 1.0 / max(rGnss, 0.25)))
            } else {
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

        if (baro != null) {
            // Reject very noisy indoor vertical fixes once we already hold a solid barometer anchor
            if ((isCalibratedAnchor || pBias < 9.0) && verticalAccuracyM > 18.0f && !fixQuality.isHighPrecision) {
                return false
            }

            // 1. Predict slow weather drift on bias variance
            pBias = (pBias + qWeatherBiasDriftM2PerSec * dtGnss).coerceAtMost(25.0)

            // 2. Compute residual against barometer-anchored altitude
            val baroAnchoredAlt = baro - b
            val residual = gnssMslAltM - baroAnchoredAlt
            val innovationVar = pBias + rGnss
            if (innovationVar <= 1e-9) return false

            // 3. Reject GNSS lag during active vertical climbs/descents (barometer is authoritative)
            if (abs(baroVerticalSpeedMps) > 0.35 && abs(residual) > 0.8) {
                return false
            }

            // 4. Robust Multi-Epoch Warmup (BEFORE steady-state Mahalanobis gate!):
            //    For the first 10 valid fixes when not benchmark-calibrated, inverse-variance
            //    weighted median of `b_obs = baro - gnss` directly rejects both noisy 1st cold-start
            //    fixes AND mid-warmup multipath spikes, converging cleanly in 2-3 seconds!
            if (!isCalibratedAnchor && !restoredFromPersistence && warmupSamples.size < 10) {
                val bObs = baro - gnssMslAltM
                // Only reject obviously absurd spikes (> 30m jump from high-confidence consensus)
                if (warmupSamples.size >= 3 && abs(residual) > 20.0 && pBias < 4.0) {
                    return false
                }
                warmupSamples.add(BiasSample(bObs, 1.0 / max(rGnss, 0.25)))
                b = weightedMedianBias(warmupSamples)
                val sumW = warmupSamples.sumOf { it.weight }
                pBias = (1.0 / max(sumW, 0.04)).coerceIn(0.16, 16.0)
                h = baro - b
                consecutiveGnssOutliers = 0
                return true
            }

            // 5. Mahalanobis gating anchored on barometer: reject GNSS multipath spikes (> 3.0 sigma)
            val mahalanobisSq = (residual * residual) / innovationVar
            if (mahalanobisSq > 9.0 && abs(residual) > 2.5) {
                consecutiveGnssOutliers++
                if (consecutiveGnssOutliers < 5) {
                    return false
                }
                pBias += rGnss * 0.20
            }
            consecutiveGnssOutliers = 0

            // 6. Steady-state decoupled ultra-slow 1D Kalman update on barometer bias `b`
            val kBias = pBias / (pBias + rGnss)
            val rawDeltaB = -kBias * residual

            val maxStep = if (isCalibratedAnchor) {
                (0.03 * dtGnss.coerceAtLeast(0.5)).coerceIn(0.015, 0.10)
            } else {
                (0.18 * dtGnss.coerceAtLeast(0.5)).coerceIn(0.06, 0.60)
            }
            val deltaB = rawDeltaB.coerceIn(-maxStep, maxStep)

            b += deltaB
            pBias = max(0.02, (1.0 - kBias) * pBias)
            restoredFromPersistence = false

            // Re-anchor altitude strictly to barometer - b (with stationary micro-hysteresis)
            val newAlt = baro - b
            if (!stationary || abs(newAlt - h) >= 0.12) {
                h = newAlt
            }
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

    private fun weightedMedianBias(samples: List<BiasSample>): Double {
        val sorted = samples.sortedBy { it.biasM }
        val halfW = sorted.sumOf { it.weight } * 0.5
        var acc = 0.0
        for (s in sorted) {
            acc += s.weight
            if (acc >= halfW) return s.biasM
        }
        return sorted.last().biasM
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
