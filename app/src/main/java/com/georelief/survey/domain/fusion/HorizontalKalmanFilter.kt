package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.FixQuality
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

data class FilteredHorizontalFix(
    val latitude: Double,
    val longitude: Double,
    val uncertaintyM: Double,
    val accepted: Boolean
)

/**
 * Innovation-Adaptive 2D East-North GNSS Kalman Filter with Stationary Anti-Drift Lock.
 *
 * Key upgrades over basic static-Q Kalman filtering:
 * 1. **Fixes cold-start stationary freeze**: Enforces a realistic GNSS covariance floor
 *    (never collapsing to fake 0.2m on single-point GNSS) AND triggers Innovation-Adaptive
 *    relaxation whenever fix accuracy improves markedly (e.g. L1+L5 locks on from 15m -> 2m),
 *    so the position converges rapidly to the true coordinate instead of freezing on a noisy 1st fix.
 * 2. **Rejects multipath spikes while stationary**: Strict 3-sigma Mahalanobis + distance gate.
 * 3. **Zero dead-reckoning drift**: Never integrates noisy step counts or raw accelerations.
 */
class HorizontalKalmanFilter {

    private var anchorLat = 0.0
    private var anchorLon = 0.0
    private var eastM = 0.0
    private var northM = 0.0
    private var pEastM2 = 25.0
    private var pNorthM2 = 25.0

    private var initialized = false
    private var stationary = false
    private var lastUpdateMs = 0L
    private var consecutiveOutliers = 0
    private var lastAcceptedSigmaH = 20.0

    val isInitialized: Boolean get() = initialized
    val currentUncertaintyM: Double
        get() = sqrt(max(0.04, 0.5 * (pEastM2 + pNorthM2)))

    @Synchronized
    fun reset() {
        initialized = false
        stationary = false
        anchorLat = 0.0
        anchorLon = 0.0
        eastM = 0.0
        northM = 0.0
        pEastM2 = 25.0
        pNorthM2 = 25.0
        lastUpdateMs = 0L
        consecutiveOutliers = 0
        lastAcceptedSigmaH = 20.0
    }

    @Synchronized
    fun setStationary(isStationary: Boolean) {
        stationary = isStationary
    }

    @Synchronized
    fun anchorStaticFix(lat: Double, lon: Double, sigmaHM: Double) {
        if (!initialized) {
            anchorLat = lat
            anchorLon = lon
            eastM = 0.0
            northM = 0.0
        } else {
            val (e, n) = GeoProjection.toLocalEnuMeters(lat, lon, anchorLat, anchorLon)
            eastM = e
            northM = n
        }
        val varM2 = (sigmaHM * sigmaHM).coerceIn(0.09, 9.0)
        pEastM2 = varM2
        pNorthM2 = varM2
        lastAcceptedSigmaH = sigmaHM
        initialized = true
        consecutiveOutliers = 0
    }

    @Synchronized
    fun updateGnss(
        lat: Double,
        lon: Double,
        hAccuracyM: Float,
        speedMps: Float,
        hdop: Double?,
        satellitesUsed: Int,
        avgCn0DbHz: Double,
        hasDualFrequency: Boolean,
        fixQuality: FixQuality,
        timestampMs: Long
    ): FilteredHorizontalFix {
        val sigmaH = computeEffectiveHorizontalSigma(
            hAccuracyM = hAccuracyM,
            hdop = hdop,
            satellitesUsed = satellitesUsed,
            avgCn0DbHz = avgCn0DbHz,
            hasDualFrequency = hasDualFrequency,
            fixQuality = fixQuality
        )
        val rVar = sigmaH * sigmaH

        if (!initialized) {
            anchorLat = lat
            anchorLon = lon
            eastM = 0.0
            northM = 0.0
            pEastM2 = rVar.coerceAtLeast(0.25)
            pNorthM2 = rVar.coerceAtLeast(0.25)
            lastAcceptedSigmaH = sigmaH
            initialized = true
            lastUpdateMs = timestampMs
            consecutiveOutliers = 0
            return FilteredHorizontalFix(lat, lon, currentUncertaintyM, true)
        }

        // Ignore very coarse fallback fixes (>45m) when we already have a sharp GNSS lock (<8m)
        if (sigmaH > 45.0 && currentUncertaintyM < 8.0) {
            val (curLat, curLon) = GeoProjection.toLatLon(eastM, northM, anchorLat, anchorLon)
            return FilteredHorizontalFix(curLat, curLon, currentUncertaintyM, false)
        }

        val (obsE, obsN) = GeoProjection.toLocalEnuMeters(lat, lon, anchorLat, anchorLon)
        val dt = ((timestampMs - lastUpdateMs) / 1000.0).coerceIn(0.1, 15.0)
        lastUpdateMs = timestampMs

        // Innovation-Adaptive convergence: if signal quality sharply improves (e.g. cold-start 15m -> L1+L5 2.5m),
        // expand covariance so the filter snaps smoothly onto the accurate fix instead of staying frozen!
        if (sigmaH < lastAcceptedSigmaH * 0.65 && lastAcceptedSigmaH > 3.5) {
            val boost = (lastAcceptedSigmaH * lastAcceptedSigmaH * 0.5).coerceIn(1.0, 64.0)
            pEastM2 = max(pEastM2, boost)
            pNorthM2 = max(pNorthM2, boost)
        }

        // When stationary, allow tiny slow convergence Q only while uncertainty is still coarse (>2m),
        // locking Q=0 once tightly converged so random wander averages down without drifting.
        val motionSigmaMps = if (stationary) {
            if (currentUncertaintyM > 2.0) 0.15 else 0.0
        } else {
            max(1.2, speedMps.toDouble().coerceIn(0.0, 12.0))
        }
        val qStep = motionSigmaMps * motionSigmaMps * dt
        pEastM2 = (pEastM2 + qStep).coerceAtMost(400.0)
        pNorthM2 = (pNorthM2 + qStep).coerceAtMost(400.0)

        val resE = obsE - eastM
        val resN = obsN - northM
        val innovE = pEastM2 + rVar
        val innovN = pNorthM2 + rVar
        val distM = hypot(resE, resN)
        val mahaSq = (resE * resE) / innovE + (resN * resN) / innovN

        // Reject wild multipath spikes when stationary or physically impossible single-epoch teleports
        val spikeGate = if (stationary) 9.0 else 16.0
        val minJumpRejectM = if (stationary) 2.5 else 18.0
        if ((mahaSq > spikeGate && distM > minJumpRejectM) || (dt <= 2.0 && distM > 28.0)) {
            consecutiveOutliers++
            if (consecutiveOutliers < 3) {
                val (curLat, curLon) = GeoProjection.toLatLon(eastM, northM, anchorLat, anchorLon)
                return FilteredHorizontalFix(curLat, curLon, currentUncertaintyM, false)
            }
            pEastM2 += rVar * 0.6
            pNorthM2 += rVar * 0.6
        }
        consecutiveOutliers = 0

        val kE = pEastM2 / (pEastM2 + rVar)
        val kN = pNorthM2 / (pNorthM2 + rVar)
        eastM += kE * resE
        northM += kN * resN

        // Keep realistic covariance floor so single-point GNSS doesn't falsely freeze at 0.2m
        val minVar = if (fixQuality == FixQuality.RTK_FIXED) {
            0.001
        } else {
            max(0.25, (sigmaH * 0.35).let { it * it })
        }
        pEastM2 = max(minVar, (1.0 - kE) * pEastM2)
        pNorthM2 = max(minVar, (1.0 - kN) * pNorthM2)
        lastAcceptedSigmaH = 0.4 * sigmaH + 0.6 * lastAcceptedSigmaH

        val (outLat, outLon) = GeoProjection.toLatLon(eastM, northM, anchorLat, anchorLon)
        return FilteredHorizontalFix(outLat, outLon, currentUncertaintyM, true)
    }

    companion object {
        fun computeEffectiveHorizontalSigma(
            hAccuracyM: Float,
            hdop: Double?,
            satellitesUsed: Int,
            avgCn0DbHz: Double,
            hasDualFrequency: Boolean,
            fixQuality: FixQuality
        ): Double {
            val base = when (fixQuality) {
                FixQuality.RTK_FIXED -> 0.03
                FixQuality.RTK_FLOAT -> 0.25
                else -> if (hAccuracyM in 0.1f..120f) hAccuracyM.toDouble() else 12.0
            }
            var factor = 1.0
            if (hdop != null && hdop > 1.8) {
                factor *= (hdop / 1.8).coerceAtMost(2.8)
            }
            if (satellitesUsed in 1..6) {
                factor *= (7.0 / satellitesUsed).pow(0.65)
            }
            if (avgCn0DbHz in 1.0..24.0) {
                factor *= 1.5
            } else if (avgCn0DbHz >= 34.0) {
                factor *= 0.85
            }
            if (hasDualFrequency && fixQuality != FixQuality.RTK_FIXED) {
                factor *= 0.72
            }
            return (base * factor).coerceIn(0.02, 45.0)
        }
    }
}
