package com.georelief.survey

import com.georelief.survey.domain.fusion.AltitudeCalibrator
import com.georelief.survey.domain.fusion.ElevationKalmanFilter
import com.georelief.survey.domain.model.FixQuality
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class ElevationKalmanFilterTest {

    @Test
    fun barometerTracksSlopeSmoothlyWhileRejectingGnssMultipathSpike() {
        val kf = ElevationKalmanFilter()
        var ts = 10_000L

        // Converge at 100m true elevation with baro bias +5m
        for (i in 0 until 20) {
            ts += 1000L
            kf.updateBarometer(105.0, ts - 200L)
            val accepted = kf.updateGnss(
                gnssMslAltM = 100.0 + (if (i % 2 == 0) 0.4 else -0.4),
                verticalAccuracyM = 2.0f,
                hdop = 1.1,
                satellitesUsed = 18,
                avgCn0DbHz = 36.0,
                fixQuality = FixQuality.GNSS_SINGLE,
                timestampMs = ts
            )
            assertTrue(accepted)
        }
        assertEquals(100.0, kf.elevationM, 0.5)

        // User walks up a 4.0m hill rapidly according to barometer while GNSS lags/spikes
        for (step in 1..8) {
            ts += 500L
            kf.updateBarometer(105.0 + step * 0.5, ts)
        }
        assertTrue("Fused height should reflect +4m climb accurately", abs(kf.elevationM - 104.0) < 0.2)

        // Sudden 25m GNSS multipath spike should be rejected by barometer-anchored gate
        val spikeAccepted = kf.updateGnss(
            gnssMslAltM = 129.0,
            verticalAccuracyM = 2.5f,
            hdop = 1.5,
            satellitesUsed = 14,
            avgCn0DbHz = 32.0,
            fixQuality = FixQuality.GNSS_SINGLE,
            timestampMs = ts + 500L
        )
        assertFalse(spikeAccepted)
        assertTrue(abs(kf.elevationM - 104.0) < 0.2)
    }

    @Test
    fun repeatedUpAndDownCyclesProduceZeroCumulativeDriftAnchoredToBarometer() {
        val kf = ElevationKalmanFilter()
        var ts = 1_000L
        val baseMsl = 120.0
        val baseBaro = 126.5 // true bias = +6.5 m

        // Calibrate absolute MSL altitude with satellite + barometer
        kf.calibrateWithSatelliteAndBarometer(
            calibratedElevationM = baseMsl,
            elevationSigmaM = 0.6,
            meanBaroAltM = baseBaro,
            timestampMs = ts
        )
        assertEquals(baseMsl, kf.elevationM, 1e-6)
        assertEquals(6.5, kf.baroBiasM, 1e-6)

        // Move up +6m and down -6m for 20 full cycles while GNSS has lag and +/-3m noise
        for (cycle in 1..20) {
            // Ascend +6m in 6 steps
            for (step in 1..6) {
                ts += 500L
                val deltaH = step.toDouble()
                kf.updateBarometer(baseBaro + deltaH, ts)
                if (step % 2 == 0) {
                    // Lagged & noisy GNSS reading
                    val laggedNoisyGnss = baseMsl + (deltaH - 2.0) + (if (cycle % 2 == 0) 2.5 else -2.5)
                    kf.updateGnss(laggedNoisyGnss, 3.0f, 1.4, 14, 33.0, FixQuality.GNSS_SINGLE, ts)
                }
            }
            assertEquals(baseMsl + 6.0, kf.elevationM, 0.15)

            // Descend back to base level in 6 steps
            for (step in 5 downTo 0) {
                ts += 500L
                val deltaH = step.toDouble()
                kf.updateBarometer(baseBaro + deltaH, ts)
                if (step % 2 == 0) {
                    val laggedNoisyGnss = baseMsl + (deltaH + 2.0) + (if (cycle % 2 == 0) -2.2 else 2.2)
                    kf.updateGnss(laggedNoisyGnss, 3.0f, 1.4, 14, 33.0, FixQuality.GNSS_SINGLE, ts)
                }
            }
            assertEquals("Returning to start height after cycle $cycle must not drift", baseMsl, kf.elevationM, 0.15)
        }
    }

    @Test
    fun benchmarkCalibrationLocksElevationAndBaroBias() {
        val kf = ElevationKalmanFilter()
        kf.updateBarometer(152.30, 1000L)
        kf.updateGnss(145.0, 4.0f, 1.4, 12, 33.0, FixQuality.GNSS_SINGLE, 1100L)
        kf.calibrateBenchmark(148.50)

        assertEquals(148.50, kf.elevationM, 1e-4)
        assertEquals(152.30 - 148.50, kf.baroBiasM, 1e-4)
    }

    @Test
    fun satelliteAndBarometerCalibrationPreservesAbsoluteMslAltitudeAndLocksBias() {
        val calibrator = AltitudeCalibrator()
        val gnssReadings = listOf(210.1, 209.9, 210.2, 238.0, 210.0, 209.8)
        for (alt in gnssReadings) {
            calibrator.addGnssSample(
                gnssMslAltM = alt,
                verticalAccuracyM = 2.0f,
                hdop = 1.1,
                satellitesUsed = 16,
                avgCn0DbHz = 35.0,
                fixQuality = FixQuality.GNSS_SINGLE
            )
            calibrator.addBaroSample(baroAltM = 216.5, pressureHpa = 988.2)
        }

        val res = calibrator.computeResult()
        assertNotNull(res)
        res!!
        assertTrue(res.usedBarometer)
        assertEquals(210.0, res.calibratedAltM, 0.25)
        assertEquals(6.5, res.baroBiasM!!, 0.25)

        val kf = ElevationKalmanFilter()
        kf.calibrateWithSatelliteAndBarometer(res.calibratedAltM, res.sigmaVerticalM, res.meanBaroAltM, 5000L)
        assertEquals(res.calibratedAltM, kf.elevationM, 1e-4)
        assertEquals(res.baroBiasM!!, kf.baroBiasM, 1e-4)
    }

    @Test
    fun stationaryAntiDriftGuardSuppressesMicroJitterWithoutMutatingBaroBias() {
        val kf = ElevationKalmanFilter()
        kf.calibrateWithSatelliteAndBarometer(120.0, 0.5, 125.0, 1000L)
        kf.setStationary(true)

        // Small barometer micro-jitter (< 0.12m) while standing still must not drift height or bias
        for (i in 1..10) {
            val jitter = if (i % 2 == 0) 0.08 else -0.08
            kf.updateBarometer(125.0 + jitter, 1000L + i * 500L)
        }
        assertEquals("Elevation should remain locked against micro-jitter", 120.0, kf.elevationM, 1e-6)
        assertEquals("Barometer bias must not be corrupted by stationary jitter", 5.0, kf.baroBiasM, 1e-6)
    }

    @Test
    fun robustWarmupFlushesNoisyColdStartAltitudeOutlierQuickly() {
        val kf = ElevationKalmanFilter()
        var ts = 1_000L
        kf.updateBarometer(115.0, ts)
        // 1st cold-start fix is off by +18m (130m instead of true 112m) with poor vAcc=18m
        kf.updateGnss(130.0, 18.0f, 3.2, 5, 21.0, FixQuality.GNSS_SINGLE, ts + 200L)
        // Next 6 clean dual-frequency fixes lock onto true 112.0m (vAcc=2.5m)
        for (i in 1..6) {
            ts += 1000L
            kf.updateBarometer(115.0, ts)
            kf.updateGnss(112.0, 2.5f, 1.0, 22, 37.0, FixQuality.GNSS_SINGLE, ts + 100L, hasDualFrequency = true)
        }
        assertEquals("Weighted-median warmup must flush cold-start outlier quickly", 112.0, kf.elevationM, 0.8)
    }
}
