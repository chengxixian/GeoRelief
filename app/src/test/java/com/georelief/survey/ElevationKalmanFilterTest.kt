package com.georelief.survey

import com.georelief.survey.domain.fusion.ElevationKalmanFilter
import com.georelief.survey.domain.model.FixQuality
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
        assertTrue("Fused height should reflect +4m climb quickly", abs(kf.elevationM - 104.0) < 0.8)

        // Sudden 25m GNSS multipath spike should be rejected by Mahalanobis gate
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
        assertTrue(abs(kf.elevationM - 104.0) < 0.8)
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
}
