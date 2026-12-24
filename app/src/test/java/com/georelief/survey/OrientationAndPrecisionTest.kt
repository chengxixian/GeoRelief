package com.georelief.survey

import com.georelief.survey.data.PhotoMetadataHelper
import com.georelief.survey.domain.fusion.HorizontalKalmanFilter
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.model.FixQuality
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OrientationAndPrecisionTest {

    @Test
    fun verticalUprightFacingNorth_yieldsZeroAzimuthZeroPitch() {
        // Device held upright, screen facing South, back camera pointing North (0, 1, 0)
        // Col 0 (dev +X) = (1, 0, 0) East
        // Col 1 (dev +Y) = (0, 0, 1) Up
        // Col 2 (dev +Z) = (0, -1, 0) South -> Back camera -Z = (0, +1, 0) North
        val rot = floatArrayOf(
            1f, 0f, 0f,
            0f, 0f, -1f,
            0f, 1f, 0f
        )
        val att = OrientationMath.computeCameraAttitude(rot)
        assertEquals(0.0, att.azimuthDeg, 1e-3)
        assertEquals(0.0, att.pitchDeg, 1e-3)
        assertEquals(0.0, att.rollDeg, 1e-3)
        assertTrue(att.directionLabel.contains("正北"))
    }

    @Test
    fun tiltedUpAndDown_computesSignedPitchCorrectly() {
        // Pointing East (+E) tilted 30 degrees UP: camAxis = (cos30, 0, +sin30)
        // Col 2 (+Z_dev) = (-cos30, 0, -sin30)
        val cos30 = 0.8660254f
        val sin30 = 0.5f
        val rotUp = floatArrayOf(
            0f, 0f, -cos30,
            1f, 0f, 0f,
            0f, 1f, -sin30
        )
        val attUp = OrientationMath.computeCameraAttitude(rotUp)
        assertEquals(90.0, attUp.azimuthDeg, 0.2)
        assertEquals(30.0, attUp.pitchDeg, 0.2)

        // Tilted 45 degrees DOWN toward South-West (~225 deg)
        val s2 = 0.70710677f
        val rotDown = floatArrayOf(
            0f, 0f, 0.5f,
            0f, 0f, 0.5f,
            0f, 1f, s2
        )
        val attDown = OrientationMath.computeCameraAttitude(rotDown)
        assertEquals(-45.0, attDown.pitchDeg, 0.3)
        assertEquals(225.0, attDown.azimuthDeg, 0.3)
    }

    @Test
    fun diagonalEquivalentFocalLength_matchesRealCameraHardware() {
        val ultraWide = OrientationMath.equivalent35mmFocalLength(2.13, 5.2429, 3.9322, 1.0)
        val main1x = OrientationMath.equivalent35mmFocalLength(8.72, 13.1072, 9.8304, 1.0)
        val tele3x = OrientationMath.equivalent35mmFocalLength(11.50, 5.7344, 4.3008, 1.0)
        val main43x = OrientationMath.equivalent35mmFocalLength(8.72, 13.1072, 9.8304, 4.3)
        assertEquals(14.1, ultraWide, 0.3)
        assertEquals(23.0, main1x, 0.3)
        assertEquals(69.4, tele3x, 0.4)
        assertEquals(99.0, main43x, 0.5)
    }

    @Test
    fun horizontalFov_scalesInverselyWithEquivalentFocalLength() {
        val wide = OrientationMath.horizontalFovDeg(14.0)
        val normal = OrientationMath.horizontalFovDeg(24.0)
        val tele = OrientationMath.horizontalFovDeg(70.0)
        assertTrue(wide > normal && normal > tele)
        assertTrue(wide in 95.0..115.0)
        assertTrue(normal in 65.0..80.0)
        assertTrue(tele in 25.0..33.0)
    }

    @Test
    fun coordinatePhotoFilename_andExifDmsFormat() {
        val base = OrientationMath.coordinatePhotoBaseName(30.25012344, 120.16045676)
        assertEquals("30.2501234_120.1604568", base)

        val dms = PhotoMetadataHelper.toExifDmsRational(30.5025)
        assertEquals("30/1,30/1,90000/10000", dms)
    }

    @Test
    fun horizontalKalmanFilter_stationaryLocksPositionAndRejectsMultipathSpike() {
        val filter = HorizontalKalmanFilter()
        filter.setStationary(true)
        val t0 = 1_700_000_000_000L
        val fix1 = filter.updateGnss(
            lat = 30.250000,
            lon = 120.160000,
            hAccuracyM = 3.5f,
            speedMps = 0f,
            hdop = 1.1,
            satellitesUsed = 18,
            avgCn0DbHz = 36.0,
            hasDualFrequency = true,
            fixQuality = FixQuality.GNSS_SINGLE,
            timestampMs = t0
        )
        assertTrue(fix1.accepted)

        // Sudden 35-meter urban multipath jump while stationary should be rejected
        val spike = filter.updateGnss(
            lat = 30.250320,
            lon = 120.160000,
            hAccuracyM = 8.0f,
            speedMps = 0f,
            hdop = 2.4,
            satellitesUsed = 8,
            avgCn0DbHz = 25.0,
            hasDualFrequency = false,
            fixQuality = FixQuality.GNSS_SINGLE,
            timestampMs = t0 + 1000L
        )
        assertFalse(spike.accepted)
        assertEquals(30.250000, spike.latitude, 1e-6)
    }

    @Test
    fun flatAndTiltedCompass_preservesExactAzimuthWithoutFlatPhoneWobble() {
        // Test real orthonormal rotation matrices from flat (0 deg) through 20 deg, 45 deg, to upright (90 deg),
        // always pointing East (+90 deg azimuth): dev +X = South (0, -1, 0)
        for (tiltDeg in listOf(0.0, 20.0, 45.0, 75.0, 90.0)) {
            val t = Math.toRadians(tiltDeg)
            val ct = kotlin.math.cos(t).toFloat()
            val st = kotlin.math.sin(t).toFloat()
            // Col0 (+X_dev) = (0, -1, 0) South
            // Col1 (+Y_dev) = (cos(t), 0, sin(t)) East-to-Up
            // Col2 (+Z_dev) = (-sin(t), 0, cos(t)) Up-to-West -> -Z_dev = (sin(t), 0, -cos(t))
            val rot = floatArrayOf(
                0f, ct, -st,
                -1f, 0f, 0f,
                0f, st, ct
            )
            val att = OrientationMath.computeCameraAttitude(rot)
            assertEquals("Tilt=$tiltDeg deg must stay 90 deg East", 90.0, att.azimuthDeg, 0.25)
        }
    }

    @Test
    fun horizontalKalmanFilter_convergesFromNoisyColdStartWhenHighPrecisionLocksOn() {
        val filter = HorizontalKalmanFilter()
        filter.setStationary(true)
        val t0 = 1_700_000_000_000L
        // Noisy cold-start indoor/initial fix (16m off)
        filter.updateGnss(30.250140, 120.160000, 18.0f, 0f, 3.0, 5, 22.0, false, FixQuality.GNSS_SINGLE, t0)
        // Sharp L1+L5 dual-frequency fixes arrive at true position 30.250000
        var last = filter.updateGnss(30.250000, 120.160000, 2.0f, 0f, 0.9, 24, 38.0, true, FixQuality.GNSS_SINGLE, t0 + 1000L)
        for (i in 2..6) {
            last = filter.updateGnss(30.250000, 120.160000, 2.0f, 0f, 0.9, 24, 38.0, true, FixQuality.GNSS_SINGLE, t0 + i * 1000L)
        }
        assertTrue(last.accepted)
        assertEquals("Should converge cleanly to true L1+L5 fix", 30.250000, last.latitude, 0.00003)
    }
}
