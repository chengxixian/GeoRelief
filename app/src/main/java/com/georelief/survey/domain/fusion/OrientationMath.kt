package com.georelief.survey.domain.fusion

import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.hypot

data class CameraAttitude(
    val azimuthDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
    val directionLabel: String,
    val magneticAccuracy: Int = 3,
    val magneticInterference: Boolean = false
)

/**
 * Gimbal-lock-free tilt-invariant attitude math in Earth East-North-Up (ENU) frame.
 *
 * Smoothly blends device-top heading (+Y_dev, optimal when holding phone flat/semi-flat
 * like a traditional compass) with back-camera optical axis (-Z_dev, optimal when holding
 * phone upright for camera/SLAM surveying) across |camU| in [0.55, 0.82], eliminating
 * flat-phone compass wobble and zenith/nadir gimbal lock completely.
 */
object OrientationMath {

    /**
     * Computes true-north azimuth ([0, 360)), vertical camera pitch ([-90, +90], positive = up),
     * and roll ([-180, +180]) from a 3x3 row-major device-to-ENU rotation matrix.
     */
    fun computeCameraAttitude(
        rotationMatrix: FloatArray,
        magneticDeclinationDeg: Double = 0.0,
        magneticAccuracy: Int = 3,
        magneticInterference: Boolean = false
    ): CameraAttitude {
        require(rotationMatrix.size >= 9) { "rotationMatrix must have at least 9 elements" }

        // Column 2 negated = back camera optical axis (-Z_dev) in ENU
        val camE = -rotationMatrix[2].toDouble()
        val camN = -rotationMatrix[5].toDouble()
        val camU = -rotationMatrix[8].toDouble()
        val horizMag = hypot(camE, camN)

        // Column 1 = device top (+Y_dev) in ENU; flip sign only when screen faces down (camU > 0)
        val ySign = if (camU > 0.0) -1.0 else 1.0
        val yE = ySign * rotationMatrix[1].toDouble()
        val yN = ySign * rotationMatrix[4].toDouble()
        val yMag = hypot(yE, yN)

        // Check if phone is held near portrait (devX nearly horizontal -> |devXU| < 0.55).
        // In landscape (roll ~ +/-90 deg), +Y_dev points 90 deg SIDEWAYS from the camera optical axis,
        // so blending +Y_dev during landscape pitch-down would inject a fake 70-90 deg azimuth jump!
        val devXU = rotationMatrix[6].toDouble()
        val isPortraitLike = abs(devXU) < 0.55

        // Smoothly transition from -Z_dev (upright camera) to +Y_dev (flat portrait compass) when |camU| > 0.55.
        val absCamU = abs(camU)
        val flatBlend = when {
            yMag < 0.30 -> 0.0
            horizMag < 0.08 -> 1.0
            !isPortraitLike -> 0.0
            absCamU <= 0.55 -> 0.0
            absCamU >= 0.82 -> 1.0
            else -> (absCamU - 0.55) / (0.82 - 0.55)
        }

        val magAzimuthDeg = if (flatBlend <= 0.0 && horizMag >= 1e-4) {
            normalizeAzimuth(Math.toDegrees(atan2(camE, camN)))
        } else if (flatBlend >= 1.0 && yMag >= 1e-4) {
            normalizeAzimuth(Math.toDegrees(atan2(yE, yN)))
        } else if (horizMag >= 1e-4 && yMag >= 1e-4) {
            val uCamE = camE / horizMag
            val uCamN = camN / horizMag
            val uYE = yE / yMag
            val uYN = yN / yMag
            val bE = (1.0 - flatBlend) * uCamE + flatBlend * uYE
            val bN = (1.0 - flatBlend) * uCamN + flatBlend * uYN
            if (hypot(bE, bN) >= 1e-4) {
                normalizeAzimuth(Math.toDegrees(atan2(bE, bN)))
            } else {
                normalizeAzimuth(Math.toDegrees(atan2(yE, yN)))
            }
        } else {
            0.0
        }

        val trueAzimuthDeg = normalizeAzimuth(magAzimuthDeg + magneticDeclinationDeg)
        val pitchDeg = Math.toDegrees(atan2(camU, horizMag)).coerceIn(-90.0, 90.0)

        // Roll around optical axis using horizon right vector hRight = camAxis x EarthUp
        val rollDeg = if (horizMag >= 0.08) {
            val rx = camN / horizMag
            val ry = -camE / horizMag
            val ux = (-camE * camU) / horizMag
            val uy = (-camN * camU) / horizMag
            val uz = horizMag

            val devXE = rotationMatrix[0].toDouble()
            val devXN = rotationMatrix[3].toDouble()
            val devXU = rotationMatrix[6].toDouble()

            val projRight = devXE * rx + devXN * ry
            val projUp = devXE * ux + devXN * uy + devXU * uz
            Math.toDegrees(atan2(projUp, projRight))
        } else {
            0.0
        }

        return CameraAttitude(
            azimuthDeg = trueAzimuthDeg,
            pitchDeg = pitchDeg,
            rollDeg = rollDeg,
            directionLabel = formatDirectionLabel(trueAzimuthDeg),
            magneticAccuracy = magneticAccuracy,
            magneticInterference = magneticInterference
        )
    }

    fun normalizeAzimuth(deg: Double): Double = ((deg % 360.0) + 360.0) % 360.0

    /** Shortest signed angular difference target - current in [-180, +180]. */
    fun shortestAngleDeltaDeg(currentDeg: Double, targetDeg: Double): Double {
        var diff = (targetDeg - currentDeg) % 360.0
        if (diff > 180.0) diff -= 360.0
        if (diff < -180.0) diff += 360.0
        return diff
    }

    fun compassSector(azimuthDeg: Double): String {
        val az = normalizeAzimuth(azimuthDeg)
        return when {
            az >= 337.5 || az < 22.5 -> "正北 N"
            az < 67.5 -> "东北 NE"
            az < 112.5 -> "正东 E"
            az < 157.5 -> "东南 SE"
            az < 202.5 -> "正南 S"
            az < 247.5 -> "西南 SW"
            az < 292.5 -> "正西 W"
            else -> "西北 NW"
        }
    }

    fun formatDirectionLabel(azimuthDeg: Double): String {
        val az = normalizeAzimuth(azimuthDeg)
        return "${compassSector(az)} ${az.toInt()}°"
    }

    fun formatPitchSummary(pitchDeg: Double): String {
        val absVal = abs(pitchDeg)
        return when {
            absVal < 3.0 -> String.format(java.util.Locale.US, "平视 %+.1f°", pitchDeg)
            pitchDeg > 0.0 -> String.format(java.util.Locale.US, "仰拍 +%.1f°", pitchDeg)
            else -> String.format(java.util.Locale.US, "俯拍 %.1f°", pitchDeg)
        }
    }

    val FULL_FRAME_DIAGONAL_MM: Double = hypot(36.0, 24.0)

    /**
     * Computes 35mm full-frame equivalent focal length using diagonal sensor crop factor.
     */
    fun equivalent35mmFocalLength(
        physicalFocalMm: Double,
        sensorWidthMm: Double,
        sensorHeightMm: Double,
        zoomRatio: Double = 1.0
    ): Double {
        val sensorDiag = hypot(sensorWidthMm, sensorHeightMm)
        if (sensorDiag <= 0.5 || physicalFocalMm <= 0.1) return 24.0 * zoomRatio
        return physicalFocalMm * (FULL_FRAME_DIAGONAL_MM / sensorDiag) * zoomRatio.coerceAtLeast(0.1)
    }

    /**
     * Computes horizontal Field of View (degrees) for a 35mm full-frame (36mm wide) equivalent focal length.
     */
    fun horizontalFovDeg(equivFocal35mm: Double?): Double {
        if (equivFocal35mm == null || equivFocal35mm <= 1.0) return 65.0
        return (2.0 * Math.toDegrees(atan(36.0 / (2.0 * equivFocal35mm)))).coerceIn(5.0, 140.0)
    }

    /**
     * Formats coordinate-based photo filename base without collisions.
     */
    fun coordinatePhotoBaseName(latitude: Double, longitude: Double): String =
        String.format(java.util.Locale.US, "%.7f_%.7f", latitude, longitude)
}
