package com.georelief.survey.domain.fusion

import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.hypot

data class CameraAttitude(
    val azimuthDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
    val directionLabel: String
)

/**
 * Gimbal-lock-free camera optical-axis orientation math in Earth East-North-Up (ENU) frame.
 * Back camera optical axis in Android sensor coordinates is (0, 0, -1).
 */
object OrientationMath {

    /**
     * Computes camera azimuth (deg clockwise from True North, [0, 360)),
     * vertical pitch (deg in [-90, +90], positive = tilted up, negative = tilted down),
     * and roll (deg in [-180, +180]) from a 3x3 row-major device-to-ENU rotation matrix.
     */
    fun computeCameraAttitude(
        rotationMatrix: FloatArray,
        magneticDeclinationDeg: Double = 0.0
    ): CameraAttitude {
        require(rotationMatrix.size >= 9) { "rotationMatrix must have at least 9 elements" }

        // Column 2 negated = back camera optical axis (-Z_dev) in ENU
        val camE = -rotationMatrix[2].toDouble()
        val camN = -rotationMatrix[5].toDouble()
        val camU = -rotationMatrix[8].toDouble()
        val horizMag = hypot(camE, camN)

        // When pointing straight down/up (horizMag < ~4.5 deg), fall back to device +Y / -Y horizontal heading
        val magAzimuthDeg = if (horizMag >= 0.08) {
            normalizeAzimuth(Math.toDegrees(atan2(camE, camN)))
        } else {
            val yE = rotationMatrix[1].toDouble()
            val yN = rotationMatrix[4].toDouble()
            val sign = if (camU > 0.0) -1.0 else 1.0
            val yMag = hypot(yE, yN)
            if (yMag > 1e-4) {
                normalizeAzimuth(Math.toDegrees(atan2(sign * yE, sign * yN)))
            } else {
                0.0
            }
        }

        val trueAzimuthDeg = normalizeAzimuth(magAzimuthDeg + magneticDeclinationDeg)
        val pitchDeg = Math.toDegrees(atan2(camU, horizMag)).coerceIn(-90.0, 90.0)

        // Roll around optical axis using horizon right vector hRight = camAxis x EarthUp
        val rollDeg = if (horizMag >= 0.08) {
            val rx = camN / horizMag
            val ry = -camE / horizMag
            // hUp = hRight x camAxis = (-camE * camU / horizMag, -camN * camU / horizMag, horizMag)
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
            directionLabel = formatDirectionLabel(trueAzimuthDeg)
        )
    }

    fun normalizeAzimuth(deg: Double): Double = ((deg % 360.0) + 360.0) % 360.0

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
        val absVal = kotlin.math.abs(pitchDeg)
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
