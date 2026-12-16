package com.georelief.survey.data

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.ExifInterface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import com.georelief.survey.domain.fusion.OrientationMath
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.roundToLong

data class ExtractedCameraOptics(
    val shutterTimeMs: Long?,
    val focalLengthMm: Double?,
    val equivFocal35mm: Double?
)

/**
 * Handles system camera EXIF parsing (shutter timestamp, physical & 35mm equivalent focal length),
 * strictly overwrites photo GPS position & elevation with GeoRelief's fused software telemetry,
 * embeds 3D shooting azimuth & pitch angle, and persists photos named by latitude & longitude.
 */
object PhotoMetadataHelper {

    fun parseCameraOptics(context: Context, imageFile: File): ExtractedCameraOptics {
        val exif = runCatching { ExifInterface(imageFile.absolutePath) }.getOrNull()
        val shutterMs = exif?.let { parseShutterTimestampMs(it) }
        val physicalFocalMm = exif?.getAttribute(ExifInterface.TAG_FOCAL_LENGTH)?.let { parseRational(it) }
        val exif35mm = exif?.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0.0)
            ?.takeIf { it > 0.5 }
        val digitalZoom = exif?.getAttributeDouble(ExifInterface.TAG_DIGITAL_ZOOM_RATIO, 1.0)
            ?.takeIf { it > 0.5 } ?: 1.0

        val eq35 = resolveEquivalent35mmFocalLength(
            context = context,
            exif35mm = exif35mm,
            physicalFocalMm = physicalFocalMm,
            digitalZoomRatio = digitalZoom,
            exif = exif
        )

        return ExtractedCameraOptics(
            shutterTimeMs = shutterMs,
            focalLengthMm = physicalFocalMm,
            equivFocal35mm = eq35
        )
    }

    /**
     * Overwrites EXIF GPS coordinates and elevation using the software's fused telemetry
     * (never leaving lower-accuracy camera GPS data), embeds shooting direction & focal length,
     * saves locally using lat_lon filename, and mirrors to public Pictures/GeoRelief/ on API 29+.
     */
    fun finalizeAndSavePhoto(
        context: Context,
        tempPhotoFile: File,
        sessionId: Long,
        sessionName: String,
        photoCode: String,
        timestampMs: Long,
        latitude: Double,
        longitude: Double,
        fusedAltM: Double,
        azimuthDeg: Double,
        directionLabel: String,
        pitchDeg: Double,
        rollDeg: Double,
        focalLengthMm: Double?,
        equivFocal35mm: Double?,
        hAccuracyM: Float,
        vAccuracyM: Float
    ): Pair<String, File> {
        val photoDir = File(context.filesDir, "survey_photos/session_$sessionId").apply { mkdirs() }
        val baseCoordName = OrientationMath.coordinatePhotoBaseName(latitude, longitude)
        var targetFileName = "$baseCoordName.jpg"
        var destFile = File(photoDir, targetFileName)
        var suffix = 2
        while (destFile.exists()) {
            targetFileName = "${baseCoordName}_$suffix.jpg"
            destFile = File(photoDir, targetFileName)
            suffix++
        }

        tempPhotoFile.copyTo(destFile, overwrite = true)
        tempPhotoFile.delete()

        // Overwrite EXIF metadata directly inside the finalized JPEG
        runCatching {
            val exif = ExifInterface(destFile.absolutePath)
            writeGeoReliefExif(
                exif = exif,
                timestampMs = timestampMs,
                photoCode = photoCode,
                latitude = latitude,
                longitude = longitude,
                fusedAltM = fusedAltM,
                azimuthDeg = azimuthDeg,
                directionLabel = directionLabel,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                focalLengthMm = focalLengthMm,
                equivFocal35mm = equivFocal35mm,
                hAccuracyM = hAccuracyM,
                vAccuracyM = vAccuracyM
            )
            exif.saveAttributes()
        }

        // Mirror coordinate-named photo into system Pictures/GeoRelief/ gallery folder on Android 10+
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            mirrorToMediaStore(
                context = context,
                sourceFile = destFile,
                fileName = targetFileName,
                sessionName = sessionName,
                timestampMs = timestampMs,
                latitude = latitude,
                longitude = longitude
            )
        }

        return targetFileName to destFile
    }

    /**
     * Saves JPEG bytes directly from in-app Camera2 capture, strictly writes GeoRelief's
     * fused software position & elevation, 3D azimuth & pitch attitude, and focal length into EXIF,
     * names the file by latitude & longitude, and mirrors to Pictures/GeoRelief/.
     */
    fun saveCapturedJpegBytes(
        context: Context,
        jpegBytes: ByteArray,
        sessionId: Long,
        sessionName: String,
        photoCode: String,
        timestampMs: Long,
        latitude: Double,
        longitude: Double,
        fusedAltM: Double,
        azimuthDeg: Double,
        directionLabel: String,
        pitchDeg: Double,
        rollDeg: Double,
        focalLengthMm: Double?,
        equivFocal35mm: Double?,
        hAccuracyM: Float,
        vAccuracyM: Float
    ): Pair<String, File> {
        val photoDir = File(context.filesDir, "survey_photos/session_$sessionId").apply { mkdirs() }
        val baseCoordName = OrientationMath.coordinatePhotoBaseName(latitude, longitude)
        var targetFileName = "$baseCoordName.jpg"
        var destFile = File(photoDir, targetFileName)
        var suffix = 2
        while (destFile.exists()) {
            targetFileName = "${baseCoordName}_$suffix.jpg"
            destFile = File(photoDir, targetFileName)
            suffix++
        }

        destFile.writeBytes(jpegBytes)

        runCatching {
            val exif = ExifInterface(destFile.absolutePath)
            writeGeoReliefExif(
                exif = exif,
                timestampMs = timestampMs,
                photoCode = photoCode,
                latitude = latitude,
                longitude = longitude,
                fusedAltM = fusedAltM,
                azimuthDeg = azimuthDeg,
                directionLabel = directionLabel,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                focalLengthMm = focalLengthMm,
                equivFocal35mm = equivFocal35mm,
                hAccuracyM = hAccuracyM,
                vAccuracyM = vAccuracyM
            )
            exif.saveAttributes()
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            mirrorToMediaStore(
                context = context,
                sourceFile = destFile,
                fileName = targetFileName,
                sessionName = sessionName,
                timestampMs = timestampMs,
                latitude = latitude,
                longitude = longitude
            )
        }

        return targetFileName to destFile
    }

    private fun writeGeoReliefExif(
        exif: ExifInterface,
        timestampMs: Long,
        photoCode: String,
        latitude: Double,
        longitude: Double,
        fusedAltM: Double,
        azimuthDeg: Double,
        directionLabel: String,
        pitchDeg: Double,
        rollDeg: Double,
        focalLengthMm: Double?,
        equivFocal35mm: Double?,
        hAccuracyM: Float,
        vAccuracyM: Float
    ) {
        // Strictly replace system camera GPS tags with GeoRelief's fused software fix & elevation
        exif.setAttribute(ExifInterface.TAG_GPS_LATITUDE, toExifDmsRational(latitude))
        exif.setAttribute(ExifInterface.TAG_GPS_LATITUDE_REF, if (latitude >= 0.0) "N" else "S")
        exif.setAttribute(ExifInterface.TAG_GPS_LONGITUDE, toExifDmsRational(longitude))
        exif.setAttribute(ExifInterface.TAG_GPS_LONGITUDE_REF, if (longitude >= 0.0) "E" else "W")

        val altMm = (abs(fusedAltM) * 1000.0).roundToLong().coerceAtLeast(0L)
        exif.setAttribute(ExifInterface.TAG_GPS_ALTITUDE, "$altMm/1000")
        exif.setAttribute(ExifInterface.TAG_GPS_ALTITUDE_REF, if (fusedAltM >= 0.0) "0" else "1")

        val utcDate = Date(timestampMs)
        val dateFmt = SimpleDateFormat("yyyy:MM:dd", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val timeFmt = SimpleDateFormat("HH/1,mm/1,ss/1", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        exif.setAttribute(ExifInterface.TAG_GPS_DATESTAMP, dateFmt.format(utcDate))
        exif.setAttribute(ExifInterface.TAG_GPS_TIMESTAMP, timeFmt.format(utcDate))
        exif.setAttribute(ExifInterface.TAG_GPS_PROCESSING_METHOD, "GEORELIEF_FUSED")

        val normAz = OrientationMath.normalizeAzimuth(azimuthDeg)
        val azHundredths = (normAz * 100.0).roundToLong().coerceIn(0L, 35999L)
        exif.setAttribute(ExifInterface.TAG_GPS_IMG_DIRECTION, "$azHundredths/100")
        exif.setAttribute(ExifInterface.TAG_GPS_IMG_DIRECTION_REF, "T")

        val existing35 = exif.getAttributeInt(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0)
        if (existing35 <= 0 && equivFocal35mm != null && equivFocal35mm > 0.5) {
            exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, equivFocal35mm.roundToInt().toString())
        }
        val existingFocal = exif.getAttribute(ExifInterface.TAG_FOCAL_LENGTH)
        if (existingFocal.isNullOrBlank() && focalLengthMm != null && focalLengthMm > 0.1) {
            val hundredths = (focalLengthMm * 100.0).roundToLong().coerceAtLeast(1L)
            exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "$hundredths/100")
        }
        if (exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL).isNullOrBlank()) {
            val localFmt = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)
            exif.setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL, localFmt.format(Date(timestampMs)))
        }

        val eqText = equivFocal35mm?.let { String.format(Locale.US, "%.1fmm", it) } ?: "--"
        val phyText = focalLengthMm?.let { String.format(Locale.US, "%.2fmm", it) } ?: "--"
        val fovText = String.format(Locale.US, "%.1fdeg", OrientationMath.horizontalFovDeg(equivFocal35mm))
        val summary = String.format(
            Locale.US,
            "GeoRelief %s | Lat=%.7f Lon=%.7f Alt=%.2fm (±H%.1fm ±V%.2fm) | Dir=%s (Az=%.1fdeg) Pitch=%+.1fdeg Roll=%+.1fdeg | Eq35=%s (Phy=%s FOV=%s)",
            photoCode,
            latitude,
            longitude,
            fusedAltM,
            hAccuracyM,
            vAccuracyM,
            directionLabel,
            normAz,
            pitchDeg,
            rollDeg,
            eqText,
            phyText,
            fovText
        )
        exif.setAttribute(ExifInterface.TAG_IMAGE_DESCRIPTION, summary)
        exif.setAttribute(ExifInterface.TAG_USER_COMMENT, summary)
    }

    private fun mirrorToMediaStore(
        context: Context,
        sourceFile: File,
        fileName: String,
        sessionName: String,
        timestampMs: Long,
        latitude: Double,
        longitude: Double
    ) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        val safeFolder = sessionName.replace(Regex("[\\\\/:*?\"<>|]"), "_").ifBlank { "Survey" }
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/GeoRelief/$safeFolder")
            put(MediaStore.Images.Media.DATE_TAKEN, timestampMs)
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = runCatching {
            resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        }.getOrNull() ?: return

        try {
            resolver.openOutputStream(uri)?.use { out ->
                sourceFile.inputStream().use { inp -> inp.copyTo(out) }
            }
            val doneValues = ContentValues().apply {
                put(MediaStore.Images.Media.IS_PENDING, 0)
            }
            resolver.update(uri, doneValues, null, null)
        } catch (_: Exception) {
            runCatching { resolver.delete(uri, null, null) }
        }
    }

    private fun resolveEquivalent35mmFocalLength(
        context: Context,
        exif35mm: Double?,
        physicalFocalMm: Double?,
        digitalZoomRatio: Double,
        exif: ExifInterface?
    ): Double? {
        if (exif35mm != null && exif35mm > 0.5) {
            return exif35mm
        }

        if (physicalFocalMm != null && physicalFocalMm > 0.2) {
            // Try matching against back cameras' sensor physical dimensions via CameraManager
            val fromCamera2 = computeEq35FromCameraManager(context, physicalFocalMm)
            if (fromCamera2 != null) {
                return fromCamera2 * digitalZoomRatio
            }

            // Fallback: try EXIF FocalPlaneXResolution
            val pixelW = exif?.getAttributeInt(ExifInterface.TAG_IMAGE_WIDTH, 0) ?: 0
            val fpRes = exif?.getAttribute(ExifInterface.TAG_FOCAL_PLANE_X_RESOLUTION)?.let { parseRational(it) }
            val fpUnit = exif?.getAttributeInt(ExifInterface.TAG_FOCAL_PLANE_RESOLUTION_UNIT, 0) ?: 0
            if (pixelW > 0 && fpRes != null && fpRes > 0.0) {
                val mmPerUnit = when (fpUnit) {
                    2 -> 25.4 // inches
                    3 -> 10.0 // cm
                    4 -> 1.0  // mm
                    else -> null
                }
                if (mmPerUnit != null) {
                    val sensorWidthMm = (pixelW / fpRes) * mmPerUnit
                    if (sensorWidthMm in 1.0..40.0) {
                        return physicalFocalMm * (36.0 / sensorWidthMm) * digitalZoomRatio
                    }
                }
            }
        }

        // Last fallback: primary back camera default lens
        return defaultPrimaryBackCameraEq35(context)?.times(digitalZoomRatio)
    }

    private fun computeEq35FromCameraManager(context: Context, physicalFocalMm: Double): Double? {
        return runCatching {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            var bestDiff = Double.MAX_VALUE
            var bestEq35: Double? = null

            fun inspectCharacteristics(chars: CameraCharacteristics) {
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                if (facing != null && facing != CameraCharacteristics.LENS_FACING_BACK) return
                val sensorSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return
                val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS) ?: return
                if (sensorSize.width <= 0.5f) return
                for (f in focals) {
                    val diff = abs(f.toDouble() - physicalFocalMm)
                    if (diff < bestDiff) {
                        bestDiff = diff
                        bestEq35 = OrientationMath.equivalent35mmFocalLength(
                            physicalFocalMm = physicalFocalMm,
                            sensorWidthMm = sensorSize.width.toDouble(),
                            sensorHeightMm = sensorSize.height.toDouble(),
                            zoomRatio = 1.0
                        )
                    }
                }
            }

            for (camId in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(camId)
                if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
                inspectCharacteristics(chars)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    for (physId in chars.physicalCameraIds) {
                        runCatching {
                            inspectCharacteristics(cm.getCameraCharacteristics(physId))
                        }
                    }
                }
            }
            if (bestDiff <= 2.5) bestEq35 else null
        }.getOrNull()
    }

    private fun defaultPrimaryBackCameraEq35(context: Context): Double? {
        return runCatching {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            for (camId in cm.cameraIdList) {
                val chars = cm.getCameraCharacteristics(camId)
                if (chars.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK) {
                    val sensorSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: continue
                    val f = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: continue
                    if (sensorSize.width > 0.5f) {
                        return@runCatching OrientationMath.equivalent35mmFocalLength(
                            physicalFocalMm = f.toDouble(),
                            sensorWidthMm = sensorSize.width.toDouble(),
                            sensorHeightMm = sensorSize.height.toDouble(),
                            zoomRatio = 1.0
                        )
                    }
                }
            }
            null
        }.getOrNull()
    }

    fun parseShutterTimestampMs(exif: ExifInterface): Long? {
        val dtStr = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
            ?: exif.getAttribute(ExifInterface.TAG_DATETIME)
            ?: return null
        val fmt = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)
        val baseMs = runCatching { fmt.parse(dtStr)?.time }.getOrNull() ?: return null
        val subsec = exif.getAttribute(ExifInterface.TAG_SUBSEC_TIME_ORIGINAL)
            ?.take(3)
            ?.padEnd(3, '0')
            ?.toLongOrNull() ?: 0L
        return baseMs + subsec
    }

    fun parseRational(raw: String): Double? {
        val parts = raw.trim().split("/")
        if (parts.size == 2) {
            val num = parts[0].toDoubleOrNull() ?: return null
            val den = parts[1].toDoubleOrNull() ?: return null
            if (abs(den) < 1e-12) return null
            return num / den
        }
        return raw.toDoubleOrNull()
    }

    fun toExifDmsRational(decimalDeg: Double): String {
        val absVal = abs(decimalDeg)
        val deg = floor(absVal).toInt()
        val remMin = (absVal - deg) * 60.0
        val min = floor(remMin).toInt()
        val secScaled = ((remMin - min) * 60.0 * 10000.0).roundToLong().coerceIn(0L, 599999L)
        return "$deg/1,$min/1,$secScaled/10000"
    }
}
