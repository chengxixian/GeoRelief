package com.georelief.survey.data

import android.content.Context
import android.net.Uri
import androidx.core.content.FileProvider
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.SlamCapture
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.terrain.TerrainModel
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class ExportFormat(val ext: String, val mimeType: String, val label: String) {
    CSV("csv", "text/csv", "CSV 三维测点表"),
    PHOTOS_CSV("photos.csv", "text/csv", "照片位置方位表 (.photos.csv)"),
    GEOJSON("geojson", "application/geo+json", "GeoJSON 三维矢量(含照片)"),
    ESRI_ASC("asc", "text/plain", "DEM 栅格 (.asc)"),
    OBJ_3D("obj", "text/plain", "三维地形网格 (.obj)"),
    XYZ("xyz", "text/plain", "ENU 局部点云 (.xyz)")
}

object SurveyExporter {

    private val isoFormat get() = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSZ", Locale.US)

    fun exportContent(
        format: ExportFormat,
        session: SurveySession,
        points: List<SurveyPoint>,
        terrain: TerrainModel?,
        photos: List<SurveyPhoto> = emptyList()
    ): String = when (format) {
        ExportFormat.CSV -> buildCsv(points)
        ExportFormat.PHOTOS_CSV -> buildPhotosCsv(photos)
        ExportFormat.GEOJSON -> buildGeoJson(session, points, photos)
        ExportFormat.ESRI_ASC -> buildEsriAsciiGrid(terrain, points, session)
        ExportFormat.OBJ_3D -> buildWavefrontObj(terrain)
        ExportFormat.XYZ -> buildXyzPointCloud(points)
    }

    fun writeBundle(
        output: java.io.OutputStream, directory: File, session: SurveySession,
        points: List<SurveyPoint>, terrain: TerrainModel?, photos: List<SurveyPhoto>,
        slamCaptures: List<SlamCapture> = emptyList()
    ) {
        require(
            points.all { it.sessionId == session.id } &&
                photos.all { it.sessionId == session.id } &&
                slamCaptures.all { it.sessionId == session.id }
        )
        val files = photos.map { photo ->
            val file = File(directory, photo.fileName)
            require(file.canonicalFile.parentFile == directory.canonicalFile &&
                photo.fileName == file.name && !photo.fileName.contains('\\') &&
                file.isFile && file.length() > 0) { "照片缺失或无效 ${photo.photoCode}" }
            file
        }
        val slamEntries = mutableListOf<Pair<String, File>>()
        for (sc in slamCaptures) {
            val dir = File(sc.directoryPath)
            require(dir.isDirectory) { "SLAM 扫描目录缺失 ${sc.captureCode}" }
            val video = File(dir, sc.videoFileName)
            require(video.isFile && video.length() > 0) { "SLAM 视频缺失 ${sc.captureCode}" }
            slamEntries += "slam/${sc.directoryName}/${sc.videoFileName}" to video
            for (metaName in listOf(
                sc.telemetryFileName,
                SlamCaptureWriter.IMU_FILE_NAME,
                SlamCaptureWriter.FRAMES_FILE_NAME,
                sc.intrinsicsFileName,
                SlamCaptureWriter.MANIFEST_FILE_NAME
            )) {
                val metaFile = File(dir, metaName)
                if (metaFile.isFile) {
                    slamEntries += "slam/${sc.directoryName}/$metaName" to metaFile
                }
            }
        }
        val formats = ExportFormat.entries.filterNot {
            (terrain == null && it in listOf(ExportFormat.ESRI_ASC, ExportFormat.OBJ_3D)) ||
                (points.isEmpty() && it == ExportFormat.XYZ)
        }
        val slamSummaryCsv = if (slamCaptures.isNotEmpty()) buildSlamCapturesCsv(slamCaptures) else null
        writeArchiveWithSlam(
            output = output,
            files = files,
            formats = formats,
            slamEntries = slamEntries,
            slamSummaryCsv = slamSummaryCsv
        ) { exportContent(it, session, points, terrain, photos) }
    }

    internal fun writeArchive(
        output: java.io.OutputStream, files: List<File>, formats: List<ExportFormat>,
        content: (ExportFormat) -> String
    ) {
        writeArchiveWithSlam(output, files, formats, emptyList(), null, content)
    }

    internal fun writeArchiveWithSlam(
        output: java.io.OutputStream,
        files: List<File>,
        formats: List<ExportFormat>,
        slamEntries: List<Pair<String, File>>,
        slamSummaryCsv: String?,
        content: (ExportFormat) -> String
    ) {
        java.util.zip.ZipOutputStream(output.buffered()).use { zip ->
            for (format in formats) {
                zip.putNextEntry(java.util.zip.ZipEntry("survey.${format.ext}"))
                zip.write(content(format).toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }
            if (slamSummaryCsv != null) {
                zip.putNextEntry(java.util.zip.ZipEntry("survey.slam.csv"))
                zip.write(slamSummaryCsv.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }
            zip.setLevel(0)
            for (file in files) {
                zip.putNextEntry(java.util.zip.ZipEntry("photos/${file.name}"))
                file.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }
            for ((entryPath, file) in slamEntries) {
                zip.putNextEntry(java.util.zip.ZipEntry(entryPath))
                file.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }
        }
    }

    private fun buildSlamCapturesCsv(captures: List<SlamCapture>): String {
        val sb = StringBuilder()
        sb.append('\uFEFF')
        sb.appendLine(
            "capture_number,capture_code,directory_name,started_iso,duration_ms,width,height,fps," +
                "telemetry_samples,has_gnss_anchor,video_size_bytes,note"
        )
        for (sc in captures) {
            val iso = isoFormat.format(Date(sc.startedAtMs))
            sb.appendLine(
                listOf(
                    sc.captureNumber,
                    sc.captureCode,
                    "\"${sc.directoryName.replace("\"", "\"\"")}\"",
                    iso,
                    sc.durationMs,
                    sc.width,
                    sc.height,
                    sc.fps,
                    sc.telemetrySampleCount,
                    if (sc.hasGnssAnchor) 1 else 0,
                    sc.videoSizeBytes,
                    "\"${sc.note.replace("\"", "\"\"")}\""
                ).joinToString(",")
            )
        }
        return sb.toString()
    }

    fun writeToCacheUri(
        context: Context,
        format: ExportFormat,
        session: SurveySession,
        points: List<SurveyPoint>,
        terrain: TerrainModel?,
        photos: List<SurveyPhoto> = emptyList()
    ): Uri {
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        val safeName = session.name.replace(Regex("[^a-zA-Z0-9\\u4e00-\\u9fa5_-]"), "_")
        val file = File(dir, "${safeName}_${session.id}.${format.ext}")
        val content = exportContent(format, session, points, terrain, photos)
        file.writeText(content, Charsets.UTF_8)
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    }

    private fun buildCsv(points: List<SurveyPoint>): String {
        val sb = StringBuilder()
        // UTF-8 BOM for clean Excel CJK opening
        sb.append('\uFEFF')
        sb.appendLine(
            "id,timestamp_iso,latitude,longitude,east_m,north_m,fused_msl_alt_m,raw_gnss_msl_m," +
                "ellipsoid_alt_m,geoid_offset_m,baro_alt_m,pressure_hpa,h_acc_m,v_acc_m,hdop," +
                "satellites_used,avg_cn0_dbhz,fix_quality,is_control_point,note"
        )
        for (p in points) {
            val iso = isoFormat.format(Date(p.timestampMs))
            sb.appendLine(
                listOf(
                    p.id,
                    iso,
                    fmt(p.latitude, 8),
                    fmt(p.longitude, 8),
                    fmt(p.eastM, 3),
                    fmt(p.northM, 3),
                    fmt(p.fusedAltM, 3),
                    fmt(p.rawGnssAltM, 3),
                    fmt(p.ellipsoidAltM, 3),
                    fmt(p.geoidOffsetM, 3),
                    p.baroAltM?.let { fmt(it, 3) } ?: "",
                    p.pressureHpa?.let { fmt(it, 2) } ?: "",
                    fmt(p.hAccuracyM.toDouble(), 2),
                    fmt(p.vAccuracyM.toDouble(), 2),
                    p.hdop?.let { fmt(it, 2) } ?: "",
                    p.satellitesUsed,
                    fmt(p.avgCn0, 1),
                    p.fixQuality.name,
                    if (p.isControlPoint) 1 else 0,
                    "\"${p.note.replace("\"", "\"\"")}\""
                ).joinToString(",")
            )
        }
        return sb.toString()
    }

    private fun buildPhotosCsv(photos: List<SurveyPhoto>): String {
        val sb = StringBuilder()
        sb.append('\uFEFF')
        sb.appendLine(
            "photo_number,photo_code,file_name,point_id,timestamp_iso,latitude,longitude," +
                "east_m,north_m,fused_msl_alt_m,raw_gnss_msl_m,ellipsoid_alt_m," +
                "azimuth_deg,direction_label,pitch_deg,roll_deg,focal_length_mm,equiv_focal_35mm,h_fov_deg,h_acc_m,v_acc_m"
        )
        for (ph in photos) {
            val iso = isoFormat.format(Date(ph.timestampMs))
            val fovDeg = OrientationMath.horizontalFovDeg(ph.equivFocal35mm)
            sb.appendLine(
                listOf(
                    ph.photoNumber,
                    ph.photoCode,
                    "\"${ph.fileName.replace("\"", "\"\"")}\"",
                    ph.pointId ?: "",
                    iso,
                    fmt(ph.latitude, 8),
                    fmt(ph.longitude, 8),
                    fmt(ph.eastM, 3),
                    fmt(ph.northM, 3),
                    fmt(ph.fusedAltM, 3),
                    fmt(ph.rawGnssAltM, 3),
                    fmt(ph.ellipsoidAltM, 3),
                    fmt(ph.azimuthDeg, 2),
                    "\"${ph.directionLabel.replace("\"", "\"\"")}\"",
                    fmt(ph.pitchDeg, 2),
                    fmt(ph.rollDeg, 2),
                    ph.focalLengthMm?.let { fmt(it, 2) } ?: "",
                    ph.equivFocal35mm?.let { fmt(it, 1) } ?: "",
                    fmt(fovDeg, 1),
                    fmt(ph.hAccuracyM.toDouble(), 2),
                    fmt(ph.vAccuracyM.toDouble(), 2)
                ).joinToString(",")
            )
        }
        return sb.toString()
    }

    private fun buildGeoJson(
        session: SurveySession,
        points: List<SurveyPoint>,
        photos: List<SurveyPhoto>
    ): String {
        val root = JSONObject()
        root.put("type", "FeatureCollection")
        root.put("name", session.name)

        val features = JSONArray()

        // 1. 3D LineString for continuous survey path
        if (points.size >= 2) {
            val coords = JSONArray()
            for (p in points) {
                coords.put(JSONArray().apply {
                    put(p.longitude)
                    put(p.latitude)
                    put(round3(p.fusedAltM))
                })
            }
            features.put(JSONObject().apply {
                put("type", "Feature")
                put("properties", JSONObject().apply {
                    put("featureType", "survey_track")
                    put("sessionName", session.name)
                    put("pointCount", points.size)
                    put("isSimulated", session.isSimulated)
                })
                put("geometry", JSONObject().apply {
                    put("type", "LineString")
                    put("coordinates", coords)
                })
            })
        }

        // 2. 3D Point features for every measurement
        for (p in points) {
            features.put(JSONObject().apply {
                put("type", "Feature")
                put("properties", JSONObject().apply {
                    put("id", p.id)
                    put("timestampMs", p.timestampMs)
                    put("eastM", round3(p.eastM))
                    put("northM", round3(p.northM))
                    put("fusedAltM", round3(p.fusedAltM))
                    put("rawGnssAltM", round3(p.rawGnssAltM))
                    put("ellipsoidAltM", round3(p.ellipsoidAltM))
                    put("hAccuracyM", round3(p.hAccuracyM.toDouble()))
                    put("vAccuracyM", round3(p.vAccuracyM.toDouble()))
                    put("fixQuality", p.fixQuality.name)
                    put("isControlPoint", p.isControlPoint)
                    if (p.note.isNotEmpty()) put("note", p.note)
                })
                put("geometry", JSONObject().apply {
                    put("type", "Point")
                    put("coordinates", JSONArray().apply {
                        put(p.longitude)
                        put(p.latitude)
                        put(round3(p.fusedAltM))
                    })
                })
            })
        }

        // 3. 3D Point features for every geotagged oriented survey photo
        for (ph in photos) {
            features.put(JSONObject().apply {
                put("type", "Feature")
                put("properties", JSONObject().apply {
                    put("featureType", "survey_photo")
                    put("id", ph.id)
                    put("pointId", ph.pointId)
                    put("photoNumber", ph.photoNumber)
                    put("photoCode", ph.photoCode)
                    put("fileName", ph.fileName)
                    put("timestampMs", ph.timestampMs)
                    put("eastM", round3(ph.eastM))
                    put("northM", round3(ph.northM))
                    put("fusedAltM", round3(ph.fusedAltM))
                    put("azimuthDeg", Math.round(ph.azimuthDeg * 100.0) / 100.0)
                    put("directionLabel", ph.directionLabel)
                    put("pitchDeg", Math.round(ph.pitchDeg * 100.0) / 100.0)
                    put("rollDeg", Math.round(ph.rollDeg * 100.0) / 100.0)
                    ph.focalLengthMm?.let { put("focalLengthMm", Math.round(it * 100.0) / 100.0) }
                    ph.equivFocal35mm?.let { put("equivFocal35mm", Math.round(it * 10.0) / 10.0) }
                    put("hFovDeg", Math.round(OrientationMath.horizontalFovDeg(ph.equivFocal35mm) * 10.0) / 10.0)
                })
                put("geometry", JSONObject().apply {
                    put("type", "Point")
                    put("coordinates", JSONArray().apply {
                        put(ph.longitude)
                        put(ph.latitude)
                        put(round3(ph.fusedAltM))
                    })
                })
            })
        }

        root.put("features", features)
        return root.toString(2)
    }

    private fun buildEsriAsciiGrid(
        terrain: TerrainModel?,
        points: List<SurveyPoint>,
        session: SurveySession
    ): String {
        if (terrain == null) return "# No terrain grid available (need survey points)\n"
        val (llLat, llLon) = GeoProjection.toLatLon(
            terrain.minEastM,
            terrain.minNorthM,
            session.originLat,
            session.originLon
        )
        val sb = StringBuilder()
        sb.appendLine("# GeoRelief Local Metric DEM (origin lat=${fmt(llLat, 7)}, lon=${fmt(llLon, 7)})")
        sb.appendLine("ncols         ${terrain.cols}")
        sb.appendLine("nrows         ${terrain.rows}")
        sb.appendLine("xllcorner     ${fmt(terrain.minEastM, 3)}")
        sb.appendLine("yllcorner     ${fmt(terrain.minNorthM, 3)}")
        sb.appendLine("cellsize      ${fmt(terrain.cellSizeM, 3)}")
        sb.appendLine("NODATA_value  -9999.0")
        // ESRI ASCII Grid writes top row (North) to bottom row (South)
        for (r in terrain.rows - 1 downTo 0) {
            val rowVals = (0 until terrain.cols).joinToString(" ") { c ->
                if (terrain.isValid(r, c)) fmt(terrain.elevAt(r, c), 3) else "-9999.0"
            }
            sb.appendLine(rowVals)
        }
        return sb.toString()
    }

    private fun buildWavefrontObj(terrain: TerrainModel?): String {
        if (terrain == null) return "# No terrain mesh available\n"
        val sb = StringBuilder()
        sb.appendLine("# GeoRelief 3D Terrain Mesh (local metric coordinates: X=East, Y=North, Z=Elevation)")
        sb.appendLine("o GeoReliefTerrain")

        val baseZ = terrain.minElevM
        for (r in 0 until terrain.rows) {
            val y = terrain.minNorthM + r * terrain.cellSizeM
            for (c in 0 until terrain.cols) {
                val x = terrain.minEastM + c * terrain.cellSizeM
                val z = terrain.elevAt(r, c) - baseZ
                sb.appendLine("v ${fmt(x, 3)} ${fmt(y, 3)} ${fmt(z, 3)}")
            }
        }

        for (r in 0 until terrain.rows - 1) {
            for (c in 0 until terrain.cols - 1) {
                val i0 = r * terrain.cols + c
                val i1 = r * terrain.cols + (c + 1)
                val i2 = (r + 1) * terrain.cols + (c + 1)
                val i3 = (r + 1) * terrain.cols + c
                if (!terrain.validMask[i0] && !terrain.validMask[i1] &&
                    !terrain.validMask[i2] && !terrain.validMask[i3]
                ) continue
                // 1-indexed OBJ faces
                val v0 = i0 + 1
                val v1 = i1 + 1
                val v2 = i2 + 1
                val v3 = i3 + 1
                sb.appendLine("f $v0 $v1 $v2")
                sb.appendLine("f $v0 $v2 $v3")
            }
        }
        return sb.toString()
    }

    private fun buildXyzPointCloud(points: List<SurveyPoint>): String {
        val sb = StringBuilder()
        sb.appendLine("# X_East_m Y_North_m Z_Elev_MSL_m")
        for (p in points) {
            sb.appendLine("${fmt(p.eastM, 3)} ${fmt(p.northM, 3)} ${fmt(p.fusedAltM, 3)}")
        }
        return sb.toString()
    }

    private fun fmt(v: Double, digits: Int): String = String.format(Locale.US, "%.${digits}f", v)
    private fun round3(v: Double): Double = Math.round(v * 1000.0) / 1000.0
}
