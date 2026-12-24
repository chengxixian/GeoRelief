package com.georelief.survey.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.georelief.survey.domain.model.FixQuality
import com.georelief.survey.domain.model.SlamCapture
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurfaceVertex2D
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class SurveyDatabase(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    private val appContext = context.applicationContext

    override fun onConfigure(db: SQLiteDatabase) {
        super.onConfigure(db)
        db.setForeignKeyConstraintsEnabled(true)
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE survey_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                origin_lat REAL NOT NULL,
                origin_lon REAL NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE survey_points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES survey_sessions(id) ON DELETE CASCADE,
                timestamp_ms INTEGER NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                east_m REAL NOT NULL,
                north_m REAL NOT NULL,
                fused_alt_m REAL NOT NULL,
                raw_gnss_alt_m REAL NOT NULL,
                ellipsoid_alt_m REAL NOT NULL,
                geoid_offset_m REAL NOT NULL,
                baro_alt_m REAL,
                pressure_hpa REAL,
                h_accuracy_m REAL NOT NULL,
                v_accuracy_m REAL NOT NULL,
                hdop REAL,
                satellites_used INTEGER NOT NULL,
                avg_cn0 REAL NOT NULL,
                fix_quality INTEGER NOT NULL,
                is_control_point INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_points_session ON survey_points(session_id, timestamp_ms)")
        createSurfacePatchesTable(db)
        createSurveyPhotosTable(db)
        createSlamCapturesTable(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            createSurfacePatchesTable(db)
        }
        if (oldVersion < 3) {
            createSurveyPhotosTable(db)
        }
        if (oldVersion < 4) {
            createSlamCapturesTable(db)
        }
    }

    private fun createSlamCapturesTable(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS slam_captures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES survey_sessions(id) ON DELETE CASCADE,
                capture_number INTEGER NOT NULL,
                capture_code TEXT NOT NULL,
                directory_name TEXT NOT NULL,
                directory_path TEXT NOT NULL,
                video_file_name TEXT NOT NULL,
                telemetry_file_name TEXT NOT NULL,
                intrinsics_file_name TEXT NOT NULL,
                started_at_ms INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps INTEGER NOT NULL,
                telemetry_sample_count INTEGER NOT NULL,
                has_gnss_anchor INTEGER NOT NULL DEFAULT 0,
                video_size_bytes INTEGER NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_slam_session ON slam_captures(session_id, capture_number)")
    }

    private fun createSurfacePatchesTable(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS surface_patches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES survey_sessions(id) ON DELETE CASCADE,
                type TEXT NOT NULL,
                name TEXT NOT NULL,
                polygon_json TEXT NOT NULL,
                source_point_ids_json TEXT NOT NULL,
                plane_a REAL NOT NULL,
                plane_b REAL NOT NULL,
                plane_c REAL NOT NULL,
                slope_deg REAL NOT NULL,
                aspect_deg REAL NOT NULL,
                area_m2 REAL NOT NULL,
                rmse_m REAL NOT NULL,
                created_at_ms INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_patches_session ON surface_patches(session_id, created_at_ms)")
    }

    private fun createSurveyPhotosTable(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS survey_photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL REFERENCES survey_sessions(id) ON DELETE CASCADE,
                point_id INTEGER REFERENCES survey_points(id) ON DELETE SET NULL,
                photo_number INTEGER NOT NULL,
                photo_code TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                east_m REAL NOT NULL,
                north_m REAL NOT NULL,
                fused_alt_m REAL NOT NULL,
                raw_gnss_alt_m REAL NOT NULL,
                ellipsoid_alt_m REAL NOT NULL,
                azimuth_deg REAL NOT NULL,
                direction_label TEXT NOT NULL,
                pitch_deg REAL NOT NULL,
                roll_deg REAL NOT NULL,
                focal_length_mm REAL,
                equiv_focal_35mm REAL,
                h_accuracy_m REAL NOT NULL,
                v_accuracy_m REAL NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_photos_session ON survey_photos(session_id, photo_number)")
    }

    fun createSession(
        name: String,
        originLat: Double,
        originLon: Double,
        isSimulated: Boolean = false,
        notes: String = ""
    ): Long {
        val now = System.currentTimeMillis()
        val cv = ContentValues().apply {
            put("name", name)
            put("created_at_ms", now)
            put("updated_at_ms", now)
            put("origin_lat", originLat)
            put("origin_lon", originLon)
            put("is_simulated", if (isSimulated) 1 else 0)
            put("notes", notes)
        }
        return writableDatabase.insertOrThrow("survey_sessions", null, cv)
    }

    fun updateSessionOrigin(sessionId: Long, originLat: Double, originLon: Double) {
        val cv = ContentValues().apply {
            put("origin_lat", originLat)
            put("origin_lon", originLon)
            put("updated_at_ms", System.currentTimeMillis())
        }
        writableDatabase.update("survey_sessions", cv, "id = ?", arrayOf(sessionId.toString()))
    }

    fun renameSession(sessionId: Long, newName: String) {
        val cv = ContentValues().apply {
            put("name", newName)
            put("updated_at_ms", System.currentTimeMillis())
        }
        writableDatabase.update("survey_sessions", cv, "id = ?", arrayOf(sessionId.toString()))
    }

    fun deleteSession(sessionId: Long) {
        writableDatabase.delete("survey_sessions", "id = ?", arrayOf(sessionId.toString()))
        runCatching {
            File(appContext.filesDir, "survey_photos/session_$sessionId").deleteRecursively()
            File(appContext.filesDir, "survey_slam/session_$sessionId").deleteRecursively()
        }
    }

    fun insertPoint(point: SurveyPoint): Long {
        val db = writableDatabase
        val id = db.insertOrThrow("survey_points", null, pointToValues(point))
        val cv = ContentValues().apply { put("updated_at_ms", point.timestampMs) }
        db.update("survey_sessions", cv, "id = ?", arrayOf(point.sessionId.toString()))
        return id
    }

    fun insertPointsBatch(points: List<SurveyPoint>) {
        if (points.isEmpty()) return
        val db = writableDatabase
        db.beginTransaction()
        try {
            for (pt in points) {
                db.insertOrThrow("survey_points", null, pointToValues(pt))
            }
            val cv = ContentValues().apply { put("updated_at_ms", points.last().timestampMs) }
            db.update("survey_sessions", cv, "id = ?", arrayOf(points.first().sessionId.toString()))
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun insertSurfacePatch(patch: SurfacePatch): Long {
        val polyJson = JSONArray().apply {
            for (v in patch.polygonVertices) {
                put(JSONObject().apply {
                    put("e", v.eastM)
                    put("n", v.northM)
                })
            }
        }.toString()
        val idsJson = JSONArray().apply {
            for (pid in patch.sourcePointIds) {
                put(pid)
            }
        }.toString()

        val cv = ContentValues().apply {
            put("session_id", patch.sessionId)
            put("type", patch.type.name)
            put("name", patch.name)
            put("polygon_json", polyJson)
            put("source_point_ids_json", idsJson)
            put("plane_a", patch.planeA)
            put("plane_b", patch.planeB)
            put("plane_c", patch.planeC)
            put("slope_deg", patch.slopeDeg)
            put("aspect_deg", patch.aspectDeg)
            put("area_m2", patch.areaM2)
            put("rmse_m", patch.rmseM)
            put("created_at_ms", patch.createdAtMs)
        }
        return writableDatabase.insertOrThrow("surface_patches", null, cv)
    }

    fun getSurfacePatchesForSession(sessionId: Long): List<SurfacePatch> {
        val list = mutableListOf<SurfacePatch>()
        readableDatabase.rawQuery(
            """
            SELECT id, session_id, type, name, polygon_json, source_point_ids_json,
                   plane_a, plane_b, plane_c, slope_deg, aspect_deg, area_m2, rmse_m, created_at_ms
            FROM surface_patches
            WHERE session_id = ?
            ORDER BY created_at_ms ASC, id ASC
            """.trimIndent(),
            arrayOf(sessionId.toString())
        ).use { c ->
            while (c.moveToNext()) {
                val vertices = mutableListOf<SurfaceVertex2D>()
                runCatching {
                    val arr = JSONArray(c.getString(4))
                    for (i in 0 until arr.length()) {
                        val obj = arr.getJSONObject(i)
                        vertices += SurfaceVertex2D(obj.getDouble("e"), obj.getDouble("n"))
                    }
                }
                val pointIds = mutableListOf<Long>()
                runCatching {
                    val arr = JSONArray(c.getString(5))
                    for (i in 0 until arr.length()) {
                        pointIds += arr.getLong(i)
                    }
                }
                list += SurfacePatch(
                    id = c.getLong(0),
                    sessionId = c.getLong(1),
                    type = SurfacePatchType.fromName(c.getString(2)),
                    name = c.getString(3),
                    polygonVertices = vertices,
                    sourcePointIds = pointIds,
                    planeA = c.getDouble(6),
                    planeB = c.getDouble(7),
                    planeC = c.getDouble(8),
                    slopeDeg = c.getDouble(9),
                    aspectDeg = c.getDouble(10),
                    areaM2 = c.getDouble(11),
                    rmseM = c.getDouble(12),
                    createdAtMs = c.getLong(13)
                )
            }
        }
        return list
    }

    fun deleteSurfacePatch(patchId: Long) {
        writableDatabase.delete("surface_patches", "id = ?", arrayOf(patchId.toString()))
    }

    fun insertPhoto(photo: SurveyPhoto): Long {
        val cv = ContentValues().apply {
            put("session_id", photo.sessionId)
            if (photo.pointId != null) put("point_id", photo.pointId) else putNull("point_id")
            put("photo_number", photo.photoNumber)
            put("photo_code", photo.photoCode)
            put("file_name", photo.fileName)
            put("file_path", photo.filePath)
            put("timestamp_ms", photo.timestampMs)
            put("latitude", photo.latitude)
            put("longitude", photo.longitude)
            put("east_m", photo.eastM)
            put("north_m", photo.northM)
            put("fused_alt_m", photo.fusedAltM)
            put("raw_gnss_alt_m", photo.rawGnssAltM)
            put("ellipsoid_alt_m", photo.ellipsoidAltM)
            put("azimuth_deg", photo.azimuthDeg)
            put("direction_label", photo.directionLabel)
            put("pitch_deg", photo.pitchDeg)
            put("roll_deg", photo.rollDeg)
            if (photo.focalLengthMm != null) put("focal_length_mm", photo.focalLengthMm) else putNull("focal_length_mm")
            if (photo.equivFocal35mm != null) put("equiv_focal_35mm", photo.equivFocal35mm) else putNull("equiv_focal_35mm")
            put("h_accuracy_m", photo.hAccuracyM)
            put("v_accuracy_m", photo.vAccuracyM)
        }
        val db = writableDatabase
        val id = db.insertOrThrow("survey_photos", null, cv)
        val sesCv = ContentValues().apply { put("updated_at_ms", photo.timestampMs) }
        db.update("survey_sessions", sesCv, "id = ?", arrayOf(photo.sessionId.toString()))
        return id
    }

    fun getPhotosForSession(sessionId: Long): List<SurveyPhoto> {
        val list = mutableListOf<SurveyPhoto>()
        readableDatabase.rawQuery(
            """
            SELECT id, session_id, point_id, photo_number, photo_code, file_name, file_path,
                   timestamp_ms, latitude, longitude, east_m, north_m, fused_alt_m,
                   raw_gnss_alt_m, ellipsoid_alt_m, azimuth_deg, direction_label,
                   pitch_deg, roll_deg, focal_length_mm, equiv_focal_35mm, h_accuracy_m, v_accuracy_m
            FROM survey_photos
            WHERE session_id = ?
            ORDER BY photo_number ASC, id ASC
            """.trimIndent(),
            arrayOf(sessionId.toString())
        ).use { c ->
            while (c.moveToNext()) {
                list += SurveyPhoto(
                    id = c.getLong(0),
                    sessionId = c.getLong(1),
                    pointId = if (c.isNull(2)) null else c.getLong(2),
                    photoNumber = c.getInt(3),
                    photoCode = c.getString(4),
                    fileName = c.getString(5),
                    filePath = c.getString(6),
                    timestampMs = c.getLong(7),
                    latitude = c.getDouble(8),
                    longitude = c.getDouble(9),
                    eastM = c.getDouble(10),
                    northM = c.getDouble(11),
                    fusedAltM = c.getDouble(12),
                    rawGnssAltM = c.getDouble(13),
                    ellipsoidAltM = c.getDouble(14),
                    azimuthDeg = c.getDouble(15),
                    directionLabel = c.getString(16),
                    pitchDeg = c.getDouble(17),
                    rollDeg = c.getDouble(18),
                    focalLengthMm = if (c.isNull(19)) null else c.getDouble(19),
                    equivFocal35mm = if (c.isNull(20)) null else c.getDouble(20),
                    hAccuracyM = c.getFloat(21),
                    vAccuracyM = c.getFloat(22)
                )
            }
        }
        return list
    }

    fun deletePhoto(photo: SurveyPhoto) {
        writableDatabase.delete("survey_photos", "id = ?", arrayOf(photo.id.toString()))
        runCatching { File(photo.filePath).delete() }
    }

    fun insertSlamCapture(capture: SlamCapture): Long {
        val cv = ContentValues().apply {
            put("session_id", capture.sessionId)
            put("capture_number", capture.captureNumber)
            put("capture_code", capture.captureCode)
            put("directory_name", capture.directoryName)
            put("directory_path", capture.directoryPath)
            put("video_file_name", capture.videoFileName)
            put("telemetry_file_name", capture.telemetryFileName)
            put("intrinsics_file_name", capture.intrinsicsFileName)
            put("started_at_ms", capture.startedAtMs)
            put("duration_ms", capture.durationMs)
            put("width", capture.width)
            put("height", capture.height)
            put("fps", capture.fps)
            put("telemetry_sample_count", capture.telemetrySampleCount)
            put("has_gnss_anchor", if (capture.hasGnssAnchor) 1 else 0)
            put("video_size_bytes", capture.videoSizeBytes)
            put("note", capture.note)
        }
        val db = writableDatabase
        val id = db.insertOrThrow("slam_captures", null, cv)
        val sesCv = ContentValues().apply { put("updated_at_ms", capture.startedAtMs + capture.durationMs) }
        db.update("survey_sessions", sesCv, "id = ?", arrayOf(capture.sessionId.toString()))
        return id
    }

    fun getSlamCapturesForSession(sessionId: Long): List<SlamCapture> {
        val list = mutableListOf<SlamCapture>()
        readableDatabase.rawQuery(
            """
            SELECT id, session_id, capture_number, capture_code, directory_name, directory_path,
                   video_file_name, telemetry_file_name, intrinsics_file_name, started_at_ms,
                   duration_ms, width, height, fps, telemetry_sample_count, has_gnss_anchor,
                   video_size_bytes, note
            FROM slam_captures
            WHERE session_id = ?
            ORDER BY capture_number ASC, id ASC
            """.trimIndent(),
            arrayOf(sessionId.toString())
        ).use { c ->
            while (c.moveToNext()) {
                list += SlamCapture(
                    id = c.getLong(0),
                    sessionId = c.getLong(1),
                    captureNumber = c.getInt(2),
                    captureCode = c.getString(3),
                    directoryName = c.getString(4),
                    directoryPath = c.getString(5),
                    videoFileName = c.getString(6),
                    telemetryFileName = c.getString(7),
                    intrinsicsFileName = c.getString(8),
                    startedAtMs = c.getLong(9),
                    durationMs = c.getLong(10),
                    width = c.getInt(11),
                    height = c.getInt(12),
                    fps = c.getInt(13),
                    telemetrySampleCount = c.getInt(14),
                    hasGnssAnchor = c.getInt(15) != 0,
                    videoSizeBytes = c.getLong(16),
                    note = c.getString(17) ?: ""
                )
            }
        }
        return list
    }

    fun deleteSlamCapture(capture: SlamCapture) {
        writableDatabase.delete("slam_captures", "id = ?", arrayOf(capture.id.toString()))
        runCatching { File(capture.directoryPath).deleteRecursively() }
    }

    fun getAllSessions(): List<SurveySession> {
        val list = mutableListOf<SurveySession>()
        val sql = """
            SELECT s.id, s.name, s.created_at_ms, s.updated_at_ms, s.origin_lat, s.origin_lon,
                   s.is_simulated, s.notes,
                   (SELECT COUNT(*) FROM survey_points p WHERE p.session_id = s.id) AS pt_count,
                   (SELECT COUNT(*) FROM survey_photos ph WHERE ph.session_id = s.id) AS ph_count,
                   (SELECT COUNT(*) FROM slam_captures sc WHERE sc.session_id = s.id) AS slam_count
            FROM survey_sessions s
            ORDER BY s.updated_at_ms DESC
        """.trimIndent()
        readableDatabase.rawQuery(sql, null).use { c ->
            while (c.moveToNext()) {
                list += SurveySession(
                    id = c.getLong(0),
                    name = c.getString(1),
                    createdAtMs = c.getLong(2),
                    updatedAtMs = c.getLong(3),
                    originLat = c.getDouble(4),
                    originLon = c.getDouble(5),
                    isSimulated = c.getInt(6) != 0,
                    notes = c.getString(7) ?: "",
                    pointCount = c.getInt(8),
                    photoCount = c.getInt(9),
                    slamCount = c.getInt(10)
                )
            }
        }
        return list
    }

    fun getPointsForSession(sessionId: Long): List<SurveyPoint> {
        val list = mutableListOf<SurveyPoint>()
        readableDatabase.rawQuery(
            """
            SELECT id, session_id, timestamp_ms, latitude, longitude, east_m, north_m,
                   fused_alt_m, raw_gnss_alt_m, ellipsoid_alt_m, geoid_offset_m,
                   baro_alt_m, pressure_hpa, h_accuracy_m, v_accuracy_m, hdop,
                   satellites_used, avg_cn0, fix_quality, is_control_point, note
            FROM survey_points
            WHERE session_id = ?
            ORDER BY timestamp_ms ASC, id ASC
            """.trimIndent(),
            arrayOf(sessionId.toString())
        ).use { c ->
            while (c.moveToNext()) {
                list += SurveyPoint(
                    id = c.getLong(0),
                    sessionId = c.getLong(1),
                    timestampMs = c.getLong(2),
                    latitude = c.getDouble(3),
                    longitude = c.getDouble(4),
                    eastM = c.getDouble(5),
                    northM = c.getDouble(6),
                    fusedAltM = c.getDouble(7),
                    rawGnssAltM = c.getDouble(8),
                    ellipsoidAltM = c.getDouble(9),
                    geoidOffsetM = c.getDouble(10),
                    baroAltM = if (c.isNull(11)) null else c.getDouble(11),
                    pressureHpa = if (c.isNull(12)) null else c.getDouble(12),
                    hAccuracyM = c.getFloat(13),
                    vAccuracyM = c.getFloat(14),
                    hdop = if (c.isNull(15)) null else c.getDouble(15),
                    satellitesUsed = c.getInt(16),
                    avgCn0 = c.getDouble(17),
                    fixQuality = FixQuality.fromNmeaCode(c.getInt(18)),
                    isControlPoint = c.getInt(19) != 0,
                    note = c.getString(20) ?: ""
                )
            }
        }
        return list
    }

    private fun pointToValues(p: SurveyPoint) = ContentValues().apply {
        put("session_id", p.sessionId)
        put("timestamp_ms", p.timestampMs)
        put("latitude", p.latitude)
        put("longitude", p.longitude)
        put("east_m", p.eastM)
        put("north_m", p.northM)
        put("fused_alt_m", p.fusedAltM)
        put("raw_gnss_alt_m", p.rawGnssAltM)
        put("ellipsoid_alt_m", p.ellipsoidAltM)
        put("geoid_offset_m", p.geoidOffsetM)
        if (p.baroAltM != null) put("baro_alt_m", p.baroAltM) else putNull("baro_alt_m")
        if (p.pressureHpa != null) put("pressure_hpa", p.pressureHpa) else putNull("pressure_hpa")
        put("h_accuracy_m", p.hAccuracyM)
        put("v_accuracy_m", p.vAccuracyM)
        if (p.hdop != null) put("hdop", p.hdop) else putNull("hdop")
        put("satellites_used", p.satellitesUsed)
        put("avg_cn0", p.avgCn0)
        put("fix_quality", p.fixQuality.code)
        put("is_control_point", if (p.isControlPoint) 1 else 0)
        put("note", p.note)
    }

    companion object {
        private const val DB_NAME = "georelief_survey.db"
        private const val DB_VERSION = 4
    }
}
