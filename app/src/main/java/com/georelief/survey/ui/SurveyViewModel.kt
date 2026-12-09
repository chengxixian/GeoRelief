package com.georelief.survey.ui

import android.app.Application
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.georelief.survey.data.DemoSurveyGenerator
import com.georelief.survey.data.ExportFormat
import com.georelief.survey.data.SurveyDatabase
import com.georelief.survey.data.SurveyExporter
import com.georelief.survey.domain.fusion.StaticAverager
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.ColorPalette
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.StaticAverageProgress
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.model.SurveySettings
import com.georelief.survey.domain.model.ThemeMode
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.sensor.GnssSurveyManager
import com.georelief.survey.service.SurveyForegroundService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs

class SurveyViewModel(application: Application) : AndroidViewModel(application) {

    private val prefs = application.getSharedPreferences("georelief_prefs", Context.MODE_PRIVATE)
    private val db = SurveyDatabase(application)
    private val gnssManager = GnssSurveyManager(application)
    private val staticAverager = StaticAverager()

    val telemetry: StateFlow<LiveTelemetry> = gnssManager.telemetry

    private val _sessions = MutableStateFlow<List<SurveySession>>(emptyList())
    val sessions: StateFlow<List<SurveySession>> = _sessions.asStateFlow()

    private val _activeSession = MutableStateFlow<SurveySession?>(null)
    val activeSession: StateFlow<SurveySession?> = _activeSession.asStateFlow()

    private val _activePoints = MutableStateFlow<List<SurveyPoint>>(emptyList())
    val activePoints: StateFlow<List<SurveyPoint>> = _activePoints.asStateFlow()

    private val _terrainModel = MutableStateFlow<TerrainModel?>(null)
    val terrainModel: StateFlow<TerrainModel?> = _terrainModel.asStateFlow()

    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()

    private val _settings = MutableStateFlow(loadSettings())
    val settings: StateFlow<SurveySettings> = _settings.asStateFlow()

    private val _staticProgress = MutableStateFlow(StaticAverageProgress())
    val staticProgress: StateFlow<StaticAverageProgress> = _staticProgress.asStateFlow()

    private val _toastMessage = MutableStateFlow<String?>(null)
    val toastMessage: StateFlow<String?> = _toastMessage.asStateFlow()

    private var lastRecordedTelemetryMs = 0L
    private var terrainJob: Job? = null
    private var staticJob: Job? = null

    init {
        viewModelScope.launch {
            refreshSessions(selectLatestIfNull = true)
        }
        viewModelScope.launch {
            telemetry.collectLatest { t ->
                if (_isRecording.value && t.hasGnssFix && t.lastUpdateMs != lastRecordedTelemetryMs) {
                    lastRecordedTelemetryMs = t.lastUpdateMs
                    maybeRecordAdaptivePoint(t)
                }
            }
        }
    }

    fun startSensors() {
        gnssManager.start()
    }

    fun stopSensors() {
        if (!_isRecording.value) {
            gnssManager.stop()
        }
    }

    fun clearToast() {
        _toastMessage.value = null
    }

    private fun showToast(msg: String) {
        _toastMessage.value = msg
    }

    fun updateSettings(transform: (SurveySettings) -> SurveySettings) {
        val updated = transform(_settings.value)
        _settings.value = updated
        saveSettings(updated)
        rebuildTerrainDebounced()
    }

    private fun loadSettings(): SurveySettings {
        val mode = prefs.getString("theme_mode", ThemeMode.SYSTEM.name)
            ?.let { runCatching { ThemeMode.valueOf(it) }.getOrNull() }
            ?: ThemeMode.SYSTEM
        val palette = prefs.getString("color_palette", ColorPalette.MONET.name)
            ?.let { runCatching { ColorPalette.valueOf(it) }.getOrNull() }
            ?: ColorPalette.MONET
        return SurveySettings(
            minDistanceM = prefs.getFloat("min_dist_m", 1.5f).toDouble(),
            minElevDeltaM = prefs.getFloat("min_elev_delta_m", 0.25f).toDouble(),
            contourIntervalM = prefs.getFloat("contour_interval_m", 0.5f).toDouble(),
            themeMode = mode,
            colorPalette = palette
        )
    }

    private fun saveSettings(s: SurveySettings) {
        prefs.edit()
            .putString("theme_mode", s.themeMode.name)
            .putString("color_palette", s.colorPalette.name)
            .putFloat("min_dist_m", s.minDistanceM.toFloat())
            .putFloat("min_elev_delta_m", s.minElevDeltaM.toFloat())
            .putFloat("contour_interval_m", s.contourIntervalM.toFloat())
            .apply()
    }

    suspend fun refreshSessions(selectLatestIfNull: Boolean = false) {
        val list = withContext(Dispatchers.IO) { db.getAllSessions() }
        _sessions.value = list
        val currentId = _activeSession.value?.id
        val matched = list.firstOrNull { it.id == currentId }
        if (matched != null) {
            _activeSession.value = matched
        } else if (selectLatestIfNull && list.isNotEmpty()) {
            selectSession(list.first())
        }
    }

    fun selectSession(session: SurveySession) {
        if (_isRecording.value && _activeSession.value?.id != session.id) {
            stopRecording()
        }
        _activeSession.value = session
        viewModelScope.launch {
            val pts = withContext(Dispatchers.IO) { db.getPointsForSession(session.id) }
            _activePoints.value = pts
            rebuildTerrainNow(pts, session)
        }
    }

    fun createNewSessionAndStartRecording(customName: String? = null) {
        val t = telemetry.value
        val timeTag = SimpleDateFormat("MMdd_HHmm", Locale.CHINA).format(Date())
        val name = customName?.takeIf { it.isNotBlank() } ?: "测区_$timeTag"
        val originLat = if (t.hasGnssFix) t.latitude else 0.0
        val originLon = if (t.hasGnssFix) t.longitude else 0.0

        viewModelScope.launch {
            val id = withContext(Dispatchers.IO) {
                db.createSession(name = name, originLat = originLat, originLon = originLon)
            }
            refreshSessions()
            val session = _sessions.value.firstOrNull { it.id == id }
            if (session != null) {
                _activeSession.value = session
                _activePoints.value = emptyList()
                _terrainModel.value = null
                startRecordingOnSession(session)
            }
        }
    }

    fun toggleRecording() {
        if (_isRecording.value) {
            stopRecording()
            return
        }
        val current = _activeSession.value
        if (current == null || current.isSimulated) {
            createNewSessionAndStartRecording()
        } else {
            startRecordingOnSession(current)
        }
    }

    private fun startRecordingOnSession(session: SurveySession) {
        gnssManager.start()
        _isRecording.value = true
        lastRecordedTelemetryMs = 0L
        SurveyForegroundService.start(
            getApplication(),
            "测区「${session.name}」· 已采集 ${session.pointCount} 点"
        )
        showToast("已开启连续测绘：${session.name}")
    }

    fun stopRecording() {
        if (!_isRecording.value) return
        _isRecording.value = false
        SurveyForegroundService.stop(getApplication())
        showToast("已暂停/结束测绘采集")
    }

    private suspend fun maybeRecordAdaptivePoint(t: LiveTelemetry) {
        val session = _activeSession.value ?: return
        if (session.isSimulated) return
        val cfg = _settings.value
        val existing = _activePoints.value

        // Quality gate (always allow first point if accuracy < 60m so user gets immediate feedback)
        val maxV = if (existing.isEmpty()) 60f else cfg.maxVAccuracyFilterM
        if (t.vAccuracyM > maxV) return

        // If session was created before first fix, anchor origin at first valid GNSS fix
        var anchoredSession = session
        if (session.originLat == 0.0 && session.originLon == 0.0) {
            withContext(Dispatchers.IO) {
                db.updateSessionOrigin(session.id, t.latitude, t.longitude)
            }
            anchoredSession = session.copy(originLat = t.latitude, originLon = t.longitude)
            _activeSession.value = anchoredSession
        }

        val (eastM, northM) = GeoProjection.toLocalEnuMeters(
            t.latitude,
            t.longitude,
            anchoredSession.originLat,
            anchoredSession.originLon
        )

        val shouldRecord = if (existing.isEmpty()) {
            true
        } else {
            val last = existing.last()
            val dist = GeoProjection.distanceMeters(last.latitude, last.longitude, t.latitude, t.longitude)
            val elevDelta = abs(t.fusedAltM - last.fusedAltM)
            val dt = t.lastUpdateMs - last.timestampMs
            dist >= cfg.minDistanceM ||
                (elevDelta >= cfg.minElevDeltaM && dist >= 0.35) ||
                (dt >= cfg.maxPointIntervalMs && dist >= 0.30)
        }

        if (!shouldRecord) return

        val pt = SurveyPoint(
            sessionId = anchoredSession.id,
            timestampMs = t.lastUpdateMs,
            latitude = t.latitude,
            longitude = t.longitude,
            eastM = eastM,
            northM = northM,
            fusedAltM = t.fusedAltM,
            rawGnssAltM = t.rawGnssMslM,
            ellipsoidAltM = t.ellipsoidAltM,
            geoidOffsetM = t.geoidOffsetM,
            baroAltM = t.baroAltM,
            pressureHpa = t.pressureHpa,
            hAccuracyM = t.hAccuracyM,
            vAccuracyM = t.vAccuracyM,
            hdop = t.hdop,
            satellitesUsed = t.constellations.usedInFix,
            avgCn0 = t.constellations.avgCn0DbHz,
            fixQuality = t.fixQuality,
            isControlPoint = false
        )
        persistPoint(pt, anchoredSession)
    }

    fun recordManualPoint(note: String = "手打特征点") {
        val t = telemetry.value
        if (!t.hasGnssFix) {
            showToast("尚未获得卫星定位，无法采集")
            return
        }
        viewModelScope.launch {
            var session = _activeSession.value
            if (session == null || session.isSimulated) {
                val timeTag = SimpleDateFormat("MMdd_HHmm", Locale.CHINA).format(Date())
                val id = withContext(Dispatchers.IO) {
                    db.createSession("测区_$timeTag", t.latitude, t.longitude)
                }
                refreshSessions()
                session = _sessions.value.firstOrNull { it.id == id } ?: return@launch
                _activeSession.value = session
                _activePoints.value = emptyList()
            } else if (session.originLat == 0.0 && session.originLon == 0.0) {
                withContext(Dispatchers.IO) {
                    db.updateSessionOrigin(session.id, t.latitude, t.longitude)
                }
                session = session.copy(originLat = t.latitude, originLon = t.longitude)
                _activeSession.value = session
            }

            val (eastM, northM) = GeoProjection.toLocalEnuMeters(
                t.latitude,
                t.longitude,
                session.originLat,
                session.originLon
            )
            val pt = SurveyPoint(
                sessionId = session.id,
                timestampMs = System.currentTimeMillis(),
                latitude = t.latitude,
                longitude = t.longitude,
                eastM = eastM,
                northM = northM,
                fusedAltM = t.fusedAltM,
                rawGnssAltM = t.rawGnssMslM,
                ellipsoidAltM = t.ellipsoidAltM,
                geoidOffsetM = t.geoidOffsetM,
                baroAltM = t.baroAltM,
                pressureHpa = t.pressureHpa,
                hAccuracyM = t.hAccuracyM,
                vAccuracyM = t.vAccuracyM,
                hdop = t.hdop,
                satellitesUsed = t.constellations.usedInFix,
                avgCn0 = t.constellations.avgCn0DbHz,
                fixQuality = t.fixQuality,
                isControlPoint = true,
                note = note
            )
            persistPoint(pt, session)
            showToast("已记录特征控制点 (${String.format(Locale.US, "%.2f", pt.fusedAltM)} m)")
        }
    }

    /**
     * Starts stationary high-precision control point averaging over [durationSec] seconds.
     */
    fun startStaticControlPoint(durationSec: Int = _settings.value.staticAverageDurationSec) {
        val t = telemetry.value
        if (!t.hasGnssFix) {
            showToast("尚未获得卫星定位，无法执行定点平均")
            return
        }
        staticJob?.cancel()
        staticAverager.clear()
        staticJob = viewModelScope.launch {
            for (sec in 0 until durationSec) {
                val cur = telemetry.value
                if (cur.hasGnssFix) {
                    staticAverager.addSample(
                        lat = cur.latitude,
                        lon = cur.longitude,
                        fusedAltM = cur.fusedAltM,
                        rawGnssAltM = cur.rawGnssMslM,
                        ellipsoidAltM = cur.ellipsoidAltM,
                        geoidOffsetM = cur.geoidOffsetM,
                        hAccuracyM = cur.hAccuracyM,
                        vAccuracyM = cur.fusedVUncertaintyM.coerceAtLeast(0.15)
                    )
                }
                val partial = staticAverager.computeResult()
                _staticProgress.value = StaticAverageProgress(
                    isRunning = true,
                    elapsedSec = sec + 1,
                    targetSec = durationSec,
                    sampleCount = staticAverager.count,
                    currentLat = partial?.latitude ?: cur.latitude,
                    currentLon = partial?.longitude ?: cur.longitude,
                    currentAltM = partial?.fusedAltM ?: cur.fusedAltM,
                    estimatedSigmaH = partial?.sigmaHorizontalM ?: cur.hAccuracyM.toDouble(),
                    estimatedSigmaV = partial?.sigmaVerticalM ?: cur.fusedVUncertaintyM
                )
                delay(1000L)
            }

            val result = staticAverager.computeResult()
            _staticProgress.value = StaticAverageProgress(isRunning = false)
            if (result != null) {
                var session = _activeSession.value
                if (session == null || session.isSimulated) {
                    val timeTag = SimpleDateFormat("MMdd_HHmm", Locale.CHINA).format(Date())
                    val id = withContext(Dispatchers.IO) {
                        db.createSession("测区_$timeTag", result.latitude, result.longitude)
                    }
                    refreshSessions()
                    session = _sessions.value.firstOrNull { it.id == id }
                    _activeSession.value = session
                    _activePoints.value = emptyList()
                }
                if (session != null) {
                    if (session.originLat == 0.0 && session.originLon == 0.0) {
                        withContext(Dispatchers.IO) {
                            db.updateSessionOrigin(session.id, result.latitude, result.longitude)
                        }
                        session = session.copy(originLat = result.latitude, originLon = result.longitude)
                        _activeSession.value = session
                    }
                    val (eastM, northM) = GeoProjection.toLocalEnuMeters(
                        result.latitude,
                        result.longitude,
                        session.originLat,
                        session.originLon
                    )
                    val cur = telemetry.value
                    val pt = SurveyPoint(
                        sessionId = session.id,
                        timestampMs = System.currentTimeMillis(),
                        latitude = result.latitude,
                        longitude = result.longitude,
                        eastM = eastM,
                        northM = northM,
                        fusedAltM = result.fusedAltM,
                        rawGnssAltM = result.rawGnssAltM,
                        ellipsoidAltM = result.ellipsoidAltM,
                        geoidOffsetM = result.geoidOffsetM,
                        baroAltM = cur.baroAltM,
                        pressureHpa = cur.pressureHpa,
                        hAccuracyM = result.sigmaHorizontalM.toFloat(),
                        vAccuracyM = result.sigmaVerticalM.toFloat(),
                        hdop = cur.hdop,
                        satellitesUsed = cur.constellations.usedInFix,
                        avgCn0 = cur.constellations.avgCn0DbHz,
                        fixQuality = cur.fixQuality,
                        isControlPoint = true,
                        note = "定点高精(${result.sampleCount}次, σv=${String.format(Locale.US, "%.2f", result.sigmaVerticalM)}m)"
                    )
                    persistPoint(pt, session)
                    showToast(
                        "定点控制点已保存：高程 ${String.format(Locale.US, "%.2f", pt.fusedAltM)}m (±${String.format(Locale.US, "%.2f", result.sigmaVerticalM)}m)"
                    )
                }
            }
        }
    }

    fun cancelStaticControlPoint() {
        staticJob?.cancel()
        staticAverager.clear()
        _staticProgress.value = StaticAverageProgress(isRunning = false)
    }

    fun calibrateKnownElevation(knownElevationM: Double) {
        gnssManager.calibrateBenchmark(knownElevationM)
        showToast("已完成水准点标定：${String.format(Locale.US, "%.2f", knownElevationM)} m")
    }

    private suspend fun persistPoint(pt: SurveyPoint, session: SurveySession) {
        val insertedId = withContext(Dispatchers.IO) { db.insertPoint(pt) }
        val saved = pt.copy(id = insertedId)
        val updatedList = _activePoints.value + saved
        _activePoints.value = updatedList
        refreshSessions()
        if (_isRecording.value) {
            SurveyForegroundService.update(
                getApplication(),
                "「${session.name}」· ${updatedList.size} 点 · 高程 ${String.format(Locale.US, "%.2f", saved.fusedAltM)} m"
            )
        }
        rebuildTerrainDebounced()
    }

    private fun rebuildTerrainDebounced() {
        val pts = _activePoints.value
        val session = _activeSession.value ?: return
        terrainJob?.cancel()
        terrainJob = viewModelScope.launch {
            delay(180L)
            rebuildTerrainNow(pts, session)
        }
    }

    private suspend fun rebuildTerrainNow(pts: List<SurveyPoint>, session: SurveySession) {
        val cfg = _settings.value
        val model = withContext(Dispatchers.Default) {
            TerrainEngine.buildTerrainModel(
                points = pts,
                originLat = session.originLat,
                originLon = session.originLon,
                requestedCellSizeM = cfg.gridCellSizeM,
                requestedContourIntervalM = cfg.contourIntervalM
            )
        }
        _terrainModel.value = model
    }

    fun generateSimulatedDemoSurvey() {
        if (_isRecording.value) stopRecording()
        viewModelScope.launch {
            val timeTag = SimpleDateFormat("HH:mm", Locale.CHINA).format(Date())
            val originLat = if (telemetry.value.hasGnssFix) telemetry.value.latitude else 30.250000
            val originLon = if (telemetry.value.hasGnssFix) telemetry.value.longitude else 120.160000
            val baseElev = if (telemetry.value.hasGnssFix && telemetry.value.fusedAltM != 0.0) {
                telemetry.value.fusedAltM
            } else {
                124.0
            }

            val sessionId = withContext(Dispatchers.IO) {
                val id = db.createSession(
                    name = "[模拟演练] 山地丘陵测区 $timeTag",
                    originLat = originLat,
                    originLon = originLon,
                    isSimulated = true,
                    notes = "模拟无人机/徒步蛇形扫测数据（含原始GNSS误差与气压融合对比）"
                )
                val pts = DemoSurveyGenerator.generateSimulatedHillSurvey(
                    sessionId = id,
                    originLat = originLat,
                    originLon = originLon,
                    baseElevM = baseElev
                )
                db.insertPointsBatch(pts)
                id
            }
            refreshSessions()
            _sessions.value.firstOrNull { it.id == sessionId }?.let { selectSession(it) }
            showToast("已生成模拟山地测绘数据，可在二维/三维视图查看地形")
        }
    }

    fun renameSession(session: SurveySession, newName: String) {
        if (newName.isBlank()) return
        viewModelScope.launch {
            withContext(Dispatchers.IO) { db.renameSession(session.id, newName.trim()) }
            refreshSessions()
        }
    }

    fun deleteSession(session: SurveySession) {
        if (_activeSession.value?.id == session.id && _isRecording.value) {
            stopRecording()
        }
        viewModelScope.launch {
            withContext(Dispatchers.IO) { db.deleteSession(session.id) }
            if (_activeSession.value?.id == session.id) {
                _activeSession.value = null
                _activePoints.value = emptyList()
                _terrainModel.value = null
            }
            refreshSessions(selectLatestIfNull = true)
        }
    }

    fun buildExportIntent(format: ExportFormat): Intent? {
        val session = _activeSession.value ?: return null
        val pts = _activePoints.value
        if (pts.isEmpty()) {
            showToast("当前测区没有数据可导出")
            return null
        }
        val uri: Uri = SurveyExporter.writeToCacheUri(
            context = getApplication(),
            format = format,
            session = session,
            points = pts,
            terrain = _terrainModel.value
        )
        return Intent(Intent.ACTION_SEND).apply {
            type = format.mimeType
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "${session.name} - ${format.label}")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    fun exportContentString(format: ExportFormat): String? {
        val session = _activeSession.value ?: return null
        val pts = _activePoints.value
        if (pts.isEmpty()) return null
        return SurveyExporter.exportContent(format, session, pts, _terrainModel.value)
    }

    override fun onCleared() {
        gnssManager.stop()
        super.onCleared()
    }
}
