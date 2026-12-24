package com.georelief.survey.ui

import android.app.Application
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.core.content.FileProvider
import com.georelief.survey.data.DemoSurveyGenerator
import com.georelief.survey.data.ExportFormat
import com.georelief.survey.data.PhotoMetadataHelper
import com.georelief.survey.data.SlamCaptureWriter
import com.georelief.survey.data.SurveyDatabase
import com.georelief.survey.data.SurveyExporter
import com.georelief.survey.domain.fusion.AltitudeCalibrator
import com.georelief.survey.domain.fusion.OrientationMath
import com.georelief.survey.domain.fusion.StaticAverager
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.AltitudeCalibrationState
import com.georelief.survey.domain.model.CameraAttitudeState
import com.georelief.survey.domain.model.ColorPalette
import com.georelief.survey.domain.model.LiveTelemetry
import com.georelief.survey.domain.model.SlamCapture
import com.georelief.survey.domain.model.StaticAverageProgress
import com.georelief.survey.domain.model.SurfaceMeasureState
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurveyPhoto
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.model.SurveySettings
import com.georelief.survey.domain.model.ThemeMode
import com.georelief.survey.domain.terrain.TerrainEngine
import com.georelief.survey.domain.terrain.TerrainModel
import com.georelief.survey.sensor.GnssSurveyManager
import com.georelief.survey.service.SurveyForegroundService
import java.io.File
import com.georelief.survey.domain.terrain.SurfaceBuildResult
import com.georelief.survey.domain.terrain.SurfacePatchEngine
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

    /** Max seconds to wait for a 3D satellite fix before giving up on calibration. */
    private val WAIT_FIX_TIMEOUT_SEC = 120

    private val prefs = application.getSharedPreferences("georelief_prefs", Context.MODE_PRIVATE)
    private val db = SurveyDatabase(application)
    private val gnssManager = GnssSurveyManager(application)
    private val staticAverager = StaticAverager()
    private val altitudeCalibrator = AltitudeCalibrator()

    val telemetry: StateFlow<LiveTelemetry> = gnssManager.telemetry
    val orientation: StateFlow<CameraAttitudeState> = gnssManager.orientation

    fun snapshotTelemetry(): LiveTelemetry = gnssManager.snapshotTelemetry()

    private val _sessions = MutableStateFlow<List<SurveySession>>(emptyList())
    val sessions: StateFlow<List<SurveySession>> = _sessions.asStateFlow()

    private val _activeSession = MutableStateFlow<SurveySession?>(null)
    val activeSession: StateFlow<SurveySession?> = _activeSession.asStateFlow()

    private val _activePoints = MutableStateFlow<List<SurveyPoint>>(emptyList())
    val activePoints: StateFlow<List<SurveyPoint>> = _activePoints.asStateFlow()

    private val _activePhotos = MutableStateFlow<List<SurveyPhoto>>(emptyList())
    val activePhotos: StateFlow<List<SurveyPhoto>> = _activePhotos.asStateFlow()

    private val _activeSlamCaptures = MutableStateFlow<List<SlamCapture>>(emptyList())
    val activeSlamCaptures: StateFlow<List<SlamCapture>> = _activeSlamCaptures.asStateFlow()

    private val _surfacePatches = MutableStateFlow<List<SurfacePatch>>(emptyList())
    val surfacePatches: StateFlow<List<SurfacePatch>> = _surfacePatches.asStateFlow()

    private val _terrainModel = MutableStateFlow<TerrainModel?>(null)
    val terrainModel: StateFlow<TerrainModel?> = _terrainModel.asStateFlow()

    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()

    private val _settings = MutableStateFlow(loadSettings())
    val settings: StateFlow<SurveySettings> = _settings.asStateFlow()

    private val _staticProgress = MutableStateFlow(StaticAverageProgress())
    val staticProgress: StateFlow<StaticAverageProgress> = _staticProgress.asStateFlow()

    private val _calibrationState = MutableStateFlow(AltitudeCalibrationState())
    val calibrationState: StateFlow<AltitudeCalibrationState> = _calibrationState.asStateFlow()

    private val _surfaceMeasureState = MutableStateFlow(SurfaceMeasureState())
    val surfaceMeasureState: StateFlow<SurfaceMeasureState> = _surfaceMeasureState.asStateFlow()

    private val _toastMessage = MutableStateFlow<String?>(null)
    val toastMessage: StateFlow<String?> = _toastMessage.asStateFlow()

    private var lastRecordedTelemetryMs = 0L
    private var terrainJob: Job? = null
    private var staticJob: Job? = null
    private var calibrationJob: Job? = null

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
        val prev = _settings.value
        val updated = transform(prev)
        if (updated == prev) return
        _settings.value = updated
        saveSettings(updated)
        if (prev.gridCellSizeM != updated.gridCellSizeM ||
            prev.contourIntervalM != updated.contourIntervalM
        ) {
            rebuildTerrainDebounced()
        }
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
        _surfaceMeasureState.value = SurfaceMeasureState()
        _activeSession.value = session
        viewModelScope.launch {
            val (pts, patches, photos) = withContext(Dispatchers.IO) {
                Triple(
                    db.getPointsForSession(session.id),
                    db.getSurfacePatchesForSession(session.id),
                    db.getPhotosForSession(session.id)
                )
            }
            val slams = withContext(Dispatchers.IO) {
                db.getSlamCapturesForSession(session.id)
            }
            _activePoints.value = pts
            _surfacePatches.value = patches
            _activePhotos.value = photos
            _activeSlamCaptures.value = slams
            rebuildTerrainNow(pts, patches, session)
        }
    }

    fun createNewSessionAndStartRecording(customName: String? = null) {
        if (!_calibrationState.value.isCalibrated) {
            startAltitudeCalibration(
                autoStartRecording = true,
                forceNewSession = true,
                pendingNewSessionName = customName,
                recordCalibrationPoint = true
            )
            return
        }
        createNewSessionAndStartRecordingInternal(customName)
    }

    private fun createNewSessionAndStartRecordingInternal(customName: String? = null) {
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
                _activePhotos.value = emptyList(); _activeSlamCaptures.value = emptyList()
                _surfacePatches.value = emptyList()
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
        if (!_calibrationState.value.isCalibrated) {
            startAltitudeCalibration(
                autoStartRecording = true,
                forceNewSession = false,
                pendingNewSessionName = null,
                recordCalibrationPoint = true
            )
            return
        }
        startOrResumeRecordingInternal()
    }

    private fun startOrResumeRecordingInternal() {
        val current = _activeSession.value
        if (current == null || current.isSimulated) {
            createNewSessionAndStartRecordingInternal()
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

    /**
     * Performs joint Satellite (GNSS) + Barometer altitude calibration.
     * Used both before starting a survey and mid-survey to insert a calibration control point.
     */
    fun startAltitudeCalibration(
        autoStartRecording: Boolean = false,
        forceNewSession: Boolean = false,
        pendingNewSessionName: String? = null,
        recordCalibrationPoint: Boolean = _isRecording.value,
        durationSec: Int = 5
    ) {
        if (_calibrationState.value.isCalibrating) return

        val isMidSurvey = _isRecording.value
        calibrationJob?.cancel()
        altitudeCalibrator.clear()

        calibrationJob = viewModelScope.launch {
            // If no 3D satellite fix is available yet, wait for it (outdoors ~30-90s)
            // instead of failing immediately. The waiting progress is shown in the UI.
            if (!telemetry.value.hasGnssFix || !telemetry.value.hasValidAltitude) {
                _calibrationState.update { prev ->
                    prev.copy(
                        isCalibrating = true,
                        waitingForFix = true,
                        elapsedSec = 0,
                        targetSec = WAIT_FIX_TIMEOUT_SEC,
                        autoStartAfterCalibration = autoStartRecording,
                        isMidSurveyCalibration = isMidSurvey
                    )
                }
                var waited = 0
                while (waited < WAIT_FIX_TIMEOUT_SEC) {
                    if (telemetry.value.hasGnssFix && telemetry.value.hasValidAltitude) break
                    delay(1000L)
                    waited++
                    _calibrationState.update { it.copy(elapsedSec = waited) }
                }
                if (!telemetry.value.hasGnssFix || !telemetry.value.hasValidAltitude) {
                    _calibrationState.update {
                        it.copy(
                            isCalibrating = false,
                            waitingForFix = false,
                            elapsedSec = 0,
                            targetSec = durationSec,
                            autoStartAfterCalibration = false,
                            isMidSurveyCalibration = false
                        )
                    }
                    showToast("等待卫星 3D 定位超时（${WAIT_FIX_TIMEOUT_SEC}s）：请移至室外开阔处，看到可用卫星后再校准")
                    return@launch
                }
                _calibrationState.update {
                    it.copy(waitingForFix = false, elapsedSec = 0, targetSec = durationSec)
                }
            }

            val totalTicks = durationSec * 2
            for (tick in 1..totalTicks) {
                val cur = telemetry.value
                if (cur.hasGnssFix && cur.hasValidAltitude) {
                    val gnssAlt = cur.rawGnssMslM
                    altitudeCalibrator.addGnssSample(
                        gnssMslAltM = gnssAlt,
                        verticalAccuracyM = cur.vAccuracyM,
                        hdop = cur.hdop,
                        satellitesUsed = cur.constellations.usedInFix,
                        avgCn0DbHz = cur.constellations.avgCn0DbHz,
                        fixQuality = cur.fixQuality,
                        hasDualFrequency = cur.constellations.hasDualFrequency,
                        lat = cur.latitude,
                        lon = cur.longitude,
                        hAccuracyM = cur.hAccuracyM
                    )
                }
                val baroAlt = cur.baroAltM
                val pressure = cur.pressureHpa
                if (baroAlt != null && pressure != null) {
                    altitudeCalibrator.addBaroSample(baroAltM = baroAlt, pressureHpa = pressure)
                }

                val partial = altitudeCalibrator.computeResult()
                _calibrationState.update { prev ->
                    prev.copy(
                        isCalibrating = true,
                        elapsedSec = ((tick + 1) / 2).coerceAtMost(durationSec),
                        targetSec = durationSec,
                        gnssSampleCount = altitudeCalibrator.gnssCount,
                        baroSampleCount = altitudeCalibrator.baroCount,
                        liveEstimateAltM = partial?.calibratedAltM ?: cur.fusedAltM,
                        autoStartAfterCalibration = autoStartRecording,
                        isMidSurveyCalibration = isMidSurvey
                    )
                }
                delay(500L)
            }

            val result = altitudeCalibrator.computeResult()
            if (result == null) {
                _calibrationState.update {
                    it.copy(
                        isCalibrating = false,
                        autoStartAfterCalibration = false,
                        isMidSurveyCalibration = false
                    )
                }
                showToast("卫星高度校准失败：有效样本不足，请保持静止重试")
                return@launch
            }

            gnssManager.calibrateWithSatelliteAndBarometer(
                calibratedElevationM = result.calibratedAltM,
                elevationSigmaM = result.sigmaVerticalM,
                meanBaroAltM = result.meanBaroAltM,
                calibratedLat = result.calibratedLat,
                calibratedLon = result.calibratedLon,
                sigmaHorizontalM = result.sigmaHorizontalM
            )

            val now = System.currentTimeMillis()
            _calibrationState.update { prev ->
                prev.copy(
                    isCalibrating = false,
                    isCalibrated = true,
                    elapsedSec = durationSec,
                    targetSec = durationSec,
                    gnssSampleCount = result.gnssSampleCount,
                    baroSampleCount = result.baroSampleCount,
                    liveEstimateAltM = result.calibratedAltM,
                    calibratedAltM = result.calibratedAltM,
                    calibratedSigmaM = result.sigmaVerticalM,
                    calibratedPressureHpa = result.meanPressureHpa,
                    calibratedBaroBiasM = result.baroBiasM,
                    usedBarometer = result.usedBarometer,
                    calibrationCount = prev.calibrationCount + 1,
                    lastCalibratedAtMs = now,
                    autoStartAfterCalibration = false,
                    isMidSurveyCalibration = false
                )
            }

            val modeDesc = if (result.usedBarometer && result.meanPressureHpa != null) {
                "卫星+气压 ${String.format(Locale.US, "%.1f", result.meanPressureHpa)}hPa"
            } else {
                "卫星平差(无气压计)"
            }

            if (autoStartRecording) {
                if (forceNewSession) {
                    val session = createSessionSync(pendingNewSessionName)
                    if (session != null) {
                        if (recordCalibrationPoint) {
                            persistCalibrationPoint(session, result, modeDesc)
                        }
                        startRecordingOnSession(session)
                    }
                } else {
                    val current = _activeSession.value
                    val session = if (current == null || current.isSimulated) {
                        createSessionSync(null)
                    } else {
                        current
                    }
                    if (session != null) {
                        if (recordCalibrationPoint) {
                            persistCalibrationPoint(session, result, modeDesc)
                        }
                        startRecordingOnSession(session)
                    }
                }
            } else if (recordCalibrationPoint) {
                val session = ensureWritableSession()
                if (session != null) {
                    persistCalibrationPoint(session, result, modeDesc)
                }
            }

            showToast(
                "当前海拔校准完成(${modeDesc})：海拔 ${String.format(Locale.US, "%.2f", result.calibratedAltM)}m (±${String.format(Locale.US, "%.2f", result.sigmaVerticalM)}m)"
            )
        }
    }

    /**
     * Triggered by the mid-survey "校准当前高度" button to re-calibrate altitude with
     * satellite + barometer and insert a calibration control point into the active survey.
     */
    fun calibrateCurrentAltitudeMidSurvey() {
        startAltitudeCalibration(
            autoStartRecording = false,
            forceNewSession = false,
            pendingNewSessionName = null,
            recordCalibrationPoint = true
        )
    }

    fun cancelAltitudeCalibration() {
        calibrationJob?.cancel()
        altitudeCalibrator.clear()
        _calibrationState.update {
            it.copy(
                isCalibrating = false,
                waitingForFix = false,
                elapsedSec = 0,
                targetSec = 5,
                autoStartAfterCalibration = false,
                isMidSurveyCalibration = false
            )
        }
    }

    private suspend fun createSessionSync(customName: String?): SurveySession? {
        val t = telemetry.value
        val timeTag = SimpleDateFormat("MMdd_HHmm", Locale.CHINA).format(Date())
        val name = customName?.takeIf { it.isNotBlank() } ?: "测区_$timeTag"
        val originLat = if (t.hasGnssFix) t.latitude else 0.0
        val originLon = if (t.hasGnssFix) t.longitude else 0.0

        val id = withContext(Dispatchers.IO) {
            db.createSession(name = name, originLat = originLat, originLon = originLon)
        }
        refreshSessions()
        val session = _sessions.value.firstOrNull { it.id == id }
        if (session != null) {
            _activeSession.value = session
            _activePoints.value = emptyList()
            _activePhotos.value = emptyList(); _activeSlamCaptures.value = emptyList()
            _surfacePatches.value = emptyList()
            _terrainModel.value = null
        }
        return session
    }

    private suspend fun ensureWritableSession(): SurveySession? {
        val t = telemetry.value
        var session = _activeSession.value
        if (session == null || session.isSimulated) {
            session = createSessionSync(null) ?: return null
        } else if (session.originLat == 0.0 && session.originLon == 0.0 && t.hasGnssFix) {
            withContext(Dispatchers.IO) {
                db.updateSessionOrigin(session.id, t.latitude, t.longitude)
            }
            session = session.copy(originLat = t.latitude, originLon = t.longitude)
            _activeSession.value = session
        }
        return session
    }

    private suspend fun persistCalibrationPoint(
        session: SurveySession,
        result: com.georelief.survey.domain.fusion.AltitudeCalibrationResult,
        modeDesc: String
    ) {
        val t = telemetry.value
        if (!t.hasGnssFix) return
        var anchoredSession = session
        if (anchoredSession.originLat == 0.0 && anchoredSession.originLon == 0.0) {
            withContext(Dispatchers.IO) {
                db.updateSessionOrigin(anchoredSession.id, t.latitude, t.longitude)
            }
            anchoredSession = anchoredSession.copy(originLat = t.latitude, originLon = t.longitude)
            _activeSession.value = anchoredSession
        }
        val (eastM, northM) = GeoProjection.toLocalEnuMeters(
            t.latitude,
            t.longitude,
            anchoredSession.originLat,
            anchoredSession.originLon
        )
        val pt = SurveyPoint(
            sessionId = anchoredSession.id,
            timestampMs = System.currentTimeMillis(),
            latitude = t.latitude,
            longitude = t.longitude,
            eastM = eastM,
            northM = northM,
            fusedAltM = result.calibratedAltM,
            rawGnssAltM = t.rawGnssMslM,
            ellipsoidAltM = t.ellipsoidAltM,
            geoidOffsetM = t.geoidOffsetM,
            baroAltM = result.meanBaroAltM ?: t.baroAltM,
            pressureHpa = result.meanPressureHpa ?: t.pressureHpa,
            hAccuracyM = t.hAccuracyM,
            vAccuracyM = result.sigmaVerticalM.toFloat(),
            hdop = t.hdop,
            satellitesUsed = t.constellations.usedInFix,
            avgCn0 = t.constellations.avgCn0DbHz,
            fixQuality = t.fixQuality,
            isControlPoint = true,
            note = "高度校准点($modeDesc, σv=${String.format(Locale.US, "%.2f", result.sigmaVerticalM)}m)"
        )
        persistPoint(pt, anchoredSession)
    }

    // ==================== Flat Ground & Slope Surface Generation ====================

    fun startSurfaceMeasureMode(type: SurfacePatchType) {
        _surfaceMeasureState.value = SurfaceMeasureState(
            isActive = true,
            type = type,
            collectedPoints = emptyList()
        )
        showToast("已进入${type.label}采点模式，请依次测量 3 个以上边界点")
    }

    fun captureSurfaceMeasurePoint() {
        val state = _surfaceMeasureState.value
        if (!state.isActive) return
        val t = telemetry.value
        if (!t.hasGnssFix) {
            showToast("尚未获得卫星定位，无法采集${state.type.label}点")
            return
        }
        viewModelScope.launch {
            val session = ensureWritableSession() ?: return@launch
            val (eastM, northM) = GeoProjection.toLocalEnuMeters(
                t.latitude,
                t.longitude,
                session.originLat,
                session.originLon
            )
            val idx = state.collectedPoints.size + 1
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
                note = "${state.type.label}测点 #$idx"
            )
            val saved = persistPoint(pt, session)
            _surfaceMeasureState.update { cur ->
                cur.copy(collectedPoints = cur.collectedPoints + saved)
            }
            showToast("已采第 $idx 个${state.type.label}点 (${String.format(Locale.US, "%.2f", saved.fusedAltM)}m)")
        }
    }

    fun finishSurfaceMeasureMode() {
        val state = _surfaceMeasureState.value
        if (!state.isActive) return
        val session = _activeSession.value
        if (session == null) {
            showToast("当前没有活动测区")
            return
        }
        if (state.collectedPoints.size < 3) {
            showToast("已采集 ${state.collectedPoints.size} 个点，至少需要 3 个点才能生成${state.type.label}")
            return
        }
        viewModelScope.launch {
            val ok = buildAndSaveSurfacePatch(session, state.type, state.collectedPoints)
            if (ok) {
                _surfaceMeasureState.value = SurfaceMeasureState()
            }
        }
    }

    fun cancelSurfaceMeasureMode() {
        _surfaceMeasureState.value = SurfaceMeasureState()
    }

    fun createSurfaceFromSelectedPoints(type: SurfacePatchType, pointIds: Set<Long>, onSuccess: () -> Unit = {}) {
        val session = _activeSession.value
        if (session == null) {
            showToast("当前没有活动测区")
            return
        }
        val selected = _activePoints.value.filter { it.id in pointIds }
        if (selected.size < 3) {
            showToast("请至少选取 3 个已测点以生成${type.label}")
            return
        }
        viewModelScope.launch {
            val ok = buildAndSaveSurfacePatch(session, type, selected)
            if (ok) {
                onSuccess()
            }
        }
    }

    private suspend fun buildAndSaveSurfacePatch(
        session: SurveySession,
        type: SurfacePatchType,
        sourcePoints: List<SurveyPoint>
    ): Boolean {
        val existingOfType = _surfacePatches.value.count { it.type == type }
        val name = "${type.label} #${existingOfType + 1}"
        val buildResult = withContext(Dispatchers.Default) {
            SurfacePatchEngine.createSurfacePatch(
                sessionId = session.id,
                type = type,
                points = sourcePoints,
                name = name
            )
        }
        return when (buildResult) {
            is SurfaceBuildResult.Failure -> {
                showToast(buildResult.reason)
                false
            }
            is SurfaceBuildResult.Success -> {
                val id = withContext(Dispatchers.IO) {
                    db.insertSurfacePatch(buildResult.patch)
                }
                val savedPatch = buildResult.patch.copy(id = id)
                val updatedPatches = _surfacePatches.value + savedPatch
                _surfacePatches.value = updatedPatches
                rebuildTerrainNow(_activePoints.value, updatedPatches, session)

                val detail = if (type == SurfacePatchType.FLAT) {
                    "高程 ${String.format(Locale.US, "%.2f", savedPatch.planeC)}m · 面积 ${String.format(Locale.US, "%.1f", savedPatch.areaM2)}㎡"
                } else {
                    val dir = SurfacePatchEngine.formatAspectDirection(savedPatch.aspectDeg)
                    "坡度 ${String.format(Locale.US, "%.1f", savedPatch.slopeDeg)}°(${dir}坡) · 面积 ${String.format(Locale.US, "%.1f", savedPatch.areaM2)}㎡"
                }
                showToast("已生成${savedPatch.name}：$detail")
                true
            }
        }
    }

    fun deleteSurfacePatch(patchId: Long) {
        val session = _activeSession.value ?: return
        viewModelScope.launch {
            withContext(Dispatchers.IO) { db.deleteSurfacePatch(patchId) }
            val updated = _surfacePatches.value.filterNot { it.id == patchId }
            _surfacePatches.value = updated
            rebuildTerrainNow(_activePoints.value, updated, session)
            showToast("已移除地形面片")
        }
    }

    // ==================== Adaptive & Control Point Recording ====================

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
            val session = ensureWritableSession() ?: return@launch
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
                    _activePhotos.value = emptyList(); _activeSlamCaptures.value = emptyList()
                    _surfacePatches.value = emptyList()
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
        val cur = telemetry.value
        _calibrationState.update { prev ->
            prev.copy(
                isCalibrated = true,
                calibratedAltM = knownElevationM,
                calibratedSigmaM = 0.20,
                calibratedPressureHpa = cur.pressureHpa,
                calibratedBaroBiasM = cur.baroBiasM,
                usedBarometer = cur.baroAvailable,
                calibrationCount = prev.calibrationCount + 1,
                lastCalibratedAtMs = System.currentTimeMillis()
            )
        }
        showToast("已完成水准点标定：${String.format(Locale.US, "%.2f", knownElevationM)} m")
    }

    private suspend fun persistPoint(pt: SurveyPoint, session: SurveySession): SurveyPoint {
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
        return saved
    }

    private fun rebuildTerrainDebounced() {
        val pts = _activePoints.value
        val patches = _surfacePatches.value
        val session = _activeSession.value ?: return
        terrainJob?.cancel()
        terrainJob = viewModelScope.launch {
            delay(180L)
            rebuildTerrainNow(pts, patches, session)
        }
    }

    private suspend fun rebuildTerrainNow(
        pts: List<SurveyPoint>,
        patches: List<SurfacePatch>,
        session: SurveySession
    ) {
        val cfg = _settings.value
        val model = withContext(Dispatchers.Default) {
            TerrainEngine.buildTerrainModel(
                points = pts,
                originLat = session.originLat,
                originLon = session.originLon,
                requestedCellSizeM = cfg.gridCellSizeM,
                requestedContourIntervalM = cfg.contourIntervalM,
                surfacePatches = patches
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
                _activePhotos.value = emptyList(); _activeSlamCaptures.value = emptyList()
                _surfacePatches.value = emptyList()
                _terrainModel.value = null
            }
            refreshSessions(selectLatestIfNull = true)
        }
    }

    // ==================== Geotagged Oriented In-App Camera Capture ====================

    /**
     * Saves JPEG bytes directly from in-app Camera2 capture using the exact foreground software
     * telemetry frozen at shutter press, writes fused GPS/altitude/direction/focal metadata into EXIF,
     * names the file by latitude & longitude, and records a paired terrain survey point.
     */
    fun saveInAppCapturedPhoto(
        jpegBytes: ByteArray,
        snapshot: LiveTelemetry,
        physicalFocalMm: Double?,
        equivFocal35mm: Double,
        timestampMs: Long
    ) {
        if (jpegBytes.isEmpty()) {
            showToast("拍照保存失败：图像为空")
            return
        }

        viewModelScope.launch {
            val app = getApplication<Application>()
            val hasPos = snapshot.hasGnssFix
            val useLat = if (hasPos) snapshot.latitude else 0.0
            val useLon = if (hasPos) snapshot.longitude else 0.0
            val useFusedAlt = when {
                snapshot.hasValidAltitude -> snapshot.fusedAltM
                snapshot.baroAltM != null -> snapshot.fusedAltM
                else -> 0.0
            }
            val useRawGnssAlt = if (hasPos) snapshot.rawGnssMslM else 0.0
            val useEllipsoidAlt = if (hasPos) snapshot.ellipsoidAltM else 0.0
            val useHAcc = if (hasPos) snapshot.hAccuracyM else 999f
            val useVAcc = if (hasPos) snapshot.fusedVUncertaintyM.toFloat() else 999f

            val azDeg = if (snapshot.cameraOrientationValid) snapshot.cameraAzimuthDeg else 0.0
            val pitchDeg = if (snapshot.cameraOrientationValid) snapshot.cameraPitchDeg else 0.0
            val rollDeg = if (snapshot.cameraOrientationValid) snapshot.cameraRollDeg else 0.0
            val dirLabel = if (snapshot.cameraOrientationValid) {
                snapshot.cameraDirectionLabel
            } else {
                OrientationMath.formatDirectionLabel(0.0)
            }

            // Ensure writable session
            var session = _activeSession.value
            if (session == null || session.isSimulated) {
                session = withContext(Dispatchers.IO) {
                    val timeTag = SimpleDateFormat("MMdd_HHmm", Locale.CHINA).format(Date())
                    val newId = db.createSession("测区_$timeTag", useLat, useLon)
                    db.getAllSessions().firstOrNull { it.id == newId }
                }
                if (session != null) {
                    _activeSession.value = session
                    _activePoints.value = emptyList()
                    _activePhotos.value = emptyList(); _activeSlamCaptures.value = emptyList()
                    _surfacePatches.value = emptyList()
                }
            } else if (session.originLat == 0.0 && session.originLon == 0.0 && hasPos) {
                val targetId = session.id
                withContext(Dispatchers.IO) {
                    db.updateSessionOrigin(targetId, useLat, useLon)
                }
                session = session.copy(originLat = useLat, originLon = useLon)
                _activeSession.value = session
            }
            if (session == null) return@launch

            val nextNumber = (_activePhotos.value.maxOfOrNull { it.photoNumber } ?: 0) + 1
            val photoCode = String.format(Locale.US, "P%03d", nextNumber)
            val (eastM, northM) = if (hasPos && (session.originLat != 0.0 || session.originLon != 0.0)) {
                GeoProjection.toLocalEnuMeters(useLat, useLon, session.originLat, session.originLon)
            } else {
                0.0 to 0.0
            }

            val (fileName, savedFile) = withContext(Dispatchers.IO) {
                PhotoMetadataHelper.saveCapturedJpegBytes(
                    context = app,
                    jpegBytes = jpegBytes,
                    sessionId = session.id,
                    sessionName = session.name,
                    photoCode = photoCode,
                    timestampMs = timestampMs,
                    latitude = useLat,
                    longitude = useLon,
                    fusedAltM = useFusedAlt,
                    azimuthDeg = azDeg,
                    directionLabel = dirLabel,
                    pitchDeg = pitchDeg,
                    rollDeg = rollDeg,
                    focalLengthMm = physicalFocalMm,
                    equivFocal35mm = equivFocal35mm,
                    hAccuracyM = useHAcc,
                    vAccuracyM = useVAcc
                )
            }

            val eqFocalTag = " · ${String.format(Locale.US, "%.0f", equivFocal35mm)}mm"
            val pitchTag = OrientationMath.formatPitchSummary(pitchDeg)

            // Record paired terrain survey point so every photo maps 1-to-1 onto the terrain
            val pointId: Long? = if (hasPos) {
                val pt = SurveyPoint(
                    sessionId = session.id,
                    timestampMs = timestampMs,
                    latitude = useLat,
                    longitude = useLon,
                    eastM = eastM,
                    northM = northM,
                    fusedAltM = useFusedAlt,
                    rawGnssAltM = useRawGnssAlt,
                    ellipsoidAltM = useEllipsoidAlt,
                    geoidOffsetM = snapshot.geoidOffsetM,
                    baroAltM = snapshot.baroAltM,
                    pressureHpa = snapshot.pressureHpa,
                    hAccuracyM = useHAcc,
                    vAccuracyM = useVAcc,
                    hdop = snapshot.hdop,
                    satellitesUsed = snapshot.constellations.usedInFix,
                    avgCn0 = snapshot.constellations.avgCn0DbHz,
                    fixQuality = snapshot.fixQuality,
                    isControlPoint = true,
                    note = "[$photoCode] $dirLabel · $pitchTag$eqFocalTag"
                )
                persistPoint(pt, session).id
            } else {
                null
            }

            val photo = SurveyPhoto(
                sessionId = session.id,
                pointId = pointId,
                photoNumber = nextNumber,
                photoCode = photoCode,
                fileName = fileName,
                filePath = savedFile.absolutePath,
                timestampMs = timestampMs,
                latitude = useLat,
                longitude = useLon,
                eastM = eastM,
                northM = northM,
                fusedAltM = useFusedAlt,
                rawGnssAltM = useRawGnssAlt,
                ellipsoidAltM = useEllipsoidAlt,
                azimuthDeg = azDeg,
                directionLabel = dirLabel,
                pitchDeg = pitchDeg,
                rollDeg = rollDeg,
                focalLengthMm = physicalFocalMm,
                equivFocal35mm = equivFocal35mm,
                hAccuracyM = useHAcc,
                vAccuracyM = useVAcc
            )

            val insertedPhotoId = withContext(Dispatchers.IO) { db.insertPhoto(photo) }
            val savedPhoto = photo.copy(id = insertedPhotoId)
            _activePhotos.value = _activePhotos.value + savedPhoto
            refreshSessions()

            val posMsg = if (hasPos) fileName else "待定位_$fileName"
            showToast("已保存 $photoCode ($posMsg) · $dirLabel · $pitchTag$eqFocalTag")
        }
    }

    fun deletePhoto(photo: SurveyPhoto) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { db.deletePhoto(photo) }
            _activePhotos.value = _activePhotos.value.filterNot { it.id == photo.id }
            refreshSessions()
            showToast("已删除照片 ${photo.photoCode}")
        }
    }

    // ==================== KV-SLAM Synchronized Video + Telemetry Capture ====================

    data class PreparedSlamTarget(
        val session: SurveySession,
        val captureNumber: Int,
        val captureCode: String,
        val directoryName: String,
        val captureDir: File
    )

    suspend fun prepareSlamCaptureTarget(startedAtMs: Long): PreparedSlamTarget? {
        val session = ensureWritableSession() ?: return null
        val app = getApplication<Application>()
        val existing = withContext(Dispatchers.IO) { db.getSlamCapturesForSession(session.id) }
        val nextNum = (existing.maxOfOrNull { it.captureNumber } ?: 0) + 1
        val code = String.format(Locale.US, "S%03d", nextNum)
        val dirName = SlamCaptureWriter.createCaptureDirectoryName(code, startedAtMs)
        val dir = File(app.filesDir, "survey_slam/session_${session.id}/$dirName").apply { mkdirs() }
        return PreparedSlamTarget(
            session = session,
            captureNumber = nextNum,
            captureCode = code,
            directoryName = dirName,
            captureDir = dir
        )
    }

    fun saveCompletedSlamCapture(
        target: PreparedSlamTarget,
        startedAtMs: Long,
        width: Int,
        height: Int,
        fps: Int,
        stats: SlamCaptureWriter.FinishStats
    ) {
        viewModelScope.launch {
            var session = target.session
            if (session.originLat == 0.0 && session.originLon == 0.0 &&
                (stats.effectiveOriginLat != 0.0 || stats.effectiveOriginLon != 0.0)
            ) {
                withContext(Dispatchers.IO) {
                    db.updateSessionOrigin(session.id, stats.effectiveOriginLat, stats.effectiveOriginLon)
                }
                session = session.copy(
                    originLat = stats.effectiveOriginLat,
                    originLon = stats.effectiveOriginLon
                )
                if (_activeSession.value?.id == session.id) {
                    _activeSession.value = session
                }
            }
            val capture = SlamCapture(
                sessionId = session.id,
                captureNumber = target.captureNumber,
                captureCode = target.captureCode,
                directoryName = target.directoryName,
                directoryPath = target.captureDir.absolutePath,
                startedAtMs = startedAtMs,
                durationMs = stats.durationMs,
                width = width,
                height = height,
                fps = fps,
                telemetrySampleCount = stats.telemetrySampleCount,
                hasGnssAnchor = stats.hasGnssAnchor,
                videoSizeBytes = stats.videoSizeBytes,
                note = "KV-SLAM ${width}x${height}@${fps}fps"
            )
            val insertedId = withContext(Dispatchers.IO) { db.insertSlamCapture(capture) }
            val saved = capture.copy(id = insertedId)
            if (_activeSession.value?.id == session.id) {
                _activeSlamCaptures.value = _activeSlamCaptures.value + saved
            }
            refreshSessions()
            val sec = stats.durationMs / 1000.0
            val mb = stats.videoSizeBytes / (1024.0 * 1024.0)
            showToast(
                String.format(
                    Locale.US,
                    "已保存 SLAM 扫描 %s (%.1fs · %d条遥测 · %.1fMB)",
                    saved.captureCode,
                    sec,
                    saved.telemetrySampleCount,
                    mb
                )
            )
        }
    }

    fun deleteSlamCapture(capture: SlamCapture) {
        viewModelScope.launch {
            withContext(Dispatchers.IO) { db.deleteSlamCapture(capture) }
            _activeSlamCaptures.value = _activeSlamCaptures.value.filterNot { it.id == capture.id }
            refreshSessions()
            showToast("已删除 SLAM 扫描 ${capture.captureCode}")
        }
    }

    fun buildPhotoShareIntent(photo: SurveyPhoto): Intent? {
        val file = File(photo.filePath)
        if (!file.exists()) {
            showToast("找不到照片文件")
            return null
        }
        val app = getApplication<Application>()
        val uri = FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file)
        return Intent(Intent.ACTION_SEND).apply {
            type = "image/jpeg"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "${photo.photoCode} - ${photo.fileName}")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    private val _packing = MutableStateFlow(false)
    val packing = _packing.asStateFlow()

    fun exportBundle(id: Long, destination: Uri?) {
        if (_packing.value) return
        _packing.value = true
        val app = getApplication<Application>()
        viewModelScope.launch {
            var cache: File? = null
            try {
                val uri = withContext(Dispatchers.IO) {
                    val session = db.getAllSessions().firstOrNull { it.id == id } ?: error("测区不存在")
                    val photos = db.getPhotosForSession(id)
                    val points = db.getPointsForSession(id)
                    val slams = db.getSlamCapturesForSession(id)
                    check(points.isNotEmpty() || photos.isNotEmpty() || slams.isNotEmpty()) { "测区为空" }
                    val cfg = _settings.value
                    val terrain = TerrainEngine.buildTerrainModel(
                        points = points, originLat = session.originLat, originLon = session.originLon,
                        requestedCellSizeM = cfg.gridCellSizeM, requestedContourIntervalM = cfg.contourIntervalM,
                        surfacePatches = db.getSurfacePatchesForSession(id)
                    )
                    val target = destination ?: run {
                        val dir = File(app.cacheDir, "exports").apply { mkdirs() }
                        val file = File.createTempFile("GeoRelief_${id}_", ".zip", dir)
                        cache = file
                        FileProvider.getUriForFile(app, "${app.packageName}.fileprovider", file)
                    }
                    val stream = app.contentResolver.openOutputStream(target) ?: error("无法写入文件")
                    stream.use {
                        SurveyExporter.writeBundle(
                            it,
                            File(app.filesDir, "survey_photos/session_$id"),
                            session,
                            points,
                            terrain,
                            photos,
                            slams
                        )
                    }
                    target
                }
                if (destination != null) showToast("测区 ZIP 已保存")
                else app.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
                    type = "application/zip"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }, "分享测区 ZIP").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            } catch (e: Exception) {
                cache?.delete()
                showToast("打包失败，未完成的文件请勿使用 · ${e.message}")
            } finally {
                _packing.value = false
            }
        }
    }

    fun buildExportIntent(format: ExportFormat): Intent? {
        val session = _activeSession.value ?: return null
        val pts = _activePoints.value
        val photos = _activePhotos.value
        if (pts.isEmpty() && photos.isEmpty()) {
            showToast("当前测区没有数据可导出")
            return null
        }
        if (format == ExportFormat.PHOTOS_CSV && photos.isEmpty()) {
            showToast("当前测区暂无拍摄照片")
            return null
        }
        val uri: Uri = SurveyExporter.writeToCacheUri(
            context = getApplication(),
            format = format,
            session = session,
            points = pts,
            terrain = _terrainModel.value,
            photos = photos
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
        val photos = _activePhotos.value
        if (pts.isEmpty() && photos.isEmpty()) return null
        if (format == ExportFormat.PHOTOS_CSV && photos.isEmpty()) return null
        return SurveyExporter.exportContent(format, session, pts, _terrainModel.value, photos)
    }

    override fun onCleared() {
        gnssManager.stop()
        super.onCleared()
    }
}
