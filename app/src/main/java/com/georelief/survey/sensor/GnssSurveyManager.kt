package com.georelief.survey.sensor

import android.annotation.SuppressLint
import android.content.Context
import android.location.GnssMeasurementsEvent
import android.location.GnssStatus
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.location.OnNmeaMessageListener
import android.location.altitude.AltitudeConverter
import android.os.Build
import android.os.Handler
import android.os.Looper
import com.georelief.survey.domain.fusion.ElevationKalmanFilter
import com.georelief.survey.domain.fusion.HorizontalKalmanFilter
import com.georelief.survey.domain.fusion.NmeaGgaData
import com.georelief.survey.domain.fusion.NmeaGstData
import com.georelief.survey.domain.fusion.NmeaParser
import com.georelief.survey.domain.model.CameraAttitudeState
import com.georelief.survey.domain.model.ConstellationStats
import com.georelief.survey.domain.model.FixQuality
import com.georelief.survey.domain.model.LiveTelemetry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlin.math.abs

data class PoseSnapshot(
    val timestampMs: Long,
    val azimuthDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
    val directionLabel: String,
    val orientationValid: Boolean,
    val latitude: Double,
    val longitude: Double,
    val fusedAltM: Double,
    val rawGnssMslM: Double,
    val ellipsoidAltM: Double,
    val hAccuracyM: Float,
    val vAccuracyM: Float,
    val hasGnssFix: Boolean
)

/**
 * Coordinates Android GNSS Location, GnssStatus, NMEA (GGA/GST), Raw Measurements capability,
 * Android 14+ EGM2008 AltitudeConverter, Barometer readings, and an Accelerometer stationary
 * anti-drift guard (accelerometer is strictly used to prevent drift, never for altitude calculation).
 */
class GnssSurveyManager(private val context: Context) {

    private val locationManager = context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val kalmanFilter = ElevationKalmanFilter()
    private val horizontalFilter = HorizontalKalmanFilter()
    private val altitudeConverter: AltitudeConverter? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) AltitudeConverter() else null

    private val _telemetry = MutableStateFlow(LiveTelemetry())
    val telemetry: StateFlow<LiveTelemetry> = _telemetry.asStateFlow()

    // Dedicated high-rate orientation flow so ~18 Hz attitude updates only recompose compass/horizon HUDs
    private val _orientation = MutableStateFlow(CameraAttitudeState())
    val orientation: StateFlow<CameraAttitudeState> = _orientation.asStateFlow()

    @Volatile
    private var lastBaroUiEmitMs = 0L

    // Rolling 90-second pose & location ring buffer (~15-18 Hz) for exact shutter-time lookup
    private val poseHistoryLock = Any()
    private val poseHistory = ArrayDeque<PoseSnapshot>(1800)

    private val orientationTracker = CameraOrientationTracker(context) { attitude, ts ->
        val cur = _telemetry.value
        val snap = PoseSnapshot(
            timestampMs = ts,
            azimuthDeg = attitude.azimuthDeg,
            pitchDeg = attitude.pitchDeg,
            rollDeg = attitude.rollDeg,
            directionLabel = attitude.directionLabel,
            orientationValid = true,
            latitude = cur.latitude,
            longitude = cur.longitude,
            fusedAltM = cur.fusedAltM,
            rawGnssMslM = cur.rawGnssMslM,
            ellipsoidAltM = cur.ellipsoidAltM,
            hAccuracyM = cur.hAccuracyM,
            vAccuracyM = cur.vAccuracyM,
            hasGnssFix = cur.hasGnssFix
        )
        synchronized(poseHistoryLock) {
            while (poseHistory.size >= 1800) {
                poseHistory.removeFirst()
            }
            poseHistory.addLast(snap)
        }
        _orientation.value = CameraAttitudeState(
            azimuthDeg = attitude.azimuthDeg,
            pitchDeg = attitude.pitchDeg,
            rollDeg = attitude.rollDeg,
            directionLabel = attitude.directionLabel,
            isValid = true
        )
    }

    private val driftGuard = AccelerometerDriftGuard(context) { isStationary ->
        kalmanFilter.setStationary(isStationary)
        horizontalFilter.setStationary(isStationary)
        if (_telemetry.value.isStationary != isStationary) {
            _telemetry.update { it.copy(isStationary = isStationary) }
        }
    }

    private val barometerManager = BarometerManager(context) { pressureHpa, baroAltM, ts ->
        val fused = if (kalmanFilter.isInitialized) {
            kalmanFilter.updateBarometer(baroAltM, ts)
        } else {
            _telemetry.value.fusedAltM
        }
        val prev = _telemetry.value
        val altDelta = if (kalmanFilter.isInitialized) abs(fused - prev.fusedAltM) else 0.0
        val pressDelta = prev.pressureHpa?.let { abs(pressureHpa - it) } ?: 99.0
        val shouldEmitUi = (ts - lastBaroUiEmitMs >= 120L) || !prev.baroAvailable || altDelta >= 0.015 || pressDelta >= 0.08
        if (shouldEmitUi) {
            lastBaroUiEmitMs = ts
            _telemetry.update { cur ->
                cur.copy(
                    pressureHpa = pressureHpa,
                    baroAltM = baroAltM,
                    baroAvailable = true,
                    fusedAltM = if (kalmanFilter.isInitialized) fused else cur.fusedAltM,
                    baroBiasM = if (kalmanFilter.isInitialized) kalmanFilter.baroBiasM else 0.0,
                    fusedVUncertaintyM = if (kalmanFilter.isInitialized) kalmanFilter.elevationStdM else cur.fusedVUncertaintyM
                )
            }
        }
    }

    /** Returns an atomic snapshot merging latest GNSS/Baro telemetry with latest 3D camera attitude. */
    fun snapshotTelemetry(): LiveTelemetry {
        val t = _telemetry.value
        val o = _orientation.value
        return t.copy(
            cameraAzimuthDeg = o.azimuthDeg,
            cameraPitchDeg = o.pitchDeg,
            cameraRollDeg = o.rollDeg,
            cameraDirectionLabel = o.directionLabel,
            cameraOrientationValid = o.isValid
        )
    }

    @Volatile
    private var latestGga: NmeaGgaData? = null

    @Volatile
    private var latestGst: NmeaGstData? = null

    @Volatile
    private var started = false

    private val locationListener = LocationListener { location ->
        scope.launch {
            handleLocation(location)
        }
    }

    private val gnssStatusCallback = object : GnssStatus.Callback() {
        override fun onSatelliteStatusChanged(status: GnssStatus) {
            val total = status.satelliteCount
            var used = 0
            var gps = 0
            var bds = 0
            var gal = 0
            var glo = 0
            var qzss = 0
            var cn0Sum = 0.0
            var cn0Count = 0
            var maxCn0 = 0.0
            var dualFreq = false

            for (i in 0 until total) {
                val cn0 = status.getCn0DbHz(i).toDouble()
                if (cn0 > 0.0) {
                    cn0Sum += cn0
                    cn0Count++
                    if (cn0 > maxCn0) maxCn0 = cn0
                }
                if (status.usedInFix(i)) {
                    used++
                }
                when (status.getConstellationType(i)) {
                    GnssStatus.CONSTELLATION_GPS -> gps++
                    GnssStatus.CONSTELLATION_BEIDOU -> bds++
                    GnssStatus.CONSTELLATION_GALILEO -> gal++
                    GnssStatus.CONSTELLATION_GLONASS -> glo++
                    GnssStatus.CONSTELLATION_QZSS -> qzss++
                }
                if (status.hasCarrierFrequencyHz(i)) {
                    val freq = status.getCarrierFrequencyHz(i)
                    // L5 / E5a / B2a (~1176 MHz) or L2 (~1227 MHz)
                    if (freq in 1.10e9f..1.30e9f) {
                        dualFreq = true
                    }
                }
            }

            val stats = ConstellationStats(
                totalVisible = total,
                usedInFix = used,
                gpsCount = gps,
                bdsCount = bds,
                galileoCount = gal,
                glonassCount = glo,
                qzssCount = qzss,
                avgCn0DbHz = if (cn0Count > 0) cn0Sum / cn0Count else 0.0,
                maxCn0DbHz = maxCn0,
                hasDualFrequency = dualFreq
            )
            _telemetry.update { it.copy(constellations = stats) }
        }
    }

    private val nmeaListener = OnNmeaMessageListener { message, timestamp ->
        val trimmed = message.trim()
        if (trimmed.contains("GGA")) {
            NmeaParser.parseGga(trimmed, timestamp)?.let { latestGga = it }
        } else if (trimmed.contains("GST")) {
            NmeaParser.parseGst(trimmed, timestamp)?.let { latestGst = it }
        }
    }

    private val rawMeasCallback = object : GnssMeasurementsEvent.Callback() {
        override fun onGnssMeasurementsReceived(eventArgs: GnssMeasurementsEvent) {
            if (!_telemetry.value.rawMeasurementsSupported) {
                _telemetry.update { it.copy(rawMeasurementsSupported = true) }
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun start() {
        if (started) return
        started = true
        _telemetry.update { it.copy(baroAvailable = barometerManager.isAvailable) }
        barometerManager.start()
        driftGuard.start()
        orientationTracker.start()

        try {
            if (locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)) {
                locationManager.requestLocationUpdates(
                    LocationManager.GPS_PROVIDER,
                    500L,
                    0f,
                    locationListener,
                    Looper.getMainLooper()
                )
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                locationManager.isProviderEnabled(LocationManager.FUSED_PROVIDER)
            ) {
                // Keep GPS primary; only fall back to lastKnown if needed
            }
        } catch (_: SecurityException) {
            started = false
            barometerManager.stop()
            driftGuard.stop()
            return
        }

        try {
            locationManager.registerGnssStatusCallback(gnssStatusCallback, mainHandler)
        } catch (_: Exception) {
        }

        try {
            locationManager.addNmeaListener(nmeaListener, mainHandler)
        } catch (_: Exception) {
        }

        try {
            locationManager.registerGnssMeasurementsCallback(rawMeasCallback, mainHandler)
        } catch (_: Exception) {
        }
    }

    fun stop() {
        if (!started) return
        started = false
        barometerManager.stop()
        driftGuard.stop()
        orientationTracker.stop()
        try {
            locationManager.removeUpdates(locationListener)
        } catch (_: Exception) {
        }
        try {
            locationManager.unregisterGnssStatusCallback(gnssStatusCallback)
        } catch (_: Exception) {
        }
        try {
            locationManager.removeNmeaListener(nmeaListener)
        } catch (_: Exception) {
        }
        try {
            locationManager.unregisterGnssMeasurementsCallback(rawMeasCallback)
        } catch (_: Exception) {
        }
    }

    fun calibrateBenchmark(knownElevationM: Double) {
        kalmanFilter.calibrateBenchmark(knownElevationM)
        _telemetry.update {
            it.copy(
                fusedAltM = kalmanFilter.elevationM,
                baroBiasM = kalmanFilter.baroBiasM,
                fusedVUncertaintyM = kalmanFilter.elevationStdM
            )
        }
    }

    fun calibrateWithSatelliteAndBarometer(
        calibratedElevationM: Double,
        elevationSigmaM: Double,
        meanBaroAltM: Double?,
        calibratedLat: Double? = null,
        calibratedLon: Double? = null,
        sigmaHorizontalM: Double? = null
    ) {
        kalmanFilter.calibrateWithSatelliteAndBarometer(
            calibratedElevationM = calibratedElevationM,
            elevationSigmaM = elevationSigmaM,
            meanBaroAltM = meanBaroAltM,
            timestampMs = System.currentTimeMillis()
        )
        if (calibratedLat != null && calibratedLon != null && sigmaHorizontalM != null) {
            horizontalFilter.anchorStaticFix(calibratedLat, calibratedLon, sigmaHorizontalM)
        }
        _telemetry.update {
            it.copy(
                latitude = calibratedLat ?: it.latitude,
                longitude = calibratedLon ?: it.longitude,
                hAccuracyM = sigmaHorizontalM?.toFloat() ?: it.hAccuracyM,
                fusedAltM = kalmanFilter.elevationM,
                baroBiasM = kalmanFilter.baroBiasM,
                fusedVUncertaintyM = kalmanFilter.elevationStdM
            )
        }
    }

    fun resetFilter() {
        kalmanFilter.reset()
        horizontalFilter.reset()
    }

    /**
     * Finds the pose & software location snapshot closest to [targetTimeMs] within [maxWindowMs].
     */
    fun findClosestPoseSnapshot(targetTimeMs: Long, maxWindowMs: Long = 20_000L): PoseSnapshot? {
        synchronized(poseHistoryLock) {
            var best: PoseSnapshot? = null
            var bestDiff = Long.MAX_VALUE
            for (snap in poseHistory) {
                val diff = abs(snap.timestampMs - targetTimeMs)
                if (diff < bestDiff) {
                    bestDiff = diff
                    best = snap
                }
            }
            return if (best != null && bestDiff <= maxWindowMs) best else null
        }
    }

    private suspend fun handleLocation(location: Location) {
        val now = System.currentTimeMillis()
        val hasValid3dAlt = location.hasAltitude() &&
            (location.altitude != 0.0 || location.hasVerticalAccuracy())
        val ellipsoidAlt = if (hasValid3dAlt) location.altitude else _telemetry.value.ellipsoidAltM

        val gga = latestGga?.takeIf { now - it.timestampMs < 4000L }
        val gst = latestGst?.takeIf { now - it.timestampMs < 4000L }

        var mslAlt = ellipsoidAlt
        var geoidOffset = _telemetry.value.geoidOffsetM
        var geoidSource = _telemetry.value.geoidSource
        var altObserved = false

        // Priority 1: Live NMEA GGA orthometric height + geoid undulation (includes RTK/external GNSS)
        if (gga?.mslAltitudeM != null) {
            mslAlt = gga.mslAltitudeM
            geoidOffset = gga.geoidSeparationM ?: (ellipsoidAlt - mslAlt)
            geoidSource = "NMEA-GGA"
            altObserved = true
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && hasValid3dAlt) {
            // Priority 2: Android 14+ built-in EGM2008 AltitudeConverter
            try {
                altitudeConverter?.addMslAltitudeToLocation(context, location)
                if (location.hasMslAltitude()) {
                    mslAlt = location.mslAltitudeMeters
                    geoidOffset = ellipsoidAlt - mslAlt
                    geoidSource = "EGM2008"
                    altObserved = true
                }
            } catch (_: Exception) {
                try {
                    if (altitudeConverter?.tryAddMslAltitudeToLocation(location) == true && location.hasMslAltitude()) {
                        mslAlt = location.mslAltitudeMeters
                        geoidOffset = ellipsoidAlt - mslAlt
                        geoidSource = "EGM2008"
                        altObserved = true
                    }
                } catch (_: Exception) {
                }
            }
        } else if (hasValid3dAlt) {
            altObserved = true
        }

        val hAcc = if (location.hasAccuracy()) location.accuracy else 20f
        val vAcc = when {
            gst?.altStdM != null -> gst.altStdM.toFloat()
            location.hasVerticalAccuracy() -> location.verticalAccuracyMeters
            else -> (hAcc * 1.6f).coerceAtLeast(6f)
        }
        val fixQuality = gga?.fixQuality?.takeIf { it != FixQuality.INVALID } ?: FixQuality.GNSS_SINGLE
        val constStats = _telemetry.value.constellations
        val satsUsed = maxOf(constStats.usedInFix, gga?.satellitesUsed ?: 0)

        if (altObserved) {
            kalmanFilter.updateGnss(
                gnssMslAltM = mslAlt,
                verticalAccuracyM = vAcc,
                hdop = gga?.hdop,
                satellitesUsed = satsUsed,
                avgCn0DbHz = constStats.avgCn0DbHz,
                fixQuality = fixQuality,
                timestampMs = now,
                hasDualFrequency = constStats.hasDualFrequency
            )
        }

        val speedMps = if (location.hasSpeed()) location.speed else 0f
        val horizFix = horizontalFilter.updateGnss(
            lat = location.latitude,
            lon = location.longitude,
            hAccuracyM = hAcc,
            speedMps = speedMps,
            hdop = gga?.hdop,
            satellitesUsed = satsUsed,
            avgCn0DbHz = constStats.avgCn0DbHz,
            hasDualFrequency = constStats.hasDualFrequency,
            fixQuality = fixQuality,
            timestampMs = now
        )
        orientationTracker.updateLocationForDeclination(
            lat = horizFix.latitude,
            lon = horizFix.longitude,
            altM = if (kalmanFilter.isInitialized) kalmanFilter.elevationM else mslAlt
        )

        _telemetry.update { cur ->
            cur.copy(
                latitude = horizFix.latitude,
                longitude = horizFix.longitude,
                fusedAltM = if (kalmanFilter.isInitialized) kalmanFilter.elevationM else cur.fusedAltM,
                rawGnssMslM = if (altObserved) mslAlt else cur.rawGnssMslM,
                ellipsoidAltM = ellipsoidAlt,
                geoidOffsetM = geoidOffset,
                geoidSource = geoidSource,
                baroBiasM = kalmanFilter.baroBiasM,
                hAccuracyM = minOf(hAcc, horizFix.uncertaintyM.toFloat()),
                vAccuracyM = vAcc,
                fusedVUncertaintyM = if (kalmanFilter.isInitialized) kalmanFilter.elevationStdM else cur.fusedVUncertaintyM,
                hdop = gga?.hdop,
                speedMps = speedMps,
                bearingDeg = if (location.hasBearing()) location.bearing else 0f,
                fixQuality = fixQuality,
                hasGnssFix = true,
                hasValidAltitude = cur.hasValidAltitude || altObserved,
                lastUpdateMs = now
            )
        }
    }
}
