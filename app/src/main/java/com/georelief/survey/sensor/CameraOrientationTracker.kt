package com.georelief.survey.sensor

import android.content.Context
import android.hardware.GeomagneticField
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import com.georelief.survey.domain.fusion.CameraAttitude
import com.georelief.survey.domain.fusion.OrientationMath
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Gyro-Stabilized Anti-Drift 3D Compass & Camera Attitude Tracker (AHRS Complementary Filter).
 *
 * Design based on Trail Sense & Madgwick/Mahony yaw-stabilized sensor fusion:
 * 1. Runs `TYPE_ROTATION_VECTOR` at `SENSOR_DELAY_GAME` (50 Hz) to prevent OEM HAL sleep/drift
 *    (critical on Xiaomi HyperOS / MIUI).
 * 2. Runs `TYPE_GAME_ROTATION_VECTOR` (gyro+accel, 100% immune to iron/EMI) in parallel to track
 *    crisp short-term angular rotation deltas.
 * 3. Monitors `TYPE_MAGNETIC_FIELD` magnitude against the local `GeomagneticField.fieldStrength`
 *    and calibration accuracy (`onAccuracyChanged`). When metal/rebar interference is detected
 *    (|B - B_earth| > 12 uT or accuracy <= LOW), automatically slashes magnetic pull to near-zero
 *    and rides the precision gyroscope so the compass needle refuses to swing wildly.
 * 4. Applies tilt-invariant azimuth fusion + stationary micro-deadband (0.35 deg) for rock-steady readings.
 */
class CameraOrientationTracker(
    context: Context,
    private val onAttitude: (attitude: CameraAttitude, timestampMs: Long) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotationSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
    private val gameRotationSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
    private val magneticSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)

    private val usesMagneticNorth: Boolean =
        rotationSensor?.type == Sensor.TYPE_ROTATION_VECTOR ||
            rotationSensor?.type == Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR

    private val rotMatrix = FloatArray(9)
    private val gameRotMatrix = FloatArray(9)
    private var running = false
    private var lastEmitMs = 0L

    @Volatile
    private var magneticDeclinationDeg = 0.0

    @Volatile
    private var expectedEarthFieldUt = 48.0 // Default mid-latitude Earth magnetic field (~48 uT)

    @Volatile
    private var lastMagFieldUt = 48.0

    @Volatile
    private var magneticAccuracy = SensorManager.SENSOR_STATUS_ACCURACY_MEDIUM

    @Volatile
    private var magneticInterference = false

    @Volatile
    private var stationary = false

    // Complementary gyro-mag yaw state
    private var hasFusedAzimuth = false
    private var fusedAzimuthDeg = 0.0
    private var lastDisplayedAzimuthDeg = 0.0
    private var lastGameAzimuthDeg: Double? = null
    private var pendingGyroDeltaDeg = 0.0

    // Smoothed pitch & roll (degrees)
    private var hasPitchRoll = false
    private var smoothedPitchDeg = 0.0
    private var smoothedRollDeg = 0.0

    val isAvailable: Boolean get() = rotationSensor != null

    fun setStationary(isStationary: Boolean) {
        stationary = isStationary
    }

    fun updateLocationForDeclination(lat: Double, lon: Double, altM: Double) {
        if (!usesMagneticNorth || (lat == 0.0 && lon == 0.0)) return
        try {
            val geo = GeomagneticField(
                lat.toFloat(),
                lon.toFloat(),
                altM.toFloat(),
                System.currentTimeMillis()
            )
            magneticDeclinationDeg = geo.declination.toDouble()
            val strengthUt = geo.fieldStrength / 1000.0 // nT -> uT
            if (strengthUt in 20.0..70.0) {
                expectedEarthFieldUt = strengthUt
            }
        } catch (_: Exception) {
        }
    }

    fun start() {
        if (running || rotationSensor == null) return
        lastEmitMs = 0L
        hasFusedAzimuth = false
        hasPitchRoll = false
        lastGameAzimuthDeg = null
        pendingGyroDeltaDeg = 0.0

        running = sensorManager.registerListener(
            this,
            rotationSensor,
            SensorManager.SENSOR_DELAY_GAME
        )
        if (running) {
            if (gameRotationSensor != null && gameRotationSensor != rotationSensor) {
                sensorManager.registerListener(this, gameRotationSensor, SensorManager.SENSOR_DELAY_GAME)
            }
            if (magneticSensor != null) {
                sensorManager.registerListener(this, magneticSensor, SensorManager.SENSOR_DELAY_GAME)
            }
        }
    }

    fun stop() {
        if (!running) return
        sensorManager.unregisterListener(this)
        running = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_MAGNETIC_FIELD -> {
                if (event.values.size >= 3) {
                    val bx = event.values[0].toDouble()
                    val by = event.values[1].toDouble()
                    val bz = event.values[2].toDouble()
                    val magUt = sqrt(bx * bx + by * by + bz * bz)
                    lastMagFieldUt = 0.25 * magUt + 0.75 * lastMagFieldUt
                    // Earth field is stable locally (~25-65 uT); >12 uT anomaly indicates iron/EMI
                    magneticInterference = abs(lastMagFieldUt - expectedEarthFieldUt) > 12.0 ||
                        magneticAccuracy <= SensorManager.SENSOR_STATUS_ACCURACY_LOW
                }
            }

            Sensor.TYPE_GAME_ROTATION_VECTOR -> {
                if (event.sensor == rotationSensor) {
                    handlePrimaryRotationVector(event)
                    return
                }
                SensorManager.getRotationMatrixFromVector(gameRotMatrix, event.values)
                val gameAtt = OrientationMath.computeCameraAttitude(gameRotMatrix, 0.0)
                val prev = lastGameAzimuthDeg
                if (prev != null) {
                    val delta = OrientationMath.shortestAngleDeltaDeg(prev, gameAtt.azimuthDeg)
                    if (abs(delta) < 45.0) {
                        pendingGyroDeltaDeg += delta
                    }
                }
                lastGameAzimuthDeg = gameAtt.azimuthDeg
            }

            Sensor.TYPE_ROTATION_VECTOR,
            Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR -> {
                handlePrimaryRotationVector(event)
            }
        }
    }

    private fun handlePrimaryRotationVector(event: SensorEvent) {
        SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)
        val raw = OrientationMath.computeCameraAttitude(
            rotationMatrix = rotMatrix,
            magneticDeclinationDeg = if (usesMagneticNorth) magneticDeclinationDeg else 0.0,
            magneticAccuracy = magneticAccuracy,
            magneticInterference = magneticInterference
        )

        // Fuse drift-free gyroscope delta with magnetic north anchor
        val gyroDelta = pendingGyroDeltaDeg
        pendingGyroDeltaDeg = 0.0
        val hasGyroAid = lastGameAzimuthDeg != null && gameRotationSensor != rotationSensor

        if (!hasFusedAzimuth) {
            fusedAzimuthDeg = raw.azimuthDeg
            lastDisplayedAzimuthDeg = raw.azimuthDeg
            hasFusedAzimuth = true
        } else if (hasGyroAid) {
            // Propagate via gyro first (immune to rebar/iron spikes and sudden magnetic jumps)
            val gyroPred = OrientationMath.normalizeAzimuth(fusedAzimuthDeg + gyroDelta)
            val magErr = OrientationMath.shortestAngleDeltaDeg(gyroPred, raw.azimuthDeg)
            val absErr = abs(magErr)
            // Adaptive magnetic pull: fast initial convergence, gentle tracking when clean,
            // near-zero pull under magnetic interference so iron cannot yank the needle!
            val alphaMag = when {
                magneticInterference -> 0.0025
                stationary && absErr < 6.0 -> 0.015
                absErr > 35.0 && magneticAccuracy >= SensorManager.SENSOR_STATUS_ACCURACY_MEDIUM -> 0.14
                else -> 0.045
            }
            fusedAzimuthDeg = OrientationMath.normalizeAzimuth(gyroPred + alphaMag * magErr)
        } else {
            val err = OrientationMath.shortestAngleDeltaDeg(fusedAzimuthDeg, raw.azimuthDeg)
            val alpha = when {
                magneticInterference -> 0.03
                abs(err) > 25.0 -> 0.25
                else -> 0.12
            }
            fusedAzimuthDeg = OrientationMath.normalizeAzimuth(fusedAzimuthDeg + alpha * err)
        }

        // Smooth pitch & roll gently (zero lag on hand movement, zero micro-jitter)
        if (!hasPitchRoll) {
            smoothedPitchDeg = raw.pitchDeg
            smoothedRollDeg = raw.rollDeg
            hasPitchRoll = true
        } else {
            val prAlpha = if (stationary) 0.12 else 0.28
            smoothedPitchDeg += prAlpha * (raw.pitchDeg - smoothedPitchDeg)
            val rollDelta = OrientationMath.shortestAngleDeltaDeg(smoothedRollDeg, raw.rollDeg)
            smoothedRollDeg = ((smoothedRollDeg + prAlpha * rollDelta + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
        }

        val now = System.currentTimeMillis()
        if (now - lastEmitMs < 55L) return
        lastEmitMs = now

        // Deadband hysteresis when stationary: prevents +/-0.2 deg digit flicker on a desk
        val displayDelta = abs(OrientationMath.shortestAngleDeltaDeg(lastDisplayedAzimuthDeg, fusedAzimuthDeg))
        val outAzimuth = if (stationary && displayDelta < 0.35) {
            lastDisplayedAzimuthDeg
        } else {
            lastDisplayedAzimuthDeg = fusedAzimuthDeg
            fusedAzimuthDeg
        }

        onAttitude(
            CameraAttitude(
                azimuthDeg = outAzimuth,
                pitchDeg = smoothedPitchDeg,
                rollDeg = smoothedRollDeg,
                directionLabel = OrientationMath.formatDirectionLabel(outAzimuth),
                magneticAccuracy = magneticAccuracy,
                magneticInterference = magneticInterference
            ),
            now
        )
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {
        if (sensor == null) return
        if (sensor.type == Sensor.TYPE_MAGNETIC_FIELD ||
            sensor.type == Sensor.TYPE_ROTATION_VECTOR ||
            sensor.type == Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR
        ) {
            magneticAccuracy = accuracy
            if (accuracy <= SensorManager.SENSOR_STATUS_ACCURACY_LOW) {
                magneticInterference = true
            }
        }
    }
}
