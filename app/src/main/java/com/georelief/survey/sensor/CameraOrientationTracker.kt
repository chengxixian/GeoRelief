package com.georelief.survey.sensor

import android.content.Context
import android.hardware.GeomagneticField
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import com.georelief.survey.domain.fusion.CameraAttitude
import com.georelief.survey.domain.fusion.OrientationMath

/**
 * Tracks real-time 3D camera optical axis attitude (true-north azimuth + pitch + roll)
 * using Android's fused rotation vector sensor.
 */
class CameraOrientationTracker(
    context: Context,
    private val onAttitude: (attitude: CameraAttitude, timestampMs: Long) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotationSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)

    private val usesMagneticNorth: Boolean =
        rotationSensor?.type == Sensor.TYPE_ROTATION_VECTOR

    private val rotationMatrix = FloatArray(9)
    private var running = false
    private var lastEmitMs = 0L

    @Volatile
    private var magneticDeclinationDeg = 0.0

    val isAvailable: Boolean get() = rotationSensor != null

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
        } catch (_: Exception) {
        }
    }

    fun start() {
        if (running || rotationSensor == null) return
        lastEmitMs = 0L
        running = sensorManager.registerListener(
            this,
            rotationSensor,
            SensorManager.SENSOR_DELAY_UI
        )
    }

    fun stop() {
        if (!running) return
        sensorManager.unregisterListener(this)
        running = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR &&
            event.sensor.type != Sensor.TYPE_GAME_ROTATION_VECTOR
        ) {
            return
        }
        val now = System.currentTimeMillis()
        if (now - lastEmitMs < 55L) return
        lastEmitMs = now

        SensorManager.getRotationMatrixFromVector(rotationMatrix, event.values)
        val attitude = OrientationMath.computeCameraAttitude(
            rotationMatrix = rotationMatrix,
            magneticDeclinationDeg = if (usesMagneticNorth) magneticDeclinationDeg else 0.0
        )
        onAttitude(attitude, now)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
