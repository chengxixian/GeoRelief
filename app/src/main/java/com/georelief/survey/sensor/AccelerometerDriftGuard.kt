package com.georelief.survey.sensor

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/**
 * Accelerometer-based stationary detector (ZUPT anti-drift guard).
 *
 * IMPORTANT: Accelerometer readings are STRICTLY used to detect whether the device
 * is stationary so the elevation filter can prevent drift. They are NEVER integrated
 * or used to compute altitude values.
 */
class AccelerometerDriftGuard(
    context: Context,
    private val onStationaryChanged: (isStationary: Boolean) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val linearAccelSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val rawAccelSensor: Sensor? =
        if (linearAccelSensor == null) sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) else null

    private val activeSensor: Sensor? = linearAccelSensor ?: rawAccelSensor
    private val usingRawAccel: Boolean = linearAccelSensor == null && rawAccelSensor != null

    private val windowSize = 16
    private val magSqWindow = DoubleArray(windowSize)
    private var windowIndex = 0
    private var windowCount = 0

    // Low-pass gravity estimator only used when falling back to TYPE_ACCELEROMETER
    private val gravity = DoubleArray(3)
    private var gravityInitialized = false

    private var quietSinceMs = 0L
    private var stationary = false
    private var running = false

    val isAvailable: Boolean get() = activeSensor != null
    val isStationary: Boolean get() = stationary

    fun start() {
        if (running || activeSensor == null) return
        windowIndex = 0
        windowCount = 0
        gravityInitialized = false
        quietSinceMs = 0L
        stationary = false
        running = sensorManager.registerListener(
            this,
            activeSensor,
            SensorManager.SENSOR_DELAY_UI
        )
    }

    fun stop() {
        if (!running) return
        sensorManager.unregisterListener(this)
        running = false
        if (stationary) {
            stationary = false
            onStationaryChanged(false)
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.values.size < 3) return
        val ax: Double
        val ay: Double
        val az: Double

        if (usingRawAccel) {
            val rx = event.values[0].toDouble()
            val ry = event.values[1].toDouble()
            val rz = event.values[2].toDouble()
            if (!gravityInitialized) {
                gravity[0] = rx
                gravity[1] = ry
                gravity[2] = rz
                gravityInitialized = true
            } else {
                val alpha = 0.85
                gravity[0] = alpha * gravity[0] + (1.0 - alpha) * rx
                gravity[1] = alpha * gravity[1] + (1.0 - alpha) * ry
                gravity[2] = alpha * gravity[2] + (1.0 - alpha) * rz
            }
            ax = rx - gravity[0]
            ay = ry - gravity[1]
            az = rz - gravity[2]
        } else {
            ax = event.values[0].toDouble()
            ay = event.values[1].toDouble()
            az = event.values[2].toDouble()
        }

        val magSq = ax * ax + ay * ay + az * az
        magSqWindow[windowIndex] = magSq
        windowIndex = (windowIndex + 1) % windowSize
        if (windowCount < windowSize) windowCount++
        if (windowCount < 6) return

        var sumSq = 0.0
        for (i in 0 until windowCount) {
            sumSq += magSqWindow[i]
        }
        val rms = sqrt(sumSq / windowCount)
        val now = System.currentTimeMillis()

        if (rms < STATIONARY_ENTER_RMS) {
            if (quietSinceMs == 0L) {
                quietSinceMs = now
            } else if (!stationary && now - quietSinceMs >= STATIONARY_HOLD_MS) {
                stationary = true
                onStationaryChanged(true)
            }
        } else if (rms > STATIONARY_EXIT_RMS) {
            quietSinceMs = 0L
            if (stationary) {
                stationary = false
                onStationaryChanged(false)
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    companion object {
        private const val STATIONARY_ENTER_RMS = 0.22 // m/s^2
        private const val STATIONARY_EXIT_RMS = 0.40  // m/s^2 (hysteresis)
        private const val STATIONARY_HOLD_MS = 1000L
    }
}
