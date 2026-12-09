package com.georelief.survey.sensor

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager

/**
 * High-rate barometric pressure reader with wind-gust exponential damping.
 */
class BarometerManager(
    context: Context,
    private val onReading: (pressureHpa: Double, baroAltM: Double, timestampMs: Long) -> Unit
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val pressureSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_PRESSURE)

    private var smoothedHpa: Double? = null
    private var running = false

    val isAvailable: Boolean get() = pressureSensor != null

    fun start() {
        if (running || pressureSensor == null) return
        smoothedHpa = null
        running = sensorManager.registerListener(
            this,
            pressureSensor,
            SensorManager.SENSOR_DELAY_UI
        )
    }

    fun stop() {
        if (!running) return
        sensorManager.unregisterListener(this)
        running = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_PRESSURE || event.values.isEmpty()) return
        val rawHpa = event.values[0].toDouble()
        if (rawHpa !in 250.0..1150.0) return

        val prev = smoothedHpa
        val filtered = if (prev == null) rawHpa else prev + 0.25 * (rawHpa - prev)
        smoothedHpa = filtered

        val baroAlt = SensorManager.getAltitude(
            SensorManager.PRESSURE_STANDARD_ATMOSPHERE,
            filtered.toFloat()
        ).toDouble()

        onReading(filtered, baroAlt, System.currentTimeMillis())
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
