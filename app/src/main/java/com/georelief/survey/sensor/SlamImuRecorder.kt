package com.georelief.survey.sensor

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/**
 * High-rate (50-100 Hz) zero-lag hardware IMU logger dedicated to KV-SLAM video scans.
 *
 * Records raw hardware-timestamped (`SensorEvent.timestamp` in `elapsedRealtimeNanos` domain,
 * matching Camera2 `onCaptureStarted` frame timestamps to <1 ms):
 * - `g`: `TYPE_GAME_ROTATION_VECTOR` (6-axis gyro+accel quaternion [qx,qy,qz,qw], 100% immune
 *        to indoor steel/rebar magnetometer jumps and zero UI low-pass filter lag!)
 * - `r`: `TYPE_ROTATION_VECTOR` (9-axis true-North quaternion [qx,qy,qz,qw])
 * - `w`: `TYPE_GYROSCOPE` (raw angular velocity [gx,gy,gz] rad/s)
 * - `a`: `TYPE_LINEAR_ACCELERATION` (gravity-free linear acceleration [ax,ay,az] m/s^2)
 */
class SlamImuRecorder(
    context: Context,
    private val outputFile: File
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gameRotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
    private val rotSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
    private val gyroSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val linAccSensor: Sensor? = sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)

    private var handlerThread: HandlerThread? = null
    private var writer: BufferedWriter? = null
    private val writeLock = Any()
    private val count = AtomicInteger(0)

    @Volatile
    private var active = false

    val sampleCount: Int get() = count.get()

    fun start() {
        if (active) return
        outputFile.parentFile?.mkdirs()
        synchronized(writeLock) {
            writer = BufferedWriter(
                OutputStreamWriter(FileOutputStream(outputFile, false), Charsets.UTF_8),
                32 * 1024
            )
        }
        count.set(0)
        val thread = HandlerThread("GeoReliefSlamImu").apply { start() }
        handlerThread = thread
        val handler = Handler(thread.looper)
        active = true

        // 100 Hz (10,000 us) for drift-free 6-axis Game Rotation Vector & Gyroscope
        gameRotSensor?.let {
            sensorManager.registerListener(this, it, 10_000, handler)
        }
        gyroSensor?.let {
            sensorManager.registerListener(this, it, 10_000, handler)
        }
        // 50 Hz (20,000 us) for 9-axis North anchor & linear acceleration
        rotSensor?.let {
            sensorManager.registerListener(this, it, 20_000, handler)
        }
        linAccSensor?.let {
            sensorManager.registerListener(this, it, 20_000, handler)
        }
    }

    fun stop(): Int {
        if (!active) return count.get()
        active = false
        runCatching { sensorManager.unregisterListener(this) }
        val thread = handlerThread
        handlerThread = null
        thread?.quitSafely()
        runCatching { thread?.join(400L) }
        synchronized(writeLock) {
            runCatching { writer?.flush() }
            runCatching { writer?.close() }
            writer = null
        }
        return count.get()
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (!active) return
        val kind: String
        val vals: String
        when (event.sensor.type) {
            Sensor.TYPE_GAME_ROTATION_VECTOR -> {
                val q = FloatArray(4)
                SensorManager.getQuaternionFromVector(q, event.values)
                // Android getQuaternionFromVector returns [w, x, y, z]; store standard [x, y, z, w]
                kind = "g"
                vals = String.format(Locale.US, "[%.6f,%.6f,%.6f,%.6f]", q[1], q[2], q[3], q[0])
            }
            Sensor.TYPE_ROTATION_VECTOR -> {
                val q = FloatArray(4)
                SensorManager.getQuaternionFromVector(q, event.values)
                kind = "r"
                vals = String.format(Locale.US, "[%.6f,%.6f,%.6f,%.6f]", q[1], q[2], q[3], q[0])
            }
            Sensor.TYPE_GYROSCOPE -> {
                if (event.values.size < 3) return
                kind = "w"
                vals = String.format(Locale.US, "[%.5f,%.5f,%.5f]", event.values[0], event.values[1], event.values[2])
            }
            Sensor.TYPE_LINEAR_ACCELERATION -> {
                if (event.values.size < 3) return
                kind = "a"
                vals = String.format(Locale.US, "[%.4f,%.4f,%.4f]", event.values[0], event.values[1], event.values[2])
            }
            else -> return
        }

        val line = "{\"t_mono_ns\":${event.timestamp},\"k\":\"$kind\",\"v\":$vals}"
        synchronized(writeLock) {
            val w = writer ?: return
            runCatching {
                w.write(line)
                w.newLine()
                val n = count.incrementAndGet()
                if (n % 200 == 0) w.flush()
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
