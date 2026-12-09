package com.georelief.survey.data

import com.georelief.survey.domain.fusion.ElevationKalmanFilter
import com.georelief.survey.domain.geo.GeoProjection
import com.georelief.survey.domain.model.FixQuality
import com.georelief.survey.domain.model.SurveyPoint
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.random.Random

/**
 * Generates a realistic synthetic mountain-ridge / valley-basin survey walk dataset
 * (clearly tagged as simulated) so users can inspect 2D contour generation, 3D OpenGL terrain,
 * elevation profiles, and GIS exports even indoors without walking outdoors.
 */
object DemoSurveyGenerator {

    fun generateSimulatedHillSurvey(
        sessionId: Long,
        originLat: Double = 30.250000,
        originLon: Double = 120.160000,
        baseElevM: Double = 124.0
    ): List<SurveyPoint> {
        val rng = Random(20261210)
        val filter = ElevationKalmanFilter()
        val points = mutableListOf<SurveyPoint>()
        val startTs = System.currentTimeMillis() - 180_000L

        // Serpentine field survey grid over ~90m x 75m terrain containing a ridge peak & saddle depression
        val waypoints = mutableListOf<Pair<Double, Double>>()
        val lanes = 7
        for (lane in 0 until lanes) {
            val north = -35.0 + lane * 11.5
            val steps = 16
            for (s in 0..steps) {
                val frac = s.toDouble() / steps
                val east = if (lane % 2 == 0) -42.0 + frac * 84.0 else 42.0 - frac * 84.0
                waypoints += east to north
            }
        }

        fun trueTerrainHeight(e: Double, n: Double): Double {
            val peak1 = 14.5 * exp(-((e - 12.0) * (e - 12.0) / 480.0 + (n - 8.0) * (n - 8.0) / 420.0))
            val ridge = 7.2 * exp(-((e + 18.0) * (e + 18.0) / 360.0 + (n + 10.0) * (n + 10.0) / 600.0))
            val valley = -4.5 * exp(-((e - 2.0) * (e - 2.0) / 260.0 + (n + 18.0) * (n + 18.0) / 220.0))
            val microTerrace = 0.6 * sin(e * 0.12) * cos(n * 0.14)
            return baseElevM + peak1 + ridge + valley + microTerrace
        }

        val geoidOffset = 18.42
        val basePressure = 1002.5

        waypoints.forEachIndexed { idx, (east, north) ->
            val ts = startTs + idx * 1400L
            val trueZ = trueTerrainHeight(east, north)

            // Raw GNSS has realistic ±3.2m vertical noise + occasional spike,
            // while barometric sensor tracks relative Δh within ±0.08m
            val gnssNoise = rng.nextGaussian() * 2.6 + if (idx % 19 == 0) 4.8 else 0.0
            val rawGnssAlt = trueZ + gnssNoise
            val baroDrift = 1.8 + 0.002 * idx
            val baroAlt = trueZ + baroDrift + rng.nextGaussian() * 0.06
            val pressureHpa = basePressure - (baroAlt - baseElevM) * 0.118

            filter.updateBarometer(baroAlt, ts - 150L)
            filter.updateGnss(
                gnssMslAltM = rawGnssAlt,
                verticalAccuracyM = 4.2f,
                hdop = 1.15,
                satellitesUsed = 22,
                avgCn0DbHz = 36.5,
                fixQuality = FixQuality.SIMULATED,
                timestampMs = ts
            )

            val (lat, lon) = GeoProjection.toLatLon(east, north, originLat, originLon)
            val isControl = idx == 0 || idx == 24 || idx == 56 || idx == 88 || idx == waypoints.lastIndex

            points += SurveyPoint(
                sessionId = sessionId,
                timestampMs = ts,
                latitude = lat,
                longitude = lon,
                eastM = east,
                northM = north,
                fusedAltM = filter.elevationM,
                rawGnssAltM = rawGnssAlt,
                ellipsoidAltM = rawGnssAlt + geoidOffset,
                geoidOffsetM = geoidOffset,
                baroAltM = baroAlt,
                pressureHpa = pressureHpa,
                hAccuracyM = if (isControl) 0.85f else 1.65f,
                vAccuracyM = if (isControl) 0.45f else 1.25f,
                hdop = 1.15,
                satellitesUsed = 22,
                avgCn0 = 36.5,
                fixQuality = FixQuality.SIMULATED,
                isControlPoint = isControl,
                note = if (isControl) "模拟控制点 #${points.count { it.isControlPoint } + 1}" else ""
            )
        }
        return points
    }

    private fun Random.nextGaussian(): Double {
        val u1 = nextDouble().coerceAtLeast(1e-7)
        val u2 = nextDouble()
        return kotlin.math.sqrt(-2.0 * kotlin.math.ln(u1)) * cos(2.0 * kotlin.math.PI * u2)
    }
}
