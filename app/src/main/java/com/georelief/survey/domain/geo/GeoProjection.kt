package com.georelief.survey.domain.geo

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * WGS84 local tangent plane (ENU: East, North, Up in meters) projection
 * anchored at a survey session's origin latitude/longitude.
 */
object GeoProjection {

    private const val WGS84_A = 6378137.0
    private const val WGS84_F = 1.0 / 298.257223563
    private val WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F

    private fun degToRad(deg: Double): Double = deg * PI / 180.0
    private fun radToDeg(rad: Double): Double = rad * 180.0 / PI

    /**
     * Meridian (R_M) and Prime Vertical (R_N) radii of curvature at [latDeg].
     */
    fun radiiAt(latDeg: Double): Pair<Double, Double> {
        val latRad = degToRad(latDeg)
        val sinLat = sin(latRad)
        val denom = 1.0 - WGS84_E2 * sinLat * sinLat
        val rn = WGS84_A / sqrt(denom)
        val rm = WGS84_A * (1.0 - WGS84_E2) / denom.pow(1.5)
        return rm to rn
    }

    /**
     * Projects ([latDeg], [lonDeg]) to local metric East/North (meters) relative to ([originLat], [originLon]).
     */
    fun toLocalEnuMeters(
        latDeg: Double,
        lonDeg: Double,
        originLat: Double,
        originLon: Double
    ): Pair<Double, Double> {
        val (rm, rn) = radiiAt(originLat)
        val dLat = degToRad(latDeg - originLat)
        val dLon = degToRad(lonDeg - originLon)
        val cosLat = cos(degToRad(originLat))
        val northM = dLat * rm
        val eastM = dLon * rn * cosLat
        return eastM to northM
    }

    /**
     * Inverse projection from local metric (eastM, northM) back to (latDeg, lonDeg).
     */
    fun toLatLon(
        eastM: Double,
        northM: Double,
        originLat: Double,
        originLon: Double
    ): Pair<Double, Double> {
        val (rm, rn) = radiiAt(originLat)
        val cosLat = cos(degToRad(originLat)).coerceAtLeast(1e-6)
        val latDeg = originLat + radToDeg(northM / rm)
        val lonDeg = originLon + radToDeg(eastM / (rn * cosLat))
        return latDeg to lonDeg
    }

    /**
     * Geodesic Haversine distance in meters between two WGS84 coordinates.
     */
    fun distanceMeters(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val r = 6371000.0
        val phi1 = degToRad(lat1)
        val phi2 = degToRad(lat2)
        val dPhi = degToRad(lat2 - lat1)
        val dLambda = degToRad(lon2 - lon1)
        val a = sin(dPhi / 2).pow(2) + cos(phi1) * cos(phi2) * sin(dLambda / 2).pow(2)
        val c = 2.0 * atan2(sqrt(a), sqrt((1.0 - a).coerceAtLeast(0.0)))
        return r * c
    }
}
