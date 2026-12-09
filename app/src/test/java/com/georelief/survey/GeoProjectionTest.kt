package com.georelief.survey

import com.georelief.survey.domain.geo.GeoProjection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class GeoProjectionTest {

    @Test
    fun localEnuRoundTripPreservesCoordinatesWithinMillimeters() {
        val originLat = 30.250000
        val originLon = 120.160000
        val targetLat = 30.251350
        val targetLon = 120.161800

        val (eastM, northM) = GeoProjection.toLocalEnuMeters(targetLat, targetLon, originLat, originLon)
        assertTrue(eastM > 150.0 && eastM < 200.0)
        assertTrue(northM > 140.0 && northM < 160.0)

        val (rtLat, rtLon) = GeoProjection.toLatLon(eastM, northM, originLat, originLon)
        assertEquals(targetLat, rtLat, 1e-8)
        assertEquals(targetLon, rtLon, 1e-8)

        val haversine = GeoProjection.distanceMeters(originLat, originLon, targetLat, targetLon)
        val enuDist = hypot(eastM, northM)
        assertEquals(haversine, enuDist, 0.5)
    }
}
