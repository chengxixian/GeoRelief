package com.georelief.survey

import com.georelief.survey.domain.model.FixQuality
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurveyPoint
import com.georelief.survey.domain.terrain.SurfaceBuildResult
import com.georelief.survey.domain.terrain.SurfacePatchEngine
import com.georelief.survey.domain.terrain.TerrainEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SurfacePatchEngineTest {

    private fun makePoint(id: Long, east: Double, north: Double, alt: Double): SurveyPoint =
        SurveyPoint(
            id = id,
            sessionId = 1L,
            timestampMs = 1000L * id,
            latitude = 30.25,
            longitude = 120.16,
            eastM = east,
            northM = north,
            fusedAltM = alt,
            rawGnssAltM = alt,
            ellipsoidAltM = alt,
            geoidOffsetM = 0.0,
            hAccuracyM = 1.0f,
            vAccuracyM = 0.5f,
            fixQuality = FixQuality.GNSS_SINGLE
        )

    @Test
    fun buildsFlatGroundPlaneFromThreeOrMorePointsAndAppliesToDem() {
        val pts = listOf(
            makePoint(1, 0.0, 0.0, 100.0),
            makePoint(2, 20.0, 0.0, 100.2),
            makePoint(3, 20.0, 20.0, 99.8),
            makePoint(4, 0.0, 20.0, 100.0)
        )

        val result = SurfacePatchEngine.createSurfacePatch(1L, SurfacePatchType.FLAT, pts, "平地 #1")
        assertTrue(result is SurfaceBuildResult.Success)
        val patch = (result as SurfaceBuildResult.Success).patch
        assertEquals(100.0, patch.planeC, 1e-4)
        assertEquals(0.0, patch.slopeDeg, 1e-6)
        assertEquals(400.0, patch.areaM2, 1e-3)

        val terrain = TerrainEngine.buildTerrainModel(
            points = pts,
            originLat = 30.25,
            originLon = 120.16,
            requestedCellSizeM = 2.0,
            requestedContourIntervalM = 0.5,
            surfacePatches = listOf(patch)
        )
        assertNotNull(terrain)
        terrain!!
        assertEquals(1, terrain.surfacePatches.size)

        // Verify interior DEM cells inside the flat polygon have exact elevation 100.0m
        var interiorChecked = 0
        for (r in 0 until terrain.rows) {
            val gy = terrain.minNorthM + r * terrain.cellSizeM
            for (c in 0 until terrain.cols) {
                val gx = terrain.minEastM + c * terrain.cellSizeM
                if (gx in 2.0..18.0 && gy in 2.0..18.0) {
                    assertEquals(100.0, terrain.elevAt(r, c), 1e-6)
                    interiorChecked++
                }
            }
        }
        assertTrue(interiorChecked > 10)
    }

    @Test
    fun buildsExactSlopedPlaneAndRejectsCollinearPoints() {
        // Plane z = 0.25 * E + 0.0 * N + 50.0 => slope = atan(0.25) ≈ 14.036 deg
        val pts = listOf(
            makePoint(1, 0.0, 0.0, 50.0),
            makePoint(2, 20.0, 0.0, 55.0),
            makePoint(3, 20.0, 20.0, 55.0),
            makePoint(4, 0.0, 20.0, 50.0)
        )
        val result = SurfacePatchEngine.createSurfacePatch(1L, SurfacePatchType.SLOPE, pts, "坡面 #1")
        assertTrue(result is SurfaceBuildResult.Success)
        val patch = (result as SurfaceBuildResult.Success).patch
        assertEquals(0.25, patch.planeA, 1e-6)
        assertEquals(0.0, patch.planeB, 1e-6)
        assertEquals(50.0, patch.planeC, 1e-6)
        assertEquals(14.0362, patch.slopeDeg, 0.01)
        assertEquals(0.0, patch.rmseM, 1e-6)

        // Collinear points should fail gracefully
        val collinear = listOf(
            makePoint(1, 0.0, 0.0, 50.0),
            makePoint(2, 10.0, 10.0, 52.0),
            makePoint(3, 20.0, 20.0, 54.0)
        )
        val fail = SurfacePatchEngine.createSurfacePatch(1L, SurfacePatchType.SLOPE, collinear, "坡面 #2")
        assertTrue(fail is SurfaceBuildResult.Failure)
    }
}
