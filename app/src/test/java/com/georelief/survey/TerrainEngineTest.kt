package com.georelief.survey

import com.georelief.survey.data.DemoSurveyGenerator
import com.georelief.survey.data.ExportFormat
import com.georelief.survey.data.SurveyExporter
import com.georelief.survey.domain.model.SurveySession
import com.georelief.survey.domain.terrain.TerrainEngine
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TerrainEngineTest {

    @Test
    fun buildsDemContoursAndExportsAllFormatsFromSimulatedSurvey() {
        val pts = DemoSurveyGenerator.generateSimulatedHillSurvey(sessionId = 1L)
        assertTrue(pts.size > 100)

        val terrain = TerrainEngine.buildTerrainModel(
            points = pts,
            originLat = 30.250000,
            originLon = 120.160000,
            requestedCellSizeM = 2.0,
            requestedContourIntervalM = 1.0
        )
        assertNotNull(terrain)
        terrain!!
        assertTrue(terrain.cols >= 14 && terrain.rows >= 14)
        assertTrue(terrain.contours.isNotEmpty())
        assertTrue(terrain.stats.elevSpanM > 10.0)
        assertTrue(terrain.stats.coveredAreaM2 > 1000.0)

        val session = SurveySession(
            id = 1L,
            name = "TestHill",
            createdAtMs = 1000L,
            updatedAtMs = 2000L,
            originLat = 30.250000,
            originLon = 120.160000,
            isSimulated = true
        )

        val csv = SurveyExporter.exportContent(ExportFormat.CSV, session, pts, terrain)
        assertTrue(csv.contains("fused_msl_alt_m"))

        val asc = SurveyExporter.exportContent(ExportFormat.ESRI_ASC, session, pts, terrain)
        assertTrue(asc.contains("ncols") && asc.contains("NODATA_value"))

        val obj = SurveyExporter.exportContent(ExportFormat.OBJ_3D, session, pts, terrain)
        assertTrue(obj.contains("v ") && obj.contains("f "))

        val xyz = SurveyExporter.exportContent(ExportFormat.XYZ, session, pts, terrain)
        assertTrue(xyz.lines().size > pts.size)
    }
}
