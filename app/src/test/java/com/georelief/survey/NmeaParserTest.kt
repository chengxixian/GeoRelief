package com.georelief.survey

import com.georelief.survey.domain.fusion.NmeaParser
import com.georelief.survey.domain.model.FixQuality
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test

class NmeaParserTest {

    @Test
    fun parsesGnggaWithRtkFixedAndGeoidSeparation() {
        val body = "GNGGA,064036.289,3015.0000,N,12009.6000,E,4,22,0.72,124.35,M,18.42,M,,"
        val checksum = body.fold(0) { acc, ch -> acc xor ch.code }
        val sentence = "$$body*%02X".format(checksum)

        val gga = NmeaParser.parseGga(sentence)
        assertNotNull(gga)
        assertEquals(FixQuality.RTK_FIXED, gga!!.fixQuality)
        assertEquals(22, gga.satellitesUsed)
        assertEquals(0.72, gga.hdop!!, 1e-4)
        assertEquals(124.35, gga.mslAltitudeM!!, 1e-4)
        assertEquals(18.42, gga.geoidSeparationM!!, 1e-4)
    }

    @Test
    fun rejectsCorruptedChecksum() {
        val bad = "\$GNGGA,064036.289,3015.0000,N,12009.6000,E,1,12,1.0,100.0,M,15.0,M,,*FF"
        assertNull(NmeaParser.parseGga(bad))
    }

    @Test
    fun parsesGpgstStandardDeviations() {
        val body = "GNGST,064036.28,1.25,,,,0.35,0.42,0.68"
        val checksum = body.fold(0) { acc, ch -> acc xor ch.code }
        val sentence = "$$body*%02X".format(checksum)

        val gst = NmeaParser.parseGst(sentence)
        assertNotNull(gst)
        assertEquals(1.25, gst!!.rmsResidualM!!, 1e-4)
        assertEquals(0.35, gst.latStdM!!, 1e-4)
        assertEquals(0.42, gst.lonStdM!!, 1e-4)
        assertEquals(0.68, gst.altStdM!!, 1e-4)
    }
}
