package com.georelief.survey

import com.georelief.survey.domain.fusion.StaticAverager
import org.junit.Assert.assertEquals
import org.junit.Test

class StaticAverageTest {
    @Test fun rejectsOverconfidentJump() {
        val avg = StaticAverager()
        for (i in -2..2) {
            avg.addSample(30.0 + i * 1e-6, 110.0, 100.0 + i * .1, 100.0, 110.0, 10.0, 2f, 3.0)
        }
        assertEquals(5, avg.computeResult()!!.sampleCount)
        avg.addSample(30.001, 110.0, 150.0, 150.0, 160.0, 10.0, .02f, .02)
        val result = avg.computeResult()!!
        assertEquals(5, result.sampleCount)
        assertEquals(100.0, result.fusedAltM, 1e-8)
        assertEquals(30.0, result.latitude, 1e-8)
    }
}
