package com.georelief.survey

import com.georelief.survey.data.ExportFormat
import com.georelief.survey.data.SurveyExporter
import java.io.ByteArrayOutputStream
import java.util.zip.ZipInputStream
import org.junit.Assert.*
import org.junit.Test

class ArchiveTest {
    @Test fun roundTrip() {
        val photo = java.io.File.createTempFile("pic", ".jpg")
        try {
            val original = ByteArray(70000) { it.toByte() }
            photo.writeBytes(original)
            val buffer = ByteArrayOutputStream()
            SurveyExporter.writeArchive(buffer, listOf(photo), ExportFormat.entries) { "测区-" + it.ext }
            ZipInputStream(buffer.toByteArray().inputStream()).use { zip ->
                for (format in ExportFormat.entries) {
                    assertEquals("survey." + format.ext, zip.nextEntry.name)
                    assertEquals("测区-" + format.ext, zip.readBytes().decodeToString())
                }
                assertEquals("photos/" + photo.name, zip.nextEntry.name)
                assertArrayEquals(original, zip.readBytes())
                assertNull(zip.nextEntry)
            }
        } finally {
            photo.delete()
        }
    }
}
