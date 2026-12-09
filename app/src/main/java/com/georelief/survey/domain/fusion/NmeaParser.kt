package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.model.FixQuality

data class NmeaGgaData(
    val fixQuality: FixQuality,
    val satellitesUsed: Int,
    val hdop: Double?,
    val mslAltitudeM: Double?,
    val geoidSeparationM: Double?,
    val timestampMs: Long
)

data class NmeaGstData(
    val rmsResidualM: Double?,
    val latStdM: Double?,
    val lonStdM: Double?,
    val altStdM: Double?,
    val timestampMs: Long
)

/**
 * Lightweight NMEA 0183 parser focused on precision elevation & quality sentences:
 * - GGA ($GPGGA / $GNGGA / $GBGGA): Fix Quality (Single/DGPS/RTK Fixed/RTK Float), HDOP, MSL Alt, Geoid Separation
 * - GST ($GPGST / $GNGST): Pseudorange RMS error and 1-sigma lat/lon/alt standard deviations
 */
object NmeaParser {

    fun verifyChecksum(sentence: String): Boolean {
        val trimmed = sentence.trim()
        if (!trimmed.startsWith("$")) return false
        val starIdx = trimmed.indexOf('*')
        if (starIdx < 0 || starIdx + 3 > trimmed.length) return true // some devices omit checksum
        val body = trimmed.substring(1, starIdx)
        val expected = trimmed.substring(starIdx + 1, starIdx + 3).toIntOrNull(16) ?: return false
        var calc = 0
        for (ch in body) {
            calc = calc xor ch.code
        }
        return calc == expected
    }

    fun parseGga(sentence: String, timestampMs: Long = System.currentTimeMillis()): NmeaGgaData? {
        if (!verifyChecksum(sentence)) return null
        val clean = sentence.trim().substringBefore('*')
        val fields = clean.split(',')
        if (fields.size < 13) return null
        val header = fields[0]
        if (!header.endsWith("GGA")) return null

        val qualityCode = fields[6].toIntOrNull() ?: 0
        val fixQuality = FixQuality.fromNmeaCode(qualityCode)
        val sats = fields[7].toIntOrNull() ?: 0
        val hdop = fields[8].toDoubleOrNull()
        val mslAlt = if (fields[10].equals("M", ignoreCase = true) || fields[10].isEmpty()) {
            fields[9].toDoubleOrNull()
        } else null
        val geoidSep = if (fields.size >= 13 && (fields[12].equals("M", ignoreCase = true) || fields[12].isEmpty())) {
            fields[11].toDoubleOrNull()
        } else null

        return NmeaGgaData(
            fixQuality = fixQuality,
            satellitesUsed = sats,
            hdop = hdop,
            mslAltitudeM = mslAlt,
            geoidSeparationM = geoidSep,
            timestampMs = timestampMs
        )
    }

    fun parseGst(sentence: String, timestampMs: Long = System.currentTimeMillis()): NmeaGstData? {
        if (!verifyChecksum(sentence)) return null
        val clean = sentence.trim().substringBefore('*')
        val fields = clean.split(',')
        if (fields.size < 9) return null
        val header = fields[0]
        if (!header.endsWith("GST")) return null

        return NmeaGstData(
            rmsResidualM = fields[2].toDoubleOrNull(),
            latStdM = fields[6].toDoubleOrNull(),
            lonStdM = fields[7].toDoubleOrNull(),
            altStdM = fields[8].toDoubleOrNull(),
            timestampMs = timestampMs
        )
    }
}
