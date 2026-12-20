package com.georelief.survey.domain.fusion

import com.georelief.survey.domain.geo.GeoProjection
import kotlin.math.max
import kotlin.math.sqrt

data class AveragedControlPoint(
    val latitude: Double,
    val longitude: Double,
    val fusedAltM: Double,
    val rawGnssAltM: Double,
    val ellipsoidAltM: Double,
    val geoidOffsetM: Double,
    val sigmaHorizontalM: Double,
    val sigmaVerticalM: Double,
    val sampleCount: Int
)

/**
 * Accumulates multiple GNSS + Fused observations while the surveyor holds stationary
 * over a control point, producing an inverse-variance weighted 3D estimate with error bounds.
 */
class StaticAverager {

    private data class Sample(
        val lat: Double,
        val lon: Double,
        val fusedAltM: Double,
        val rawGnssAltM: Double,
        val ellipsoidAltM: Double,
        val geoidOffsetM: Double,
        val hSigmaM: Double,
        val vSigmaM: Double
    )

    private val samples = mutableListOf<Sample>()

    val count: Int get() = samples.size

    fun clear() {
        samples.clear()
    }

    fun addSample(
        lat: Double,
        lon: Double,
        fusedAltM: Double,
        rawGnssAltM: Double,
        ellipsoidAltM: Double,
        geoidOffsetM: Double,
        hAccuracyM: Float,
        vAccuracyM: Double
    ) {
        val hSig = hAccuracyM.toDouble().coerceIn(0.02, 50.0)
        val vSig = vAccuracyM.coerceIn(0.02, 60.0)
        samples += Sample(
            lat = lat,
            lon = lon,
            fusedAltM = fusedAltM,
            rawGnssAltM = rawGnssAltM,
            ellipsoidAltM = ellipsoidAltM,
            geoidOffsetM = geoidOffsetM,
            hSigmaM = hSig,
            vSigmaM = vSig
        )
    }

    fun computeResult(): AveragedControlPoint? {
        if (samples.isEmpty()) return null

        // Median absolute deviation limits the influence of a false high-confidence fix.
        val accepted = if (samples.size < 5) samples else {
            fun median(values: List<Double>): Double {
                val sorted = values.sorted()
                return (sorted[(sorted.size - 1) / 2] + sorted[sorted.size / 2]) / 2
            }
            val lat = median(samples.map { it.lat })
            val lon = median(samples.map { it.lon })
            val alt = median(samples.map { it.fusedAltM })
            fun horizontal(s: Sample) = GeoProjection.distanceMeters(lat, lon, s.lat, s.lon)
            fun vertical(s: Sample) = kotlin.math.abs(s.fusedAltM - alt)
            val hLimit = max(0.25, 5 * median(samples.map(::horizontal)))
            val vLimit = max(0.25, 5 * median(samples.map(::vertical)))
            samples.filter { horizontal(it) <= hLimit && vertical(it) <= vLimit }
                .takeIf { it.size > samples.size / 2 } ?: samples
        }

        var wHSum = 0.0
        var latWeighted = 0.0
        var lonWeighted = 0.0

        var wVSum = 0.0
        var fusedAltWeighted = 0.0
        var rawAltWeighted = 0.0
        var ellipWeighted = 0.0
        var geoidWeighted = 0.0

        for (s in accepted) {
            val wH = 1.0 / (s.hSigmaM * s.hSigmaM)
            val wV = 1.0 / (s.vSigmaM * s.vSigmaM)
            wHSum += wH
            latWeighted += s.lat * wH
            lonWeighted += s.lon * wH

            wVSum += wV
            fusedAltWeighted += s.fusedAltM * wV
            rawAltWeighted += s.rawGnssAltM * wV
            ellipWeighted += s.ellipsoidAltM * wV
            geoidWeighted += s.geoidOffsetM * wV
        }

        val meanLat = latWeighted / wHSum
        val meanLon = lonWeighted / wHSum
        val meanFusedAlt = fusedAltWeighted / wVSum
        val meanRawAlt = rawAltWeighted / wVSum
        val meanEllipAlt = ellipWeighted / wVSum
        val meanGeoid = geoidWeighted / wVSum

        // Combine formal error propagation with empirical scatter
        val formalSigmaH = sqrt(1.0 / wHSum)
        val formalSigmaV = sqrt(1.0 / wVSum)

        val (empSigmaH, empSigmaV) = if (accepted.size >= 2) {
            var sumSqH = 0.0
            var sumSqV = 0.0
            for (s in accepted) {
                val dH = GeoProjection.distanceMeters(meanLat, meanLon, s.lat, s.lon)
                val dV = s.fusedAltM - meanFusedAlt
                sumSqH += dH * dH
                sumSqV += dV * dV
            }
            val n = accepted.size.toDouble()
            sqrt(sumSqH / (n * (n - 1))) to sqrt(sumSqV / (n * (n - 1)))
        } else {
            0.0 to 0.0
        }

        return AveragedControlPoint(
            latitude = meanLat,
            longitude = meanLon,
            fusedAltM = meanFusedAlt,
            rawGnssAltM = meanRawAlt,
            ellipsoidAltM = meanEllipAlt,
            geoidOffsetM = meanGeoid,
            sigmaHorizontalM = max(formalSigmaH, empSigmaH),
            sigmaVerticalM = max(formalSigmaV, empSigmaV),
            sampleCount = accepted.size
        )
    }
}
