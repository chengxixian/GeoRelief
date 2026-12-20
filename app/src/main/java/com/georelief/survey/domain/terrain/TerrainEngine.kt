package com.georelief.survey.domain.terrain

import androidx.compose.runtime.Immutable
import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurveyPoint
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

@Immutable
data class Point2D(val x: Double, val y: Double)

@Immutable
data class ContourLine(
    val elevationM: Double,
    val isIndex: Boolean,
    val vertices: List<Point2D>
)

@Immutable
data class TerrainStats(
    val pointCount: Int,
    val controlPointCount: Int,
    val trackLengthM: Double,
    val boundingAreaM2: Double,
    val coveredAreaM2: Double,
    val minElevM: Double,
    val maxElevM: Double,
    val elevSpanM: Double,
    val totalClimbM: Double,
    val totalDescentM: Double,
    val avgSlopeDeg: Double,
    val maxSlopeDeg: Double,
    val effectiveContourIntervalM: Double
)

/**
 * Regular Digital Elevation Model (DEM) + extracted contours + terrain analytics
 * generated from scattered 3D GNSS + Barometer survey points and optional flat/slope surface patches.
 */
@Immutable
data class TerrainModel(
    val originLat: Double,
    val originLon: Double,
    val minEastM: Double,
    val minNorthM: Double,
    val cellSizeM: Double,
    val cols: Int,
    val rows: Int,
    /** Row-major [row * cols + col], where row 0 is minNorthM (South) and row (rows-1) is North */
    val elevations: DoubleArray,
    val validMask: BooleanArray,
    val slopesDeg: FloatArray,
    val minElevM: Double,
    val maxElevM: Double,
    val contours: List<ContourLine>,
    val stats: TerrainStats,
    val surfacePatches: List<SurfacePatch> = emptyList()
) {
    val widthM: Double get() = (cols - 1) * cellSizeM
    val heightM: Double get() = (rows - 1) * cellSizeM

    fun elevAt(row: Int, col: Int): Double = elevations[row * cols + col]
    fun isValid(row: Int, col: Int): Boolean = validMask[row * cols + col]
    fun slopeAt(row: Int, col: Int): Float = slopesDeg[row * cols + col]

    override fun equals(other: Any?): Boolean = this === other
    override fun hashCode(): Int = System.identityHashCode(this)
}

object TerrainEngine {

    fun buildTerrainModel(
        points: List<SurveyPoint>,
        originLat: Double,
        originLon: Double,
        requestedCellSizeM: Double = 2.0,
        requestedContourIntervalM: Double = 0.5,
        surfacePatches: List<SurfacePatch> = emptyList()
    ): TerrainModel? {
        if (points.isEmpty() && surfacePatches.isEmpty()) return null

        var minE = Double.POSITIVE_INFINITY
        var maxE = Double.NEGATIVE_INFINITY
        var minN = Double.POSITIVE_INFINITY
        var maxN = Double.NEGATIVE_INFINITY
        var minZ = Double.POSITIVE_INFINITY
        var maxZ = Double.NEGATIVE_INFINITY

        for (p in points) {
            if (p.eastM < minE) minE = p.eastM
            if (p.eastM > maxE) maxE = p.eastM
            if (p.northM < minN) minN = p.northM
            if (p.northM > maxN) maxN = p.northM
            if (p.fusedAltM < minZ) minZ = p.fusedAltM
            if (p.fusedAltM > maxZ) maxZ = p.fusedAltM
        }

        for (patch in surfacePatches) {
            for (v in patch.polygonVertices) {
                if (v.eastM < minE) minE = v.eastM
                if (v.eastM > maxE) maxE = v.eastM
                if (v.northM < minN) minN = v.northM
                if (v.northM > maxN) maxN = v.northM
                val z = patch.evaluateElevation(v.eastM, v.northM)
                if (z < minZ) minZ = z
                if (z > maxZ) maxZ = z
            }
        }

        // Pad bounds by 10% (min 3m) so outer track edges sit comfortably inside grid
        val spanE = max(6.0, maxE - minE)
        val spanN = max(6.0, maxN - minN)
        val padE = max(3.0, spanE * 0.10)
        val padN = max(3.0, spanN * 0.10)

        val gridMinE = minE - padE
        val gridMaxE = maxE + padE
        val gridMinN = minN - padN
        val gridMaxN = maxN + padN

        val totalW = gridMaxE - gridMinE
        val totalH = gridMaxN - gridMinN
        val maxSpan = max(totalW, totalH)

        // Adaptive grid sizing: fine resolution for small plots, capped at 68x68 for mobile responsiveness
        val minCellForCap = maxSpan / 66.0
        val maxCellForDetail = maxSpan / 22.0
        val cellSize = requestedCellSizeM
            .coerceAtLeast(minCellForCap)
            .coerceAtMost(max(0.5, maxCellForDetail))
            .coerceAtLeast(0.4)

        val cols = (ceil(totalW / cellSize).toInt() + 1).coerceIn(14, 70)
        val rows = (ceil(totalH / cellSize).toInt() + 1).coerceIn(14, 70)

        val elevations = DoubleArray(rows * cols)
        val validMask = BooleanArray(rows * cols)

        // Precompute point reliability weights
        val reliability = DoubleArray(points.size) { idx ->
            val pt = points[idx]
            val sigma = pt.vAccuracyM.toDouble().coerceIn(0.2, 20.0)
            val base = 1.0 / (sigma * sigma)
            if (pt.isControlPoint) base * 2.0 else base
        }

        val smoothingSq = (1.25 * cellSize) * (1.25 * cellSize)
        val coverageRadius = max(cellSize * 4.5, min(28.0, hypot(spanE, spanN) * 0.30))
        val coverageRadiusSq = coverageRadius * coverageRadius

        var gridMinZ = Double.POSITIVE_INFINITY
        var gridMaxZ = Double.NEGATIVE_INFINITY
        var validCellCount = 0

        for (r in 0 until rows) {
            val gy = gridMinN + r * cellSize
            for (c in 0 until cols) {
                val gx = gridMinE + c * cellSize

                // Check if this grid cell falls inside a user-defined flat or sloped surface patch.
                // Later patches take precedence when overlapping.
                var matchedPatch: SurfacePatch? = null
                if (surfacePatches.isNotEmpty()) {
                    for (idxPatch in surfacePatches.indices.reversed()) {
                        val patch = surfacePatches[idxPatch]
                        if (SurfacePatchEngine.pointInPolygon(gx, gy, patch.polygonVertices)) {
                            matchedPatch = patch
                            break
                        }
                    }
                }

                val z: Double
                val isCovered: Boolean
                if (matchedPatch != null) {
                    z = matchedPatch.evaluateElevation(gx, gy)
                    isCovered = true
                } else {
                    var wSum = 0.0
                    var wzSum = 0.0
                    var minDistSq = Double.POSITIVE_INFINITY

                    for (i in points.indices) {
                        val p = points[i]
                        val dx = gx - p.eastM
                        val dy = gy - p.northM
                        val dSq = dx * dx + dy * dy
                        if (dSq < minDistSq) minDistSq = dSq
                        val w = reliability[i] / (dSq + smoothingSq)
                        wSum += w
                        wzSum += w * p.fusedAltM
                    }

                    z = if (wSum > 0.0) wzSum / wSum else minZ
                    isCovered = minDistSq <= coverageRadiusSq
                }

                val idx = r * cols + c
                elevations[idx] = z
                validMask[idx] = isCovered
                if (isCovered) {
                    validCellCount++
                    if (z < gridMinZ) gridMinZ = z
                    if (z > gridMaxZ) gridMaxZ = z
                }
            }
        }

        if (gridMinZ.isInfinite()) {
            gridMinZ = minZ
            gridMaxZ = maxZ
        }

        // Compute Horn 3x3 slope across cells
        val slopes = FloatArray(rows * cols)
        var slopeSum = 0.0
        var slopeMax = 0.0
        var slopeCount = 0

        for (r in 0 until rows) {
            for (c in 0 until cols) {
                val r0 = max(0, r - 1)
                val r2 = min(rows - 1, r + 1)
                val c0 = max(0, c - 1)
                val c2 = min(cols - 1, c + 1)

                val zNW = elevations[r2 * cols + c0]
                val zN = elevations[r2 * cols + c]
                val zNE = elevations[r2 * cols + c2]
                val zW = elevations[r * cols + c0]
                val zE = elevations[r * cols + c2]
                val zSW = elevations[r0 * cols + c0]
                val zS = elevations[r0 * cols + c]
                val zSE = elevations[r0 * cols + c2]

                val dzDx = ((zNE + 2.0 * zE + zSE) - (zNW + 2.0 * zW + zSW)) / (8.0 * cellSize)
                val dzDy = ((zNW + 2.0 * zN + zNE) - (zSW + 2.0 * zS + zSE)) / (8.0 * cellSize)
                val slopeDeg = (atan(sqrt(dzDx * dzDx + dzDy * dzDy)) * 180.0 / PI).toFloat()
                val idx = r * cols + c
                slopes[idx] = slopeDeg
                if (validMask[idx]) {
                    slopeSum += slopeDeg
                    if (slopeDeg > slopeMax) slopeMax = slopeDeg.toDouble()
                    slopeCount++
                }
            }
        }

        // Auto-cap contour density so extreme reliefs stay readable
        val zSpan = max(0.01, gridMaxZ - gridMinZ)
        var contourInterval = requestedContourIntervalM.coerceAtLeast(0.1)
        while (zSpan / contourInterval > 45.0) {
            contourInterval *= 2.0
        }

        val contours = extractContours(
            elevations = elevations,
            validMask = validMask,
            cols = cols,
            rows = rows,
            minEastM = gridMinE,
            minNorthM = gridMinN,
            cellSizeM = cellSize,
            minElev = gridMinZ,
            maxElev = gridMaxZ,
            intervalM = contourInterval
        )

        // Track length, climb & descent along recorded sequence
        var trackLen = 0.0
        var climb = 0.0
        var descent = 0.0
        for (i in 1 until points.size) {
            val prev = points[i - 1]
            val cur = points[i]
            trackLen += hypot(cur.eastM - prev.eastM, cur.northM - prev.northM)
            val dz = cur.fusedAltM - prev.fusedAltM
            if (abs(dz) >= 0.03) {
                if (dz > 0) climb += dz else descent += -dz
            }
        }

        val stats = TerrainStats(
            pointCount = points.size,
            controlPointCount = points.count { it.isControlPoint },
            trackLengthM = trackLen,
            boundingAreaM2 = spanE * spanN,
            coveredAreaM2 = validCellCount * cellSize * cellSize,
            minElevM = gridMinZ,
            maxElevM = gridMaxZ,
            elevSpanM = max(0.0, gridMaxZ - gridMinZ),
            totalClimbM = climb,
            totalDescentM = descent,
            avgSlopeDeg = if (slopeCount > 0) slopeSum / slopeCount else 0.0,
            maxSlopeDeg = slopeMax,
            effectiveContourIntervalM = contourInterval
        )

        return TerrainModel(
            originLat = originLat,
            originLon = originLon,
            minEastM = gridMinE,
            minNorthM = gridMinN,
            cellSizeM = cellSize,
            cols = cols,
            rows = rows,
            elevations = elevations,
            validMask = validMask,
            slopesDeg = slopes,
            minElevM = gridMinZ,
            maxElevM = gridMaxZ,
            contours = contours,
            stats = stats,
            surfacePatches = surfacePatches
        )
    }

    /**
     * Marching Squares contour extraction with segment stitching into continuous polylines.
     */
    private fun extractContours(
        elevations: DoubleArray,
        validMask: BooleanArray,
        cols: Int,
        rows: Int,
        minEastM: Double,
        minNorthM: Double,
        cellSizeM: Double,
        minElev: Double,
        maxElev: Double,
        intervalM: Double
    ): List<ContourLine> {
        val result = mutableListOf<ContourLine>()
        val startIdx = ceil(minElev / intervalM).toInt()
        val endIdx = floor(maxElev / intervalM).toInt()
        if (endIdx < startIdx) return result

        for (levelIdx in startIdx..endIdx) {
            val level = levelIdx * intervalM
            val isIndex = (levelIdx % 5) == 0
            val segments = mutableListOf<Pair<Point2D, Point2D>>()

            for (r in 0 until rows - 1) {
                val y0 = minNorthM + r * cellSizeM
                val y1 = y0 + cellSizeM
                for (c in 0 until cols - 1) {
                    val i0 = r * cols + c
                    val i1 = r * cols + (c + 1)
                    val i2 = (r + 1) * cols + (c + 1)
                    val i3 = (r + 1) * cols + c

                    if (!validMask[i0] && !validMask[i1] && !validMask[i2] && !validMask[i3]) continue

                    val z0 = elevations[i0]
                    val z1 = elevations[i1]
                    val z2 = elevations[i2]
                    val z3 = elevations[i3]

                    val x0 = minEastM + c * cellSizeM
                    val x1 = x0 + cellSizeM

                    var mask = 0
                    if (z0 >= level) mask = mask or 1
                    if (z1 >= level) mask = mask or 2
                    if (z2 >= level) mask = mask or 4
                    if (z3 >= level) mask = mask or 8
                    if (mask == 0 || mask == 15) continue

                    fun interp(ax: Double, ay: Double, az: Double, bx: Double, by: Double, bz: Double): Point2D {
                        val denom = bz - az
                        val t = if (abs(denom) < 1e-9) 0.5 else ((level - az) / denom).coerceIn(0.0, 1.0)
                        return Point2D(ax + t * (bx - ax), ay + t * (by - ay))
                    }

                    // Edges: 0=bottom(0-1), 1=right(1-2), 2=top(3-2), 3=left(0-3)
                    fun edgePoint(edge: Int): Point2D = when (edge) {
                        0 -> interp(x0, y0, z0, x1, y0, z1)
                        1 -> interp(x1, y0, z1, x1, y1, z2)
                        2 -> interp(x0, y1, z3, x1, y1, z2)
                        else -> interp(x0, y0, z0, x0, y1, z3)
                    }

                    val edgePairs: List<Pair<Int, Int>> = when (mask) {
                        1, 14 -> listOf(3 to 0)
                        2, 13 -> listOf(0 to 1)
                        3, 12 -> listOf(3 to 1)
                        4, 11 -> listOf(1 to 2)
                        5 -> {
                            val center = 0.25 * (z0 + z1 + z2 + z3)
                            if (center >= level) listOf(3 to 2, 0 to 1) else listOf(3 to 0, 1 to 2)
                        }
                        6, 9 -> listOf(0 to 2)
                        7, 8 -> listOf(3 to 2)
                        10 -> {
                            val center = 0.25 * (z0 + z1 + z2 + z3)
                            if (center >= level) listOf(3 to 0, 1 to 2) else listOf(3 to 2, 0 to 1)
                        }
                        else -> emptyList()
                    }

                    for ((eA, eB) in edgePairs) {
                        segments += edgePoint(eA) to edgePoint(eB)
                    }
                }
            }

            if (segments.isNotEmpty()) {
                val stitched = stitchSegments(segments)
                for (poly in stitched) {
                    if (poly.size >= 2) {
                        result += ContourLine(level, isIndex, poly)
                    }
                }
            }
        }
        return result
    }

    private fun stitchSegments(segments: List<Pair<Point2D, Point2D>>): List<List<Point2D>> {
        val remaining = segments.toMutableList()
        val polylines = mutableListOf<List<Point2D>>()
        val eps = 1e-4

        fun same(a: Point2D, b: Point2D): Boolean =
            abs(a.x - b.x) < eps && abs(a.y - b.y) < eps

        while (remaining.isNotEmpty()) {
            val first = remaining.removeAt(remaining.lastIndex)
            val chain = ArrayDeque<Point2D>()
            chain.addLast(first.first)
            chain.addLast(first.second)

            var grew = true
            while (grew) {
                grew = false
                val head = chain.first()
                val tail = chain.last()
                val it = remaining.listIterator()
                while (it.hasNext()) {
                    val seg = it.next()
                    when {
                        same(tail, seg.first) -> {
                            chain.addLast(seg.second)
                            it.remove()
                            grew = true
                        }
                        same(tail, seg.second) -> {
                            chain.addLast(seg.first)
                            it.remove()
                            grew = true
                        }
                        same(head, seg.second) -> {
                            chain.addFirst(seg.first)
                            it.remove()
                            grew = true
                        }
                        same(head, seg.first) -> {
                            chain.addFirst(seg.second)
                            it.remove()
                            grew = true
                        }
                    }
                }
            }
            polylines += chain.toList()
        }
        return polylines
    }

    /**
     * Hypsometric elevation color ramp:
     * Deep Valley Teal -> Meadow Green -> Ochre Sand -> Ridge Amber -> Summit Terracotta/White
     */
    fun hypsometricRgb(normalizedElev: Float): Triple<Float, Float, Float> {
        val t = normalizedElev.coerceIn(0f, 1f)
        val stops = arrayOf(
            floatArrayOf(0.08f, 0.38f, 0.45f), // 0.00 valley teal
            floatArrayOf(0.18f, 0.62f, 0.36f), // 0.25 lowland green
            floatArrayOf(0.68f, 0.74f, 0.28f), // 0.50 mid-slope olive/yellow
            floatArrayOf(0.86f, 0.48f, 0.20f), // 0.75 ridge orange-ochre
            floatArrayOf(0.95f, 0.88f, 0.82f)  // 1.00 peak highlight
        )
        val scaled = t * (stops.size - 1)
        val i = scaled.toInt().coerceIn(0, stops.size - 2)
        val f = scaled - i
        val a = stops[i]
        val b = stops[i + 1]
        return Triple(
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f
        )
    }

    fun hypsometricArgb(normalizedElev: Float, alpha: Int = 255): Int {
        val (r, g, b) = hypsometricRgb(normalizedElev)
        val ri = (r * 255f).roundToInt().coerceIn(0, 255)
        val gi = (g * 255f).roundToInt().coerceIn(0, 255)
        val bi = (b * 255f).roundToInt().coerceIn(0, 255)
        return (alpha shl 24) or (ri shl 16) or (gi shl 8) or bi
    }
}
