package com.georelief.survey.domain.terrain

import com.georelief.survey.domain.model.SurfacePatch
import com.georelief.survey.domain.model.SurfacePatchType
import com.georelief.survey.domain.model.SurfaceVertex2D
import com.georelief.survey.domain.model.SurveyPoint
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.atan2
import kotlin.math.sqrt

sealed class SurfaceBuildResult {
    data class Success(val patch: SurfacePatch) : SurfaceBuildResult()
    data class Failure(val reason: String) : SurfaceBuildResult()
}

/**
 * Geometric engine for constructing flat ground planes (平地) and sloped planes (坡面)
 * from 3 or more measured/selected 3D survey points.
 */
object SurfacePatchEngine {

    private const val MIN_AREA_M2 = 0.05

    fun createSurfacePatch(
        sessionId: Long,
        type: SurfacePatchType,
        points: List<SurveyPoint>,
        name: String
    ): SurfaceBuildResult {
        if (points.size < 3) {
            return SurfaceBuildResult.Failure("至少需要 3 个点才能生成${type.label}")
        }

        val vertices = points.map { SurfaceVertex2D(it.eastM, it.northM) }
        val hull = computeConvexHull(vertices)
        if (hull.size < 3) {
            return SurfaceBuildResult.Failure("所选点近似共线或重合，无法围成有效的${type.label}")
        }

        val area = computePolygonArea(hull)
        if (area < MIN_AREA_M2) {
            return SurfaceBuildResult.Failure("所选点围成面积过小 (${String.format("%.2f", area)}㎡)，请选取分布更开的点")
        }

        val weights = DoubleArray(points.size) { idx ->
            val sigma = points[idx].vAccuracyM.toDouble().coerceIn(0.15, 25.0)
            val base = 1.0 / (sigma * sigma)
            if (points[idx].isControlPoint) base * 1.5 else base
        }
        val wSum = weights.sum()

        return when (type) {
            SurfacePatchType.FLAT -> {
                var wzSum = 0.0
                for (i in points.indices) {
                    wzSum += weights[i] * points[i].fusedAltM
                }
                val meanZ = wzSum / wSum
                var sqErr = 0.0
                for (p in points) {
                    val err = p.fusedAltM - meanZ
                    sqErr += err * err
                }
                val rmse = sqrt(sqErr / points.size)
                SurfaceBuildResult.Success(
                    SurfacePatch(
                        sessionId = sessionId,
                        type = SurfacePatchType.FLAT,
                        name = name,
                        polygonVertices = hull,
                        sourcePointIds = points.map { it.id },
                        planeA = 0.0,
                        planeB = 0.0,
                        planeC = meanZ,
                        slopeDeg = 0.0,
                        aspectDeg = 0.0,
                        areaM2 = area,
                        rmseM = rmse
                    )
                )
            }

            SurfacePatchType.SLOPE -> {
                // Weighted least-squares plane z = a*E + b*N + c centered at weighted centroid
                var meanX = 0.0
                var meanY = 0.0
                var meanZ = 0.0
                for (i in points.indices) {
                    meanX += weights[i] * points[i].eastM
                    meanY += weights[i] * points[i].northM
                    meanZ += weights[i] * points[i].fusedAltM
                }
                meanX /= wSum
                meanY /= wSum
                meanZ /= wSum

                var sXX = 0.0
                var sXY = 0.0
                var sYY = 0.0
                var sXZ = 0.0
                var sYZ = 0.0
                for (i in points.indices) {
                    val w = weights[i]
                    val dx = points[i].eastM - meanX
                    val dy = points[i].northM - meanY
                    val dz = points[i].fusedAltM - meanZ
                    sXX += w * dx * dx
                    sXY += w * dx * dy
                    sYY += w * dy * dy
                    sXZ += w * dx * dz
                    sYZ += w * dy * dz
                }

                val det = sXX * sYY - sXY * sXY
                val scale = (sXX + sYY) * (sXX + sYY)
                if (det <= 1e-9 || (scale > 0.0 && det / scale < 1e-8)) {
                    return SurfaceBuildResult.Failure("所选点近乎共线，无法拟合唯一坡面")
                }

                val a = (sYY * sXZ - sXY * sYZ) / det
                val b = (sXX * sYZ - sXY * sXZ) / det
                val c = meanZ - a * meanX - b * meanY

                var sqErr = 0.0
                for (p in points) {
                    val pred = a * p.eastM + b * p.northM + c
                    val err = p.fusedAltM - pred
                    sqErr += err * err
                }
                val rmse = sqrt(sqErr / points.size)

                val gradMag = sqrt(a * a + b * b)
                val slopeDeg = atan(gradMag) * 180.0 / PI
                // Downslope azimuth (0° = North, 90° = East, 180° = South, 270° = West)
                val aspectDeg = if (gradMag > 1e-6) {
                    ((atan2(-a, -b) * 180.0 / PI) + 360.0) % 360.0
                } else {
                    0.0
                }

                SurfaceBuildResult.Success(
                    SurfacePatch(
                        sessionId = sessionId,
                        type = SurfacePatchType.SLOPE,
                        name = name,
                        polygonVertices = hull,
                        sourcePointIds = points.map { it.id },
                        planeA = a,
                        planeB = b,
                        planeC = c,
                        slopeDeg = slopeDeg,
                        aspectDeg = aspectDeg,
                        areaM2 = area,
                        rmseM = rmse
                    )
                )
            }
        }
    }

    /**
     * Andrew's Monotone Chain 2D Convex Hull (returns vertices in counter-clockwise order).
     */
    fun computeConvexHull(points: List<SurfaceVertex2D>): List<SurfaceVertex2D> {
        val unique = points
            .sortedWith(compareBy<SurfaceVertex2D> { it.eastM }.thenBy { it.northM })
            .fold(mutableListOf<SurfaceVertex2D>()) { acc, pt ->
                if (acc.isEmpty() ||
                    abs(acc.last().eastM - pt.eastM) > 1e-5 ||
                    abs(acc.last().northM - pt.northM) > 1e-5
                ) {
                    acc.add(pt)
                }
                acc
            }
        if (unique.size < 3) return unique

        fun cross(o: SurfaceVertex2D, a: SurfaceVertex2D, b: SurfaceVertex2D): Double =
            (a.eastM - o.eastM) * (b.northM - o.northM) - (a.northM - o.northM) * (b.eastM - o.eastM)

        val lower = mutableListOf<SurfaceVertex2D>()
        for (p in unique) {
            while (lower.size >= 2 && cross(lower[lower.size - 2], lower[lower.size - 1], p) <= 1e-9) {
                lower.removeAt(lower.lastIndex)
            }
            lower.add(p)
        }

        val upper = mutableListOf<SurfaceVertex2D>()
        for (i in unique.indices.reversed()) {
            val p = unique[i]
            while (upper.size >= 2 && cross(upper[upper.size - 2], upper[upper.size - 1], p) <= 1e-9) {
                upper.removeAt(upper.lastIndex)
            }
            upper.add(p)
        }

        lower.removeAt(lower.lastIndex)
        upper.removeAt(upper.lastIndex)
        return lower + upper
    }

    /**
     * Shoelace polygon area in square meters.
     */
    fun computePolygonArea(polygon: List<SurfaceVertex2D>): Double {
        if (polygon.size < 3) return 0.0
        var sum = 0.0
        for (i in polygon.indices) {
            val a = polygon[i]
            val b = polygon[(i + 1) % polygon.size]
            sum += a.eastM * b.northM - b.eastM * a.northM
        }
        return abs(sum) * 0.5
    }

    /**
     * Point-in-polygon check (ray casting with boundary tolerance).
     */
    fun pointInPolygon(x: Double, y: Double, polygon: List<SurfaceVertex2D>): Boolean {
        val n = polygon.size
        if (n < 3) return false

        // First check if point is very close to any polygon edge
        for (i in 0 until n) {
            val a = polygon[i]
            val b = polygon[(i + 1) % n]
            if (isPointOnSegment(x, y, a.eastM, a.northM, b.eastM, b.northM)) {
                return true
            }
        }

        var inside = false
        var j = n - 1
        for (i in 0 until n) {
            val xi = polygon[i].eastM
            val yi = polygon[i].northM
            val xj = polygon[j].eastM
            val yj = polygon[j].northM

            val intersects = ((yi > y) != (yj > y)) &&
                (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
            if (intersects) inside = !inside
            j = i
        }
        return inside
    }

    private fun isPointOnSegment(
        px: Double,
        py: Double,
        ax: Double,
        ay: Double,
        bx: Double,
        by: Double
    ): Boolean {
        val eps = 1e-4
        val cross = (py - ay) * (bx - ax) - (px - ax) * (by - ay)
        val segLenSq = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
        if (segLenSq < 1e-12) return (px - ax) * (px - ax) + (py - ay) * (py - ay) <= eps * eps
        if (abs(cross) > eps * sqrt(segLenSq)) return false
        val dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
        return dot >= -eps && dot <= segLenSq + eps
    }

    fun formatAspectDirection(aspectDeg: Double): String {
        val dirs = arrayOf("北", "东北", "东", "东南", "南", "西南", "西", "西北")
        val idx = (((aspectDeg % 360.0) + 360.0) % 360.0 / 45.0 + 0.5).toInt() % 8
        return dirs[idx]
    }
}
