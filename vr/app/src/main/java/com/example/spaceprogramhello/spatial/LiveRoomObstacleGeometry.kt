package com.example.spaceprogramhello.spatial

import java.util.Arrays
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/** Immutable live surfaces in PICO Stage coordinates. Unobserved space is not an obstacle. */
internal class LiveRoomObstacleSnapshot(parts: Collection<RoomObstacleGeometry>) {
    private val geometry = parts.toTypedArray()

    val hasGeometry: Boolean get() = geometry.isNotEmpty()

    /** The item's origin (meters) and +Y yaw (radians) must be in Stage coordinates. */
    fun collides(box: ItemBox, x: Float, y: Float, z: Float, yaw: Float): Boolean {
        if (!hasGeometry || !box.isUsable || !x.isFinite() || !y.isFinite() || !z.isFinite() || !yaw.isFinite()) {
            return false
        }
        val pose = ObstacleQuery(box, x, y, z, yaw)
        return geometry.any { it.intersects(pose) }
    }

    companion object {
        val EMPTY = LiveRoomObstacleSnapshot(emptyList())
    }
}

internal data class RoomObstaclePoint(val x: Double, val y: Double, val z: Double) {
    val isFinite: Boolean get() = x.isFinite() && y.isFinite() && z.isFinite()

    operator fun minus(b: RoomObstaclePoint) = RoomObstaclePoint(x - b.x, y - b.y, z - b.z)
    fun cross(b: RoomObstaclePoint) = RoomObstaclePoint(y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x)
    fun dot(b: RoomObstaclePoint): Double = x * b.x + y * b.y + z * b.z
}

internal enum class RoomObstacleLabel { UNKNOWN, FLOOR, OPENING, HUMAN, SOLID }

/** A per-anchor BVH; unchanged anchors keep their trees across live scene updates. */
internal class RoomObstacleGeometry private constructor(private val root: ObstacleNode) {
    internal fun intersects(pose: ObstacleQuery): Boolean = root.intersects(pose)

    companion object {
        fun build(
            vertices: List<RoomObstaclePoint>,
            indices: List<Int>,
            stageFloorY: Float?,
            labelAt: (Int) -> RoomObstacleLabel,
        ): RoomObstacleGeometry? {
            val triangles = ArrayList<ObstacleTriangle>(indices.size / 3)
            for (i in 0 until (indices.size - 2) step 3) {
                val ia = indices[i]
                val ib = indices[i + 1]
                val ic = indices[i + 2]
                val a = vertices.getOrNull(ia) ?: continue
                val b = vertices.getOrNull(ib) ?: continue
                val c = vertices.getOrNull(ic) ?: continue
                if (!a.isFinite || !b.isFinite || !c.isFinite) continue
                val normal = (b - a).cross(c - a)
                val areaSquared = normal.dot(normal) // (2 * triangle area)^2
                if (!areaSquared.isFinite() || areaSquared < MIN_DOUBLE_AREA_SQUARED) continue
                val la = labelAt(ia)
                val lb = labelAt(ib)
                val lc = labelAt(ic)
                fun labelCount(label: RoomObstacleLabel): Int =
                    (if (la == label) 1 else 0) + (if (lb == label) 1 else 0) + (if (lc == label) 1 else 0)

                if (labelCount(RoomObstacleLabel.OPENING) >= 2 || labelCount(RoomObstacleLabel.HUMAN) >= 2) continue
                val horizontal = normal.y * normal.y >= 0.64 * areaSquared
                val floorLabels = labelCount(RoomObstacleLabel.FLOOR)
                // A steep floor/wall seam can have two FLOOR vertices; keep that actual wall face.
                if (floorLabels == 3 || (floorLabels >= 2 && horizontal)) continue
                // Reject unlabeled floor jitter, not vertical baseboards or explicitly identified objects.
                if (horizontal && stageFloorY != null && labelCount(RoomObstacleLabel.SOLID) == 0 &&
                    maxOf(abs(a.y - stageFloorY), abs(b.y - stageFloorY), abs(c.y - stageFloorY)) <= FLOOR_BAND_M
                ) continue
                triangles += ObstacleTriangle(a, b, c)
            }
            if (triangles.isEmpty()) return null
            val array = triangles.toTypedArray()
            return RoomObstacleGeometry(ObstacleNode.build(array, 0, array.size))
        }

        private const val FLOOR_BAND_M = 0.065
        private const val MIN_DOUBLE_AREA_SQUARED = 1e-10
    }
}

internal class ObstacleQuery(box: ItemBox, x: Float, y: Float, z: Float, yaw: Float) {
    private val c = cos(yaw.toDouble())
    private val s = sin(yaw.toDouble())
    private val center = RoomObstaclePoint(x + c * box.cx + s * box.cz, y.toDouble() + box.cy, z - s * box.cx + c * box.cz)
    // Surface contact is allowed; only a triangle entering the interior blocks movement.
    val hx = inset(box.hx)
    val hy = inset(box.hy)
    val hz = inset(box.hz)
    private val ex = abs(c) * hx + abs(s) * hz
    private val ez = abs(s) * hx + abs(c) * hz
    val minX = center.x - ex
    val maxX = center.x + ex
    val minY = center.y - hy
    val maxY = center.y + hy
    val minZ = center.z - ez
    val maxZ = center.z + ez

    fun toLocal(point: RoomObstaclePoint): RoomObstaclePoint {
        val dx = point.x - center.x
        val dz = point.z - center.z
        return RoomObstaclePoint(c * dx - s * dz, point.y - center.y, s * dx + c * dz)
    }

    private fun inset(halfExtent: Float): Double = halfExtent - min(0.002, halfExtent * 0.01)
}

private data class ObstacleBounds(
    val minX: Double, val minY: Double, val minZ: Double,
    val maxX: Double, val maxY: Double, val maxZ: Double,
) {
    fun overlaps(q: ObstacleQuery): Boolean =
        maxX >= q.minX && minX <= q.maxX && maxY >= q.minY && minY <= q.maxY && maxZ >= q.minZ && minZ <= q.maxZ

    fun union(b: ObstacleBounds) = ObstacleBounds(
        minOf(minX, b.minX), minOf(minY, b.minY), minOf(minZ, b.minZ),
        maxOf(maxX, b.maxX), maxOf(maxY, b.maxY), maxOf(maxZ, b.maxZ),
    )
}

private class ObstacleTriangle(private val a: RoomObstaclePoint, private val b: RoomObstaclePoint, private val c: RoomObstaclePoint) {
    val bounds = ObstacleBounds(
        minOf(a.x, b.x, c.x), minOf(a.y, b.y, c.y), minOf(a.z, b.z, c.z),
        maxOf(a.x, b.x, c.x), maxOf(a.y, b.y, c.y), maxOf(a.z, b.z, c.z),
    )

    fun intersects(q: ObstacleQuery): Boolean {
        if (!bounds.overlaps(q)) return false
        val p = q.toLocal(a)
        val r = q.toLocal(b)
        val t = q.toLocal(c)
        // Triangle/box SAT, in box space: three box normals, triangle normal, nine edge crosses.
        if (minOf(p.x, r.x, t.x) > q.hx || maxOf(p.x, r.x, t.x) < -q.hx ||
            minOf(p.y, r.y, t.y) > q.hy || maxOf(p.y, r.y, t.y) < -q.hy ||
            minOf(p.z, r.z, t.z) > q.hz || maxOf(p.z, r.z, t.z) < -q.hz
        ) return false

        fun separates(x: Double, y: Double, z: Double): Boolean {
            val pa = x * p.x + y * p.y + z * p.z
            val pb = x * r.x + y * r.y + z * r.z
            val pc = x * t.x + y * t.y + z * t.z
            val radius = q.hx * abs(x) + q.hy * abs(y) + q.hz * abs(z)
            return minOf(pa, pb, pc) > radius || maxOf(pa, pb, pc) < -radius
        }
        fun edgeSeparates(e: RoomObstaclePoint): Boolean =
            separates(0.0, e.z, -e.y) || separates(-e.z, 0.0, e.x) || separates(e.y, -e.x, 0.0)

        val e0 = r - p
        val e1 = t - r
        val normal = e0.cross(e1)
        return !separates(normal.x, normal.y, normal.z) &&
            !edgeSeparates(e0) && !edgeSeparates(e1) && !edgeSeparates(p - t)
    }
}

private sealed class ObstacleNode(private val bounds: ObstacleBounds) {
    fun intersects(q: ObstacleQuery): Boolean = bounds.overlaps(q) && hit(q)
    protected abstract fun hit(q: ObstacleQuery): Boolean

    private class Branch(bounds: ObstacleBounds, val left: ObstacleNode, val right: ObstacleNode) : ObstacleNode(bounds) {
        override fun hit(q: ObstacleQuery): Boolean = left.intersects(q) || right.intersects(q)
    }

    private class Leaf(
        bounds: ObstacleBounds,
        val triangles: Array<ObstacleTriangle>,
        val start: Int,
        val end: Int,
    ) : ObstacleNode(bounds) {
        override fun hit(q: ObstacleQuery): Boolean {
            for (i in start until end) if (triangles[i].intersects(q)) return true
            return false
        }
    }

    companion object {
        private val byX = compareBy<ObstacleTriangle> { it.bounds.minX + it.bounds.maxX }
        private val byY = compareBy<ObstacleTriangle> { it.bounds.minY + it.bounds.maxY }
        private val byZ = compareBy<ObstacleTriangle> { it.bounds.minZ + it.bounds.maxZ }

        fun build(triangles: Array<ObstacleTriangle>, start: Int, end: Int): ObstacleNode {
            var bounds = triangles[start].bounds
            for (i in start + 1 until end) bounds = bounds.union(triangles[i].bounds)
            if (end - start <= 8) return Leaf(bounds, triangles, start, end)
            val dx = bounds.maxX - bounds.minX
            val dy = bounds.maxY - bounds.minY
            val dz = bounds.maxZ - bounds.minZ
            Arrays.sort(triangles, start, end, when {
                dx >= dy && dx >= dz -> byX
                dy >= dz -> byY
                else -> byZ
            })
            val mid = start + (end - start) / 2
            return Branch(bounds, build(triangles, start, mid), build(triangles, mid, end))
        }
    }
}
