package com.example.spaceprogramhello.spatial

import com.pico.spatial.core.ecs.resource.MeshModel
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.math.Vector3
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Collects axis-aligned boxes (world meters) into one flat-shaded mesh, so a whole color group of
 * the room (all walls, all obstacle blocks, …) costs a single entity and draw call.
 */
class BoxMeshBuilder {
    private val positions = ArrayList<Vector3>()
    private val normals = ArrayList<Vector3>()
    private val indices = ArrayList<Int>()

    var boxCount = 0
        private set

    val isEmpty: Boolean get() = boxCount == 0

    /** Adds the box spanning `(x0, y0, z0)`–`(x1, y1, z1)`; degenerate boxes are skipped. */
    fun addBox(x0: Float, y0: Float, z0: Float, x1: Float, y1: Float, z1: Float) {
        if (x1 <= x0 || y1 <= y0 || z1 <= z0) return
        // Each face: outward normal + 4 corners (winding is fixed up against the normal).
        face(1f, 0f, 0f, x1, y0, z0, x1, y1, z0, x1, y1, z1, x1, y0, z1)
        face(-1f, 0f, 0f, x0, y0, z1, x0, y1, z1, x0, y1, z0, x0, y0, z0)
        face(0f, 1f, 0f, x0, y1, z0, x0, y1, z1, x1, y1, z1, x1, y1, z0)
        face(0f, -1f, 0f, x0, y0, z1, x0, y0, z0, x1, y0, z0, x1, y0, z1)
        face(0f, 0f, 1f, x1, y0, z1, x1, y1, z1, x0, y1, z1, x0, y0, z1)
        face(0f, 0f, -1f, x0, y0, z0, x0, y1, z0, x1, y1, z0, x1, y0, z0)
        boxCount++
    }

    /** Builds the mesh resource (call on the main thread). */
    fun build(name: String): MeshResource =
        MeshResource.createWithMeshModel(MeshModel(positions, indices, normals), null, name)

    /** A radiused cuboid or ellipse-ended cylinder, with bevels on both horizontal rims. */
    fun addRoundedBox(
        x0: Float, y0: Float, z0: Float, x1: Float, y1: Float, z1: Float,
        radius: Float, ellipse: Boolean = false,
    ) {
        val hx = (x1 - x0) / 2f
        val hz = (z1 - z0) / 2f
        val height = y1 - y0
        if (minOf(hx, hz, height) <= 0f) return
        val cx = (x0 + x1) / 2f
        val cz = (z0 + z1) / 2f
        val corner = radius.coerceIn(0f, minOf(hx, hz) * .96f)
        if (!ellipse && corner == 0f) {
            addBox(x0, y0, z0, x1, y1, z1)
            return
        }
        val bevel = minOf(corner * .65f, height * .32f)
        val outline = if (ellipse) List(32) { i ->
            val angle = 2.0 * PI * i / 32
            Point2(0f, 0f, cos(angle).toFloat(), sin(angle).toFloat())
        } else buildList {
            repeat(4) { quadrant ->
                val x = if (quadrant == 0 || quadrant == 3) hx - corner else corner - hx
                val z = if (quadrant < 2) hz - corner else corner - hz
                for (i in 0..4) {
                    val angle = (quadrant * 4 + i) * PI / 8
                    add(Point2(x, z, cos(angle).toFloat(), sin(angle).toFloat()))
                }
            }
        }
        fun ring(y: Float, inset: Float) = outline.map { point ->
            val rx = if (ellipse) hx - inset else corner - inset
            val rz = if (ellipse) hz - inset else corner - inset
            Vertex(cx + point.x + point.dx * rx, y, cz + point.z + point.dz * rz)
        }

        val rings = if (bevel > 0f) listOf(
            ring(y0, bevel), ring(y0 + bevel, 0f), ring(y1 - bevel, 0f), ring(y1, bevel),
        ) else listOf(ring(y0, 0f), ring(y1, 0f))
        for (r in 0 until rings.lastIndex) {
            val bottom = rings[r]
            val top = rings[r + 1]
            for (i in outline.indices) {
                val j = (i + 1) % outline.size
                val a = bottom[i]
                val b = top[i]
                val c = top[j]
                val d = bottom[j]
                val u = b - a
                val v = c - a
                val nx = u.y * v.z - u.z * v.y
                val ny = u.z * v.x - u.x * v.z
                val nz = u.x * v.y - u.y * v.x
                val length = sqrt(nx * nx + ny * ny + nz * nz)
                if (length > 0f) {
                    face(nx / length, ny / length, nz / length,
                        a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z, d.x, d.y, d.z)
                }
            }
        }
        cap(rings.first(), -1f)
        cap(rings.last(), 1f)
        boxCount++
    }

    private data class Point2(val x: Float, val z: Float, val dx: Float, val dz: Float)
    private data class Vertex(val x: Float, val y: Float, val z: Float) {
        operator fun minus(other: Vertex) = Vertex(x - other.x, y - other.y, z - other.z)
    }

    private fun cap(ring: List<Vertex>, ny: Float) {
        val base = positions.size
        val normal = Vector3(0f, ny, 0f)
        ring.forEach { point ->
            positions += Vector3(point.x, point.y, point.z)
            normals += normal
        }
        for (i in 1 until ring.lastIndex) {
            indices += if (ny > 0f) listOf(base, base + i + 1, base + i) else listOf(base, base + i, base + i + 1)
        }
    }

    private fun face(
        nx: Float, ny: Float, nz: Float,
        ax: Float, ay: Float, az: Float,
        bx: Float, by: Float, bz: Float,
        cx: Float, cy: Float, cz: Float,
        dx: Float, dy: Float, dz: Float,
    ) {
        val base = positions.size
        val normal = Vector3(nx, ny, nz)
        positions += Vector3(ax, ay, az)
        positions += Vector3(bx, by, bz)
        positions += Vector3(cx, cy, cz)
        positions += Vector3(dx, dy, dz)
        repeat(4) { normals += normal }
        // Geometric normal of (a, b, c) = (b - a) x (c - a); flip the winding if it opposes `normal`.
        val ux = bx - ax; val uy = by - ay; val uz = bz - az
        val vx = cx - ax; val vy = cy - ay; val vz = cz - az
        val gx = uy * vz - uz * vy
        val gy = uz * vx - ux * vz
        val gz = ux * vy - uy * vx
        val ccw = gx * nx + gy * ny + gz * nz > 0f
        if (ccw) {
            indices += listOf(base, base + 1, base + 2, base, base + 2, base + 3)
        } else {
            indices += listOf(base, base + 2, base + 1, base, base + 3, base + 2)
        }
    }
}
