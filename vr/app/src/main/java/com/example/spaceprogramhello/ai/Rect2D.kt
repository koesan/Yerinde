package com.example.spaceprogramhello.ai

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Oriented floor rectangle: center `(cx, cz)`, half sizes `(hx, hz)`, rotated [yawRad] about +Y
 * (same convention as the collision engine: local +X maps to world `(cos, -sin)`, +Z to `(sin, cos)`).
 */
class Rect2D(val cx: Float, val cz: Float, val hx: Float, val hz: Float, val yawRad: Float) {
    private val c = cos(yawRad)
    private val s = sin(yawRad)

    /** True if the world point lies inside the rectangle (with [eps] tolerance). */
    fun contains(px: Float, pz: Float, eps: Float = 1e-4f): Boolean {
        val dx = px - cx
        val dz = pz - cz
        val lx = c * dx - s * dz
        val lz = s * dx + c * dz
        return abs(lx) <= hx + eps && abs(lz) <= hz + eps
    }

    /** True if all four corners of [o] are inside this rectangle. */
    fun containsRect(o: Rect2D): Boolean = o.corners().all { (x, z) -> contains(x, z) }

    /** Separating-axis test; touching edges do not count as overlap. */
    fun overlaps(o: Rect2D): Boolean {
        val axes = floatArrayOf(c, -s, s, c, o.c, -o.s, o.s, o.c)
        val dx = o.cx - cx
        val dz = o.cz - cz
        for (a in 0 until 4) {
            val ax = axes[a * 2]
            val az = axes[a * 2 + 1]
            val ra = hx * abs(c * ax - s * az) + hz * abs(s * ax + c * az)
            val rb = o.hx * abs(o.c * ax - o.s * az) + o.hz * abs(o.s * ax + o.c * az)
            if (abs(dx * ax + dz * az) >= ra + rb - 1e-5f) return false
        }
        return true
    }

    private fun corners(): List<Pair<Float, Float>> =
        listOf(-1f to -1f, -1f to 1f, 1f to -1f, 1f to 1f).map { (sx, sz) ->
            val lx = sx * hx
            val lz = sz * hz
            (cx + c * lx + s * lz) to (cz - s * lx + c * lz)
        }
}
