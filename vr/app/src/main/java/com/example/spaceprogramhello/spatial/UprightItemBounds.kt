package com.example.spaceprogramhello.spatial

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/** Stage-space OBB computed from the model's real, possibly off-center local bounds. */
internal class UprightItemBounds private constructor(
    private val box: ItemBox,
    private val cx: Double,
    private val cy: Double,
    private val cz: Double,
    private val c: Double,
    private val s: Double,
) {
    /** Separating axes are the shared vertical axis and the two horizontal axes of each box. */
    fun overlaps(other: UprightItemBounds): Boolean {
        if (separated(cy - other.cy, box.hy.toDouble(), other.box.hy.toDouble())) return false
        val dx = other.cx - cx
        val dz = other.cz - cz
        val aligned = abs(c * other.c + s * other.s)
        val crossed = abs(c * other.s - s * other.c)
        return !(
            separated(dx * c - dz * s, box.hx.toDouble(), aligned * other.box.hx + crossed * other.box.hz) ||
                separated(dx * s + dz * c, box.hz.toDouble(), crossed * other.box.hx + aligned * other.box.hz) ||
                separated(dx * other.c - dz * other.s, other.box.hx.toDouble(), aligned * box.hx + crossed * box.hz) ||
                separated(dx * other.s + dz * other.c, other.box.hz.toDouble(), crossed * box.hx + aligned * box.hz)
        )
    }

    private fun separated(distance: Double, a: Double, b: Double): Boolean =
        abs(distance) >= a + b - min(CONTACT_EPS_M, min(a, b) * 0.01)

    companion object {
        // A shared face (notably a model resting on a table) is contact, not penetration.
        private const val CONTACT_EPS_M = 1e-5

        fun at(box: ItemBox, x: Float, y: Float, z: Float, yaw: Float): UprightItemBounds? {
            if (!box.isUsable || !x.isFinite() || !y.isFinite() || !z.isFinite() || !yaw.isFinite()) return null
            val c = cos(yaw.toDouble())
            val s = sin(yaw.toDouble())
            return UprightItemBounds(
                box,
                x + c * box.cx + s * box.cz,
                y.toDouble() + box.cy,
                z - s * box.cx + c * box.cz,
                c,
                s,
            )
        }
    }
}
