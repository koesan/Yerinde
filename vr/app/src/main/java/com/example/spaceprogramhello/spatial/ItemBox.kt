package com.example.spaceprogramhello.spatial

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Oriented box of a furniture item in the item's *local* frame (origin = entity origin, +Y up).
 *
 * The item is only ever rotated about +Y (yaw), so the box stays upright and its world pose is fully
 * described by `(x, y, z, yaw)`.
 */
data class ItemBox(
    val cx: Float,
    val cy: Float,
    val cz: Float,
    val hx: Float,
    val hy: Float,
    val hz: Float,
) {
    val isUsable: Boolean
        get() = cx.isFinite() && cy.isFinite() && cz.isFinite() &&
            hx.isFinite() && hy.isFinite() && hz.isFinite() && hx > 0f && hy > 0f && hz > 0f

    /** Local-space bottom of the box (offset from the entity origin to the lowest vertex). */
    val bottom: Float get() = cy - hy

    /** Local-space top of the box (height above the entity origin). */
    val top: Float get() = cy + hy

    /**
     * True if the world point `(px, pz)` lies inside this box's footprint when the item sits at
     * `(ox, oz)` with [yaw] radians about +Y.
     */
    fun containsFootprint(px: Float, pz: Float, ox: Float, oz: Float, yaw: Float): Boolean {
        val c = cos(yaw)
        val s = sin(yaw)
        val dx = px - ox
        val dz = pz - oz
        // Inverse yaw (R^T) to bring the point into the local frame.
        val lx = c * dx - s * dz
        val lz = s * dx + c * dz
        return abs(lx - cx) <= hx && abs(lz - cz) <= hz
    }
}
