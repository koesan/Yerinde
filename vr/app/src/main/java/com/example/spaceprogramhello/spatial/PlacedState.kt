package com.example.spaceprogramhello.spatial

/**
 * Plain-data snapshot of one [PlacedItem]: what the AI advisor needs to know about the scene
 * without touching any entity. Positions are in meters, [yawDeg] is the rotation about +Y.
 */
data class PlacedState(
    val productId: String,
    val name: String,
    val x: Float,
    val y: Float,
    val z: Float,
    val yawDeg: Float,
    val fit: Fit,
) {
    /** True when the item currently overlaps a wall/obstacle or leaves the scanned room. */
    val collides: Boolean get() = fit == Fit.BLOCKED

    /** Surface items resting on a table have `y > 0`. */
    val isSupported: Boolean get() = y > SUPPORTED_MIN_Y

    private companion object {
        const val SUPPORTED_MIN_Y = 0.01f
    }
}
