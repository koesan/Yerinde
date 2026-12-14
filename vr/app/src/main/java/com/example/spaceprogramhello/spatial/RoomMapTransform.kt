package com.example.spaceprogramhello.spatial

import com.example.spaceprogramhello.data.Float3
import kotlin.math.cos
import kotlin.math.sin

/**
 * Rigid placement of a floor-aligned, meter-scale room map (and its mesh) in the app stage.
 * The voxel origin is a coordinate inside this map, not a stage registration.
 */
data class RoomMapTransform(
    val originInStage: Float3,
    val yawInStage: Float,
) {
    init {
        require(originInStage.x.isFinite() && originInStage.y.isFinite() && originInStage.z.isFinite())
        require(yawInStage.isFinite())
    }

    private val c = cos(yawInStage)
    private val s = sin(yawInStage)

    internal fun mapX(stageX: Float, stageZ: Float): Float =
        c * (stageX - originInStage.x) - s * (stageZ - originInStage.z)

    internal fun mapY(stageY: Float): Float = stageY - originInStage.y

    internal fun mapZ(stageX: Float, stageZ: Float): Float =
        s * (stageX - originInStage.x) + c * (stageZ - originInStage.z)

    companion object {
        val IDENTITY = RoomMapTransform(Float3(0f, 0f, 0f), 0f)
    }
}
