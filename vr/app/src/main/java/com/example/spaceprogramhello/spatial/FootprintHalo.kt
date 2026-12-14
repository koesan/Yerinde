package com.example.spaceprogramhello.spatial

import android.util.Log
import com.example.spaceprogramhello.data.Product
import com.pico.spatial.core.ecs.Entity

/** Color state of a [FootprintHalo]. */
enum class HaloState(val rgb: Int) {
    /** Active item, no collision: warm champagne. */
    CLEAR(0xFFD49A),

    /** Active item collides with the room grid: terracotta. */
    BLOCKED(0xC95A42),

    /** Unselected item, or occupancy grid still loading: sand. */
    IDLE(0xB49A7E),
}

/**
 * Thin rectangular border frame on the floor around an item's base (`width x depth` of the
 * product). It is a child of the furniture entity, so it follows its position and +Y yaw.
 *
 * Build each state's render resources once. PICO closes the old component's resources on
 * replacement; reusing a cached material on the next drag transition throws in ModelComponent.
 */
class FootprintHalo(private val product: Product, box: ItemBox, parent: Entity) {
    private val frames: Map<HaloState, Entity>

    /** Recolors the frame; a no-op if unchanged. */
    var state: HaloState = HaloState.IDLE
        set(value) {
            if (value == field) return
            frames.getValue(field).enabled = false
            frames.getValue(value).enabled = true
            Log.i(TAG, "${product.id}: $field → $value")
            field = value
        }

    init {
        val builder = BoxMeshBuilder()
        val x0 = box.cx - product.widthM / 2f
        val x1 = box.cx + product.widthM / 2f
        val z0 = box.cz - product.depthM / 2f
        val z1 = box.cz + product.depthM / 2f
        val b = minOf(BORDER_WIDTH_M, product.widthM / 3f, product.depthM / 3f)
        val baseY = box.bottom + CENTER_Y
        val y0 = baseY - HEIGHT_M / 2f
        val y1 = baseY + HEIGHT_M / 2f
        builder.addBox(x0, y0, z0, x1, y1, z0 + b) // back
        builder.addBox(x0, y0, z1 - b, x1, y1, z1) // front
        builder.addBox(x0, y0, z0 + b, x0 + b, y1, z1 - b) // left
        builder.addBox(x1 - b, y0, z0 + b, x1, y1, z1 - b) // right
        frames = HaloState.entries.associateWith { state ->
            val label = "halo-${state.name.lowercase()}"
            val mesh = builder.build("$label-${product.id}")
            EmulatorSafeMaterials.solidEntity(label, mesh, state.rgb).apply {
                enabled = state == HaloState.IDLE
                check(parent.addChild(this)) { "Could not attach the placement indicator" }
            }
        }
    }

    private companion object {
        const val TAG = "PlacementHalo"
        const val BORDER_WIDTH_M = 0.025f
        const val HEIGHT_M = 0.004f
        const val CENTER_Y = 0.002f
    }
}
