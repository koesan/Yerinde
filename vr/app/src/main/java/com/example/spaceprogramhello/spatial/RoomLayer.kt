package com.example.spaceprogramhello.spatial

import android.util.Log
import com.example.spaceprogramhello.data.OccupancyGrid
import com.example.spaceprogramhello.data.RoomInfo
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3

/**
 * The app-owned photogrammetry room preview, not the PICO passthrough/Emulator room.
 *
 * The mesh and occupancy grid share scan-local coordinates. Showing the loaded preview explicitly
 * places that room in the stage; it does not register it to any room visible behind it.
 */
class RoomLayer(private val host: SceneHost) {
    private var entity: Entity? = null
    private var loadedInfo: RoomInfo? = null
    private var loading = false
    private val mapInStage = RoomMapTransform.IDENTITY

    val isLoaded: Boolean get() = entity != null

    /** Visibility applied once the mesh has loaded; hidden until the user turns the scan on. */
    var isVisible: Boolean = false
        private set

    /**
     * Loads the surface mesh asynchronously and applies [EmulatorSafeMaterials] *before* it enters
     * the scene (PBR crashes the emulator's host GPU driver, 0xc0000005).
     */
    suspend fun load(info: RoomInfo) {
        if (entity != null || loading) return
        loading = true
        try {
            Log.i(TAG, "Loading room mesh ${info.surfaceUri}")
            val room = Entity.loadSuspend(info.surfaceUri)
            EmulatorSafeMaterials.applyIfNeeded(room)
            room.setName("room-surface")
            val origin = mapInStage.originInStage
            room.components.set(
                TransformComponent(
                    Vector3(origin.x, origin.y, origin.z),
                    Quat(Vector3(0f, 1f, 0f), mapInStage.yawInStage),
                    Vector3(1f, 1f, 1f),
                )
            )
            room.enabled = isVisible
            host.add(room)
            entity = room
            loadedInfo = info
            Log.i(TAG, "Room mesh added (visible=$isVisible)")
        } finally {
            loading = false
        }
    }

    fun setVisible(visible: Boolean) {
        isVisible = visible
        entity?.enabled = visible
    }

    /**
     * Supplies occupancy only for the corresponding visible, loaded room preview. The app has no
     * stage-space survey for the actual passthrough room and cannot reuse these obstacles there.
     */
    fun collisionEngine(grid: OccupancyGrid?): OccupancyCollisionEngine? {
        if (!isVisible || !isLoaded || grid == null || grid.spec != loadedInfo?.grid) return null
        return OccupancyCollisionEngine(grid, mapInStage = mapInStage)
    }

    private companion object {
        const val TAG = "YerindeCatalog"
    }
}
