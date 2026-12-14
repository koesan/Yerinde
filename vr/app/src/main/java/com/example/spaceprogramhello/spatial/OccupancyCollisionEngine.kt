package com.example.spaceprogramhello.spatial

import com.example.spaceprogramhello.data.OccupancyGrid
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin

/**
 * Collision test between a stage-space item and a registered room's voxel occupancy grid.
 *
 * Voxel `(i, j, k)` (x, y, z) lives at flat index `(i * ny + j) * nz + k` (C-order); `1` = solid.
 * Voxel centers are at `origin + (index + 0.5) * voxelSize`.
 *
 * Immutable and thread-safe: the grid is only read.
 *
 * @param floorClearanceM voxels whose centers lie below this map-local height are ignored, so scan
 *   noise at floor level never makes floor-standing furniture "collide with the floor".
 * @param mapInStage the same map transform used to place the registered room geometry. Identity is
 *   appropriate for queries already in map coordinates, not for unregistered environments.
 */
class OccupancyCollisionEngine(
    private val grid: OccupancyGrid,
    private val floorClearanceM: Float = DEFAULT_FLOOR_CLEARANCE_M,
    private val mapInStage: RoomMapTransform = RoomMapTransform.IDENTITY,
) {
    private val spec = grid.spec
    private val voxel = spec.voxelSizeM
    private val ox = spec.origin.x
    private val oy = spec.origin.y
    private val oz = spec.origin.z
    private val nx = grid.nx
    private val ny = grid.ny
    private val nz = grid.nz
    private val data = grid.voxels

    /**
     * Returns true if [box], placed with its entity origin at `(x, y, z)` and rotated [yaw] radians
     * about +Y, overlaps a solid voxel or leaves the scanned volume.
     *
     * Only voxels whose centers fall inside the box's rotated axis-aligned bound are visited, and
     * each is tested against the exact oriented box. The search exits on the first solid hit.
     *
     * Complexity, with `V_item = (bound volume) / voxel^3` the number of voxels in the item's
     * rotated AABB:
     * - Time: `O(V_item)` worst case; `O(1)` for the bounds rejection. It never depends on the grid
     *   size `nx * ny * nz` — the full room is never scanned.
     * - Space: `O(1)` — no allocation, just a few locals.
     */
    fun collides(box: ItemBox, x: Float, y: Float, z: Float, yaw: Float): Boolean {
        if (!box.isUsable || !x.isFinite() || !y.isFinite() || !z.isFinite() || !yaw.isFinite()) return true
        val mapYaw = yaw - mapInStage.yawInStage
        val c = cos(mapYaw)
        val s = sin(mapYaw)

        // Convert the item pose into map coordinates before testing voxel indices and floor height.
        val wcx = mapInStage.mapX(x, z) + c * box.cx + s * box.cz
        val wcy = mapInStage.mapY(y) + box.cy
        val wcz = mapInStage.mapZ(x, z) - s * box.cx + c * box.cz
        if (!wcx.isFinite() || !wcy.isFinite() || !wcz.isFinite()) return true

        // Half extents of the rotated box's axis-aligned bound.
        val ex = abs(c) * box.hx + abs(s) * box.hz
        val ez = abs(s) * box.hx + abs(c) * box.hz
        val ey = box.hy

        val minX = wcx - ex
        val maxX = wcx + ex
        val minY = wcy - ey
        val maxY = wcy + ey
        val minZ = wcz - ez
        val maxZ = wcz + ez

        // Anything outside the scanned volume is outside the room => blocked.
        if (
            minX < ox || maxX > ox + nx * voxel ||
                minY < oy || maxY > oy + ny * voxel ||
                minZ < oz || maxZ > oz + nz * voxel
        ) {
            return true
        }

        // Voxel index ranges whose centers fall within [min, max].
        val iLo = ceil((minX - ox) / voxel - 0.5f).toInt().coerceAtLeast(0)
        val iHi = floor((maxX - ox) / voxel - 0.5f).toInt().coerceAtMost(nx - 1)
        val jLo = ceil((minY - oy) / voxel - 0.5f).toInt().coerceAtLeast(0)
        val jHi = floor((maxY - oy) / voxel - 0.5f).toInt().coerceAtMost(ny - 1)
        val kLo = ceil((minZ - oz) / voxel - 0.5f).toInt().coerceAtLeast(0)
        val kHi = floor((maxZ - oz) / voxel - 0.5f).toInt().coerceAtMost(nz - 1)

        for (i in iLo..iHi) {
            val px = ox + (i + 0.5f) * voxel
            val dx = px - wcx
            for (k in kLo..kHi) {
                val pz = oz + (k + 0.5f) * voxel
                val dz = pz - wcz
                // Footprint test once per (i, k) column: offset from the box center rotated back
                // into the item's local frame (inverse yaw).
                val lx = c * dx - s * dz
                val lz = s * dx + c * dz
                if (abs(lx) > box.hx || abs(lz) > box.hz) continue

                // Walk the column; y-range is already exactly the box's vertical extent.
                var index = (i * ny + jLo) * nz + k
                for (j in jLo..jHi) {
                    if (data[index].toInt() != 0) {
                        val py = oy + (j + 0.5f) * voxel
                        if (py >= floorClearanceM) return true
                    }
                    index += nz
                }
            }
        }
        return false
    }

    companion object {
        /** Map-local height below which voxel hits are treated as floor and ignored. */
        const val DEFAULT_FLOOR_CLEARANCE_M = 0.06f
    }
}
