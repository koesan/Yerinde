package com.example.spaceprogramhello.ai

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RoomInfo
import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import com.example.spaceprogramhello.spatial.PlacedState
import kotlin.math.floor
import kotlin.math.max

/**
 * Coarse map of the open floor, built once per question with the real [OccupancyCollisionEngine].
 *
 * Every [STEP_M] cell inside the room bounds is probed with a small standing column; a cell is free
 * if the column hits nothing and no placed floor item covers it.
 */
class FloorScan(
    val room: RoomInfo,
    engine: OccupancyCollisionEngine,
    catalog: List<Product>,
    placed: List<PlacedState>,
) {
    private val minX = room.bounds.min.x + EDGE_M
    private val minZ = room.bounds.min.z + EDGE_M
    private val cols = max(1, floor((room.bounds.max.x - EDGE_M - minX) / STEP_M).toInt() + 1)
    private val rows = max(1, floor((room.bounds.max.z - EDGE_M - minZ) / STEP_M).toInt() + 1)
    private val free = BooleanArray(cols * rows)

    /** Room center on the floor plane; layouts prefer to face it. */
    val centerX = (room.bounds.min.x + room.bounds.max.x) / 2f
    val centerZ = (room.bounds.min.z + room.bounds.max.z) / 2f

    init {
        val byId = catalog.associateBy { it.id }
        val covered =
            placed.filter { !it.isSupported }.mapNotNull { p ->
                byId[p.productId]?.let {
                    Rect2D(p.x, p.z, it.widthM / 2f, it.depthM / 2f, PlacementValidator.rad(p.yawDeg))
                }
            }
        for (i in 0 until cols) for (k in 0 until rows) {
            val x = cellX(i)
            val z = cellZ(k)
            free[i * rows + k] =
                !engine.collides(PROBE, x, 0f, z, 0f) && covered.none { it.contains(x, z) }
        }
    }

    /** Number of cells inside the room bounds. */
    val totalCells: Int get() = cols * rows

    /** Number of open cells. */
    val freeCells: Int get() = free.count { it }

    /** Open fraction `0..1` of the floor. */
    val freeFraction: Float get() = freeCells.toFloat() / totalCells

    /** Approximate open floor area in square meters. */
    val freeAreaM2: Float get() = freeCells * STEP_M * STEP_M

    /** Every scanned cell center `(x, z)` that is open, in a stable order. */
    fun freeCenters(): List<Pair<Float, Float>> =
        buildList {
            for (i in 0 until cols) for (k in 0 until rows) {
                if (free[i * rows + k]) add(cellX(i) to cellZ(k))
            }
        }

    /** Open spots with the most open floor around them (radius [CLEARANCE_CELLS]), best first. */
    fun widestOpenAreas(count: Int): List<Pair<Float, Float>> {
        val scored = mutableListOf<Triple<Float, Float, Int>>()
        for (i in 0 until cols) for (k in 0 until rows) {
            if (!free[i * rows + k]) continue
            var n = 0
            for (di in -CLEARANCE_CELLS..CLEARANCE_CELLS) for (dk in -CLEARANCE_CELLS..CLEARANCE_CELLS) {
                val ii = i + di
                val kk = k + dk
                if (ii in 0 until cols && kk in 0 until rows && free[ii * rows + kk]) n++
            }
            scored += Triple(cellX(i), cellZ(k), n)
        }
        val picked = mutableListOf<Triple<Float, Float, Int>>()
        for (c in scored.sortedByDescending { it.third }) {
            // Keep hints spread out: skip spots within 1.5 m of an already picked one.
            if (picked.none { sq(it.first - c.first) + sq(it.second - c.second) < MIN_SPREAD_M2 }) picked += c
            if (picked.size >= count) break
        }
        return picked.map { it.first to it.second }
    }

    /** True if the cell containing `(x, z)` is open. */
    fun isFree(x: Float, z: Float): Boolean {
        val i = ((x - minX) / STEP_M + 0.5f).toInt().coerceIn(0, cols - 1)
        val k = ((z - minZ) / STEP_M + 0.5f).toInt().coerceIn(0, rows - 1)
        return free[i * rows + k]
    }

    private fun cellX(i: Int) = minX + i * STEP_M

    private fun cellZ(k: Int) = minZ + k * STEP_M

    private fun sq(v: Float) = v * v

    companion object {
        const val STEP_M = 0.25f
        private const val EDGE_M = 0.1f
        private const val CLEARANCE_CELLS = 4
        private const val MIN_SPREAD_M2 = 2.25f

        /** 50 x 50 cm column, 1 m tall: roughly the smallest piece of furniture. */
        private val PROBE = ItemBox(0f, 0.5f, 0f, 0.25f, 0.5f, 0.25f)
    }
}
