package com.example.spaceprogramhello.ai

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RoomInfo
import com.example.spaceprogramhello.spatial.ItemBox
import com.example.spaceprogramhello.spatial.OccupancyCollisionEngine
import com.example.spaceprogramhello.spatial.PlacedState
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

/** A table-like item that surface items can rest on: pose, top height and footprint. */
class TableSlot(val product: Product, val x: Float, val z: Float, val yawDeg: Float, val rect: Rect2D) {
    val topY: Float get() = product.heightM
}

/** Outcome of [PlacementValidator.validate]: verified proposals plus how many were moved or dropped. */
class ValidationResult(val accepted: List<PlacementProposal>, val snapped: Int, val dropped: Int)

/**
 * Turns any proposed coordinate (cloud or local) into one that is genuinely free.
 *
 * Each candidate is tested with the real [OccupancyCollisionEngine] (nominal catalog box, inflated by
 * [WALL_MARGIN_M]), kept inside the room bounds, and kept clear of already placed or already accepted
 * furniture. A proposal that fails is moved to the nearest free spot, or dropped. Accepted items are
 * remembered so later proposals cannot overlap them; surface items snap onto tables.
 */
class PlacementValidator(
    private val room: RoomInfo,
    private val engine: OccupancyCollisionEngine,
    catalog: List<Product>,
    placed: List<PlacedState>,
) {
    private val byId = catalog.associateBy { it.id }
    private val floorRects = mutableListOf<Rect2D>()
    private val tables = mutableListOf<TableSlot>()
    private val surfaceRects = mutableListOf<Pair<Float, Rect2D>>() // (height y, footprint)

    init {
        placed.forEach { p -> byId[p.productId]?.let { register(it, p.x, p.y, p.z, p.yawDeg) } }
    }

    /** Tables currently known: placed ones plus any accepted from earlier proposals. */
    val knownTables: List<TableSlot> get() = tables

    /** Checks and, if free, commits a floor placement. Returns the verified proposal or null. */
    fun tryPlaceFloor(product: Product, x: Float, z: Float, yawDeg: Float): PlacementProposal? {
        if (!fitsFloor(product, x, z, yawDeg)) return null
        register(product, x, 0f, z, yawDeg)
        return PlacementProposal(product.id, x, z, yawDeg)
    }

    /** Checks and, if free, commits a placement of [product] on top of [table]. */
    fun tryPlaceOnTable(product: Product, table: TableSlot, x: Float, z: Float, yawDeg: Float): PlacementProposal? {
        if (!fitsOnTable(product, table, x, z, yawDeg)) return null
        register(product, x, table.topY, z, yawDeg)
        return PlacementProposal(product.id, x, z, yawDeg, table.topY, table.product.id)
    }

    /** The table slot a verified proposal created (for stacking surface items onto it). */
    fun tableOf(proposal: PlacementProposal): TableSlot? =
        tables.firstOrNull { it.product.id == proposal.productId && it.x == proposal.x && it.z == proposal.z }

    /** True if [product] fits on the floor at `(x, z, yawDeg)` without touching walls or furniture. */
    fun fitsFloor(product: Product, x: Float, z: Float, yawDeg: Float): Boolean {
        if (!inBounds(x, z)) return false
        if (engine.collides(nominalBox(product), x, 0f, z, rad(yawDeg))) return false
        val r = footprint(product, x, z, yawDeg)
        return floorRects.none { it.overlaps(r) }
    }

    /** True if [product] sits fully inside [table]'s top, with free air above it, clear of other items. */
    fun fitsOnTable(product: Product, table: TableSlot, x: Float, z: Float, yawDeg: Float): Boolean {
        val r = footprint(product, x, z, yawDeg)
        if (!table.rect.containsRect(r)) return false
        if (engine.collides(nominalBox(product), x, table.topY, z, rad(yawDeg))) return false
        return surfaceRects.none { (y, other) -> kotlin.math.abs(y - table.topY) < 0.01f && other.overlaps(r) }
    }

    /**
     * Verifies [proposals]: floor items first so tables exist before the items that go on them.
     * Unknown products and proposals with no free spot nearby are dropped.
     */
    fun validate(proposals: List<PlacementProposal>): ValidationResult {
        val accepted = mutableListOf<PlacementProposal>()
        var snapped = 0
        var dropped = 0
        proposals.sortedBy { byId[it.productId]?.isSurfaceItem == true }.forEach { p ->
            val result = snap(p)
            if (result == null) {
                dropped++
            } else {
                if (kotlin.math.abs(result.x - p.x) > MOVED_EPS || kotlin.math.abs(result.z - p.z) > MOVED_EPS) snapped++
                accepted += result
            }
        }
        return ValidationResult(accepted, snapped, dropped)
    }

    /** Snaps one proposal to a verified spot (rounded to 1 cm / 1 deg) and commits it. */
    fun snap(p: PlacementProposal): PlacementProposal? {
        val product = byId[p.productId] ?: return null
        if (!p.x.isFinite() || !p.z.isFinite() || !p.yawDeg.isFinite()) return null
        val yaw = (((p.yawDeg.roundToInt() % 360) + 360) % 360).toFloat()
        val x = round2(p.x)
        val z = round2(p.z)
        if (product.isSurfaceItem) snapOnTable(product, x, z, yaw)?.let { return it }
        return snapOnFloor(product, x, z, yaw)
    }

    private fun snapOnFloor(product: Product, x: Float, z: Float, yaw: Float): PlacementProposal? {
        tryPlaceFloor(product, x, z, yaw)?.let { return it }
        for (ring in 1..SEARCH_RINGS) {
            val r = ring * SEARCH_STEP_M
            for (a in 0 until SEARCH_ANGLES) {
                val ang = (2 * PI * a / SEARCH_ANGLES).toFloat()
                tryPlaceFloor(product, round2(x + r * cos(ang)), round2(z + r * sin(ang)), yaw)?.let { return it }
            }
        }
        return null
    }

    private fun snapOnTable(product: Product, x: Float, z: Float, yaw: Float): PlacementProposal? {
        val nearest = tables.sortedBy { sq(it.x - x) + sq(it.z - z) }.take(NEAREST_TABLES)
        for (table in nearest) {
            // Candidate spots on the table top, closest to the request first.
            val c = cos(rad(table.yawDeg))
            val s = sin(rad(table.yawDeg))
            val spots = mutableListOf(x to z)
            var lx = -table.rect.hx
            while (lx <= table.rect.hx + 1e-4f) {
                var lz = -table.rect.hz
                while (lz <= table.rect.hz + 1e-4f) {
                    spots += round2(table.x + c * lx + s * lz) to round2(table.z - s * lx + c * lz)
                    lz += TABLE_STEP_M
                }
                lx += TABLE_STEP_M
            }
            spots.sortedBy { sq(it.first - x) + sq(it.second - z) }.forEach { (sx, sz) ->
                tryPlaceOnTable(product, table, sx, sz, yaw)?.let { return it }
            }
        }
        return null
    }

    private fun register(product: Product, x: Float, y: Float, z: Float, yawDeg: Float) {
        val rect = footprint(product, x, z, yawDeg, margin = 0f)
        if (y > SUPPORTED_MIN_Y) {
            surfaceRects += y to rect
        } else {
            floorRects += rect
            if (product.isTable) tables += TableSlot(product, x, z, yawDeg, rect)
        }
    }

    private fun inBounds(x: Float, z: Float): Boolean =
        x >= room.bounds.min.x && x <= room.bounds.max.x && z >= room.bounds.min.z && z <= room.bounds.max.z

    private fun footprint(p: Product, x: Float, z: Float, yawDeg: Float, margin: Float = 0f) =
        Rect2D(x, z, p.widthM / 2f + margin, p.depthM / 2f + margin, rad(yawDeg))

    companion object {
        /** Extra clearance around the catalog box when testing against walls and obstacles. */
        const val WALL_MARGIN_M = 0.02f

        private const val SUPPORTED_MIN_Y = 0.01f
        private const val MOVED_EPS = 0.015f
        private const val SEARCH_STEP_M = 0.1f
        private const val SEARCH_RINGS = 15
        private const val SEARCH_ANGLES = 16
        private const val TABLE_STEP_M = 0.1f
        private const val NEAREST_TABLES = 3

        /** Catalog-size collision box (origin at the base, centered), slightly inflated horizontally. */
        fun nominalBox(p: Product): ItemBox =
            ItemBox(
                0f, p.heightM / 2f, 0f,
                p.widthM / 2f + WALL_MARGIN_M, p.heightM / 2f, p.depthM / 2f + WALL_MARGIN_M,
            )

        fun rad(deg: Float): Float = Math.toRadians(deg.toDouble()).toFloat()

        private fun round2(v: Float): Float = (v * 100f).roundToInt() / 100f

        private fun sq(v: Float) = v * v
    }
}
