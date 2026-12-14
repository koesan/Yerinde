package com.example.spaceprogramhello.spatial

import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import com.example.spaceprogramhello.data.Product
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.OpacityControllerComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.Vector3
import kotlinx.coroutines.Job
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Result of checking an item's pose against placed items and any registered room geometry. */
enum class Fit {
    /** No overlap with known geometry. */
    CLEAR,

    /** Overlaps known geometry or leaves the bounds of a registered room. */
    BLOCKED,

    /** No fit result available. */
    UNKNOWN,
}

/**
 * Owns the placed furniture and all placement rules:
 * - floor items are locked to `y = 0` and only slide along X/Z;
 * - surface items sit on the nearest table under them, or on the floor if there is none;
 * - rotation is yaw (+Y) only;
 * - every pose change is checked against other items and any registered room.
 */
class FurnitureScene(private val host: SceneHost) {
    /** Occupancy for the active, registered room only; placed item checks are independent. */
    @Volatile var engine: OccupancyCollisionEngine? = null
        private set
    private var liveRoom = LiveRoomObstacleSnapshot.EMPTY

    private val placed = mutableStateListOf<PlacedItem>()
    private val exiting = mutableSetOf<PlacedItem>()
    private val finishRequests = FinishRequests()
    private val promotions = mutableMapOf<String, Job>()
    internal var placementGeneration = 0L
        private set
    private var serial = 0
    private var spawnCursor = 0

    val items: List<PlacedItem> get() = placed

    /** Floor-plane height in static world/stage coordinates (meters). Defaults to Stage ground y = 0. */
    var floorY: Float = 0f
        private set

    /** Selected / last-touched item; target of [rotateBy] and [adjustElevation]. */
    var active: PlacedItem? by mutableStateOf(null)
        private set

    /** Updates the Stage floor plane reference height while keeping placed items snapped accurately. */
    fun setFloorY(newFloorY: Float) {
        if (!newFloorY.isFinite() || newFloorY == floorY) return
        floorY = newFloorY
        placed.filter { it.supporter == null }.forEach { item ->
            item.y = floorBaseY(item) + item.elevationOffsetM
            item.applyTransform()
            syncDependentsHeight(item)
        }
        active?.let(::settle)
    }

    /** Adjusts the vertical elevation offset of [item] in meters, carrying any resting surface items. */
    fun adjustElevation(item: PlacedItem, deltaM: Float): Fit {
        active = item
        if (!deltaM.isFinite()) return settle(item)
        item.elevationOffsetM = (item.elevationOffsetM + deltaM).coerceIn(MIN_ELEVATION_M, MAX_ELEVATION_M)
        applyRestingHeight(item)
        item.applyTransform()
        syncDependentsHeight(item)
        return settle(item)
    }

    /** Resets [item] flush onto the floor plane (or supporting table) with zero elevation offset. */
    fun resetElevation(item: PlacedItem): Fit {
        active = item
        item.elevationOffsetM = 0f
        applyRestingHeight(item)
        item.applyTransform()
        syncDependentsHeight(item)
        return settle(item)
    }

    fun nextName(product: Product): String = "$NAME_PREFIX${product.id}#${serial++}"

    /** Finds the item for a drag target (the drag gives us the entity, we look it up by name). */
    fun find(entity: Entity): PlacedItem? {
        placed.firstOrNull { it.entity === entity }?.let { return it }
        val name = runCatching { entity.getName() }.getOrNull() ?: return null
        return placed.firstOrNull { it.name == name }
    }

    fun select(item: PlacedItem): Fit? {
        if (item !in placed) return null
        active = item
        return settle(item)
    }

    /** Adds [item] at a sensible start pose, makes it active, and returns its fit. */
    fun add(item: PlacedItem): Fit {
        if (item.product.isSurfaceItem) spawnSurfaceItem(item) else spawnFloorItem(item)
        host.lockWorldRoot()
        host.add(item.entity)
        item.applyTransform()
        placed += item
        active = item
        return settle(item)
    }

    /**
     * Adds [item] at an AI-proposed pose `(x, z, yawRad)`. Floor items snap flush to the floor
     * plane and are nudged to the nearest collision-free spot if the real model bounds disagree
     * with the proposal; surface items snap onto the table beneath them. The item becomes active;
     * use [showFits] to color the footprint frames of a whole batch afterwards.
     */
    fun addAt(item: PlacedItem, x: Float, z: Float, yawRad: Float): Fit {
        require(x.isFinite() && z.isFinite() && yawRad.isFinite()) { "Invalid placement pose" }
        item.x = x
        item.z = z
        item.yaw = wrapAngle(yawRad)
        if (item.product.isSurfaceItem) snapToSupport(item) else {
            item.supporter = null
            item.y = floorBaseY(item) + item.elevationOffsetM
        }
        if (!item.product.isSurfaceItem) nudgeToFreeSpot(item)
        host.lockWorldRoot()
        host.add(item.entity)
        item.applyTransform()
        placed += item
        active = item
        return settle(item)
    }

    /** Colors each footprint frame in [batch] by its own fit; every other item goes idle. */
    fun showFits(batch: Collection<PlacedItem>) {
        placed.forEach {
            it.halo.state =
                if (it !in batch) {
                    HaloState.IDLE
                } else {
                    when (fitOf(it)) {
                        Fit.CLEAR -> HaloState.CLEAR
                        Fit.BLOCKED -> HaloState.BLOCKED
                        Fit.UNKNOWN -> HaloState.IDLE
                    }
                }
        }
    }

    /** Pose + collision state of every placed item, for the AI advisor. */
    fun snapshot(): List<PlacedState> =
        placed.map {
            PlacedState(
                productId = it.product.id,
                name = it.name,
                x = it.x,
                y = it.y,
                z = it.z,
                yawDeg = Math.toDegrees(it.yaw.toDouble()).toFloat(),
                fit = fitOf(it),
            )
        }

    /** Rings of candidate offsets around the requested spot; the first collision-free one wins. */
    private fun nudgeToFreeSpot(item: PlacedItem) {
        if (!blockedAt(item, item.x, item.y, item.z, item.yaw)) return
        val x0 = item.x
        val z0 = item.z
        for (ring in 1..NUDGE_RINGS) {
            val r = ring * NUDGE_STEP_M
            for (a in 0 until NUDGE_ANGLES) {
                val ang = (2 * PI * a / NUDGE_ANGLES).toFloat()
                val nx = x0 + r * cos(ang)
                val nz = z0 + r * sin(ang)
                if (!blockedAt(item, nx, item.y, nz, item.yaw)) {
                    item.x = nx
                    item.z = nz
                    return
                }
            }
        }
    }

    /**
     * Slides [item] by `(dx, dz)` meters on the horizontal plane. Height is never taken from the
     * drag: floor items stay at `y = 0`, surface items snap to the table below (or the floor).
     */
    fun dragBy(item: PlacedItem, dx: Float, dz: Float): Fit {
        active = item
        if (!(item.x + dx).isFinite() || !(item.z + dz).isFinite()) return settle(item)
        item.x += dx
        item.z += dz
        if (item.product.isSurfaceItem) snapToSupport(item) else item.y = floorBaseY(item) + item.elevationOffsetM
        item.applyTransform()
        dependentsOf(item).forEach {
            it.x += dx
            it.z += dz
            it.y = heightOn(it, item) + it.elevationOffsetM
            it.applyTransform()
        }
        return settle(item)
    }

    /** Rotates [item] by [deltaRad] about +Y only, carrying anything resting on it. */
    fun rotateBy(item: PlacedItem, deltaRad: Float): Fit {
        active = item
        if (!deltaRad.isFinite()) return settle(item)
        item.yaw = wrapAngle(item.yaw + deltaRad)
        item.applyTransform()
        val c = cos(deltaRad)
        val s = sin(deltaRad)
        dependentsOf(item).forEach {
            val ox = it.x - item.x
            val oz = it.z - item.z
            it.x = item.x + ox * c + oz * s
            it.z = item.z - ox * s + oz * c
            it.yaw = wrapAngle(it.yaw + deltaRad)
            it.applyTransform()
        }
        return settle(item)
    }

    /** Checks [item], then recolors every footprint frame: only the active item shows its fit. */
    private fun settle(item: PlacedItem): Fit {
        val fit = fitOf(item)
        refreshHalos(item, fit)
        return fit
    }

    private fun refreshHalos(activeItem: PlacedItem?, fit: Fit) {
        placed.forEach {
            it.halo.state =
                when {
                    it !== activeItem -> HaloState.IDLE
                    fit == Fit.CLEAR -> HaloState.CLEAR
                    fit == Fit.BLOCKED -> HaloState.BLOCKED
                    else -> HaloState.IDLE
                }
        }
    }

    /** Replaces or clears room occupancy when its registration changes. */
    fun attachEngine(newEngine: OccupancyCollisionEngine?) {
        engine = newEngine
        active?.let(::settle)
    }

    internal fun attachLiveRoom(snapshot: LiveRoomObstacleSnapshot) {
        liveRoom = snapshot
        if (engine == null) active?.let(::settle)
    }

    /** Checks an item and anything it carries against placed items and the registered room. */
    fun fitOf(item: PlacedItem): Fit {
        if (blockedAt(item, item.x, item.y, item.z, item.yaw)) return Fit.BLOCKED
        if (placed.any { it.supporter === item && blockedAt(it, it.x, it.y, it.z, it.yaw) }) {
            return Fit.BLOCKED
        }
        return Fit.CLEAR
    }

    private fun blockedAt(item: PlacedItem, x: Float, y: Float, z: Float, yaw: Float): Boolean {
        val bounds = UprightItemBounds.at(item.box, x, y, z, yaw) ?: return true
        if (engine?.collides(item.box, x, y, z, yaw)
                ?: liveRoom.collides(item.box, x, y, z, yaw)) return true
        return placed.any { other ->
            if (other === item) return@any false
            val otherBounds = UprightItemBounds.at(other.box, other.x, other.y, other.z, other.yaw)
            otherBounds != null && bounds.overlaps(otherBounds)
        }
    }

    internal fun beginFinishRequest(item: PlacedItem): FinishRequests.Ticket? =
        if (item in placed) finishRequests.begin(item.name) else null

    internal fun targetFor(ticket: FinishRequests.Ticket): PlacedItem? =
        if (finishRequests.isCurrent(ticket)) placed.firstOrNull { it.name == ticket.name } else null

    internal fun endFinishRequest(ticket: FinishRequests.Ticket) = finishRequests.finish(ticket)

    internal fun trackPromotion(name: String, request: Job) {
        promotions.put(name, request)?.cancel()
    }

    internal fun releasePromotion(name: String, request: Job?) {
        if (promotions[name] === request) promotions.remove(name)
    }

    internal fun cancelPromotion(name: String) {
        promotions.remove(name)?.cancel()
    }

    /** Commits a fully loaded visual at the item's latest pose. Never inserts a stale/deleted item. */
    internal fun replaceFinish(original: PlacedItem, replacement: PlacedItem): Boolean {
        val index = placed.indexOf(original)
        if (index < 0) return false
        require(original.name == replacement.name)
        require(replacement !in placed)
        replacement.x = original.x
        replacement.z = original.z
        replacement.yaw = original.yaw
        replacement.elevationOffsetM = original.elevationOffsetM
        replacement.supporter = original.supporter
        applyRestingHeight(replacement)
        replacement.halo.state = original.halo.state
        host.lockWorldRoot()
        host.add(replacement.entity)
        replacement.applyTransform()
        placed[index] = replacement
        if (active === original) active = replacement
        val carried = dependentsOf(original)
        carried.forEach {
            if (replacement.product.isTable &&
                replacement.box.containsFootprint(it.x, it.z, replacement.x, replacement.z, replacement.yaw)
            ) {
                it.supporter = replacement
                it.y = heightOn(it, replacement) + it.elevationOffsetM
            } else {
                snapToSupport(it)
            }
            it.applyTransform()
        }
        host.remove(original.entity)
        original.entity.destroy()
        // Updating the visual must not clear other items' displayed batch fit results.
        (carried + replacement + listOfNotNull(active)).distinct().forEach { item ->
            if (item === active || item.halo.state != HaloState.IDLE) {
                item.halo.state = when (fitOf(item)) {
                    Fit.CLEAR -> HaloState.CLEAR
                    Fit.BLOCKED -> HaloState.BLOCKED
                    Fit.UNKNOWN -> HaloState.IDLE
                }
            }
        }
        return true
    }

    /** Removes the logical item immediately and keeps its non-interactive visual alive briefly. */
    suspend fun remove(item: PlacedItem): Boolean {
        if (!placed.unregisterPlacement(item) { removed ->
                dependentsOf(removed).forEach {
                    snapToSupport(it)
                    it.applyTransform()
                }
            }) return false
        finishRequests.remove(item.name)
        cancelPromotion(item.name)
        if (active === item) active = null
        exiting += item
        Log.i("YerindeCatalog", "Removing ${item.name}; ${placed.size} remain")
        active?.let(::settle)
        try {
            item.entity.components.remove(InteractableComponent::class.java)
            item.entity.components.remove(CollisionComponent::class.java)
            val transform = item.entity.components[TransformComponent::class.java]
            val opacity = OpacityControllerComponent().also { item.entity.components.set(it) }
            val start = withFrameNanos { it }
            do {
                val elapsed = withFrameNanos { it } - start
                if (item !in exiting) break
                val frame = RemovalFrame.at(elapsed)
                transform?.setScaleVector(Vector3(frame.scale, frame.scale, frame.scale))
                opacity.opacity = frame.opacity
            } while (elapsed < RemovalFrame.DURATION_NANOS)
        } finally {
            destroyExit(item)
        }
        return true
    }

    private fun destroyExit(item: PlacedItem) {
        if (!exiting.remove(item)) return
        host.remove(item.entity)
        item.entity.destroy()
        Log.i("YerindeCatalog", "Removed ${item.name}")
    }

    fun clear() {
        placementGeneration++
        finishRequests.clear()
        val jobs = promotions.values.toList()
        promotions.clear()
        jobs.forEach { it.cancel() }
        placed.forEach {
            host.remove(it.entity)
            it.entity.destroy()
        }
        exiting.toList().forEach(::destroyExit)
        placed.clear()
        active = null
        spawnCursor = 0
    }

    // --- spawn placement -------------------------------------------------------------------

    /** First collision-free slot of a small grid, starting after the previous spawn. */
    private fun spawnFloorItem(item: PlacedItem) {
        val baseY = floorBaseY(item) + item.elevationOffsetM
        val start = spawnCursor++
        var chosen = SPAWN_SLOTS[start % SPAWN_SLOTS.size]
        for (n in SPAWN_SLOTS.indices) {
            val slot = SPAWN_SLOTS[(start + n) % SPAWN_SLOTS.size]
            if (!blockedAt(item, slot.first, baseY, slot.second, 0f)) {
                chosen = slot
                break
            }
        }
        item.supporter = null
        item.x = chosen.first
        item.y = baseY
        item.z = chosen.second
    }

    /** Puts the item on the table nearest to the default spawn point, else on the floor. */
    private fun spawnSurfaceItem(item: PlacedItem) {
        val table =
            placed
                .filter { it.product.isTable }
                .minByOrNull { sq(it.x - SPAWN_X) + sq(it.z - SPAWN_Z) }
        if (table == null) {
            spawnFloorItem(item)
        } else {
            // Spread successive items on the same table a little so they do not stack exactly.
            val onTable = placed.count { it.supporter === table }
            item.x = table.x + (onTable % 3 - 1) * 0.15f
            item.z = table.z
        }
        snapToSupport(item)
    }

    /** Resolves which table (if any) is under [item] and sets its height accordingly. */
    private fun snapToSupport(item: PlacedItem) {
        val support =
            placed.firstOrNull {
                it !== item &&
                    it.product.isTable &&
                    it.box.containsFootprint(item.x, item.z, it.x, it.z, it.yaw)
            }
        item.supporter = support
        applyRestingHeight(item)
    }

    /** World Y that plants [item]'s lowest visual point flush on [floorY]. */
    private fun floorBaseY(item: PlacedItem): Float = floorY - item.box.bottom

    private fun applyRestingHeight(item: PlacedItem) {
        val support = item.supporter
        val baseY = if (support == null) floorBaseY(item) else heightOn(item, support)
        item.y = baseY + item.elevationOffsetM
    }

    private fun syncDependentsHeight(item: PlacedItem) {
        dependentsOf(item).forEach {
            it.y = heightOn(it, item) + it.elevationOffsetM
            it.applyTransform()
        }
    }

    private fun heightOn(item: PlacedItem, table: PlacedItem): Float =
        table.topY - item.box.bottom

    private fun dependentsOf(item: PlacedItem): List<PlacedItem> =
        placed.filter { it.supporter === item }

    private fun wrapAngle(a: Float): Float {
        val twoPi = (2 * PI).toFloat()
        val r = a % twoPi
        return if (r < 0f) r + twoPi else r
    }

    private fun sq(v: Float) = v * v

    companion object {
        const val NAME_PREFIX = "furniture:"
        const val ELEVATION_STEP_M = 0.05f
        const val MIN_ELEVATION_M = -0.30f
        const val MAX_ELEVATION_M = 1.50f

        private const val SPAWN_X = 0f
        private const val SPAWN_Z = -2f
        private const val SLOT_STEP_X = 1.1f

        private const val NUDGE_STEP_M = 0.05f
        private const val NUDGE_RINGS = 12
        private const val NUDGE_ANGLES = 16

        /** x offsets 0, +1.1, -1.1, +2.2, … across rows at several depths, in room coordinates. */
        private val SPAWN_SLOTS: List<Pair<Float, Float>> =
            listOf(-2f, -1f, 0f, 1f, 2f, 3f).flatMap { z ->
                (0 until 7).map { n ->
                    val k = (n + 1) / 2
                    val x = if (n == 0) 0f else if (n % 2 == 1) k * SLOT_STEP_X else -k * SLOT_STEP_X
                    x to z
                }
            }
    }
}
