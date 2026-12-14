package com.example.spaceprogramhello.spatial

import android.util.Log
import com.pico.spatial.core.lifecycle.Cancellable
import com.pico.spatial.core.math.Transform
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.core.math.Vector4
import com.pico.spatial.sense.base.Anchor
import com.pico.spatial.sense.base.AnchorUpdate
import com.pico.spatial.sense.base.AnchorUpdateSubscriber
import com.pico.spatial.sense.base.SemanticLabelType
import com.pico.spatial.sense.base.TrackingState
import com.pico.spatial.sense.mesh.MeshAnchor
import com.pico.spatial.sense.mesh.MeshTrackingManager
import com.pico.spatial.sense.plane.PlaneAnchor
import com.pico.spatial.sense.plane.PlaneTrackingManager
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * One instance per Stage owner. The caller owns `com.picovr.permission.SPATIAL_DATA` and calls
 * [track] only while granted and in Full Space, cancelling it when leaving that lifecycle.
 *
 * [snapshots] stays empty until real geometry arrives and clears when tracking ends. It is safe
 * to read its current value directly in the drag path; queries never access the SDK.
 */
internal class LiveRoomObstacleSource(private val stageFloorY: Float? = 0f) {
    private val session = Mutex()
    private val current = MutableStateFlow(LiveRoomObstacleSnapshot.EMPTY)
    val snapshots: StateFlow<LiveRoomObstacleSnapshot> = current.asStateFlow()

    suspend fun track(): Unit = withContext(Dispatchers.Main.immediate) {
        session.withLock {
            var mesh = emptyList<RoomObstacleGeometry>()
            var planes = emptyList<RoomObstacleGeometry>()
            fun publish() {
                current.value = if (mesh.isEmpty() && planes.isEmpty()) {
                    LiveRoomObstacleSnapshot.EMPTY
                } else {
                    LiveRoomObstacleSnapshot(mesh + planes)
                }
            }
            try {
                coroutineScope {
                    launch {
                        trackProvider(
                            name = "mesh",
                            state = { MeshTrackingManager.state },
                            subscribe = MeshTrackingManager::subscribeAnchorUpdate,
                            start = MeshTrackingManager::start,
                            stop = MeshTrackingManager::stop,
                            load = MeshTrackingManager::loadAllAnchors,
                            id = MeshAnchor::anchorUUID,
                            geometry = { anchor ->
                                val semantics = anchor.semantics
                                geometry(anchor.transform, anchor.vertices, anchor.indices) { i ->
                                    semantics.getOrNull(i).collisionLabel()
                                }
                            },
                            publish = { mesh = it; publish() },
                        )
                    }
                    launch {
                        trackProvider(
                            name = "plane",
                            state = { PlaneTrackingManager.state },
                            subscribe = PlaneTrackingManager::subscribeAnchorUpdate,
                            start = PlaneTrackingManager::start,
                            stop = PlaneTrackingManager::stop,
                            load = PlaneTrackingManager::loadAllAnchors,
                            id = PlaneAnchor::anchorUUID,
                            geometry = { anchor ->
                                val semantic = anchor.semantics.collisionLabel()
                                if (semantic == RoomObstacleLabel.FLOOR || semantic == RoomObstacleLabel.OPENING ||
                                    semantic == RoomObstacleLabel.HUMAN
                                ) null else geometry(anchor.transform, anchor.vertices, anchor.indices) { semantic }
                            },
                            publish = { planes = it; publish() },
                        )
                    }
                }
            } finally {
                current.value = LiveRoomObstacleSnapshot.EMPTY
            }
        }
    }

    private fun geometry(
        transform: Transform,
        vertices: List<Vector3>,
        indices: List<Int>,
        labelAt: (Int) -> RoomObstacleLabel,
    ): RoomObstacleGeometry? {
        if (indices.size < 3 || vertices.size < 3) return null
        val stageVertices = meshVerticesInStage(transform, vertices)
        return RoomObstacleGeometry.build(stageVertices, indices, stageFloorY, labelAt)
    }

    private suspend fun <A : Anchor> trackProvider(
        name: String,
        state: () -> TrackingState,
        subscribe: (AnchorUpdateSubscriber<A>) -> Cancellable,
        start: () -> Unit,
        stop: () -> Unit,
        load: suspend () -> Array<A>,
        id: (A) -> UUID,
        geometry: (A) -> RoomObstacleGeometry?,
        publish: (List<RoomObstacleGeometry>) -> Unit,
    ) {
        val pending = AnchorMailbox<A>()
        var subscription: Cancellable? = null
        var startedHere = false
        try {
            // Register synchronously before start/load. Last event per UUID wins, including removals.
            subscription = subscribe(AnchorUpdateSubscriber { update ->
                when (update.event) {
                    AnchorUpdate.Event.ADDED, AnchorUpdate.Event.UPDATED ->
                        pending.offer(id(update.anchor), update.anchor)
                    AnchorUpdate.Event.REMOVED -> pending.offer(id(update.anchor), null)
                    AnchorUpdate.Event.LOADED, AnchorUpdate.Event.UNKNOWN -> Unit
                }
            })
            if (state() != TrackingState.RUNNING) {
                startedHere = true
                start()
            }
            val parts = LinkedHashMap<UUID, RoomObstacleGeometry>()
            var inRunningEpoch = false
            fun clearEpoch() {
                if (!inRunningEpoch) return
                inRunningEpoch = false
                pending.drain()
                parts.clear()
                publish(emptyList())
            }
            while (true) {
                currentCoroutineContext().ensureActive()
                if (state() != TrackingState.RUNNING) {
                    clearEpoch()
                    delay(STATE_POLL_MS)
                    continue
                }
                val batch = LinkedHashMap<UUID, A?>()
                if (!inRunningEpoch) {
                    inRunningEpoch = true
                    // The initial load may race live events; overlay all queued deltas after it.
                    withTimeoutOrNull(INITIAL_LOAD_TIMEOUT_MS) { load() }?.forEach { batch[id(it)] = it }
                }
                batch.putAll(pending.drain())
                if (batch.isNotEmpty()) {
                    val built = withContext(Dispatchers.Default) {
                        batch.mapValues { (_, anchor) ->
                            ensureActive()
                            anchor?.let { geometry(it) }
                        }
                    }
                    if (state() != TrackingState.RUNNING) {
                        clearEpoch()
                        continue
                    }
                    for ((key, part) in built) {
                        if (part == null) parts.remove(key) else parts[key] = part
                    }
                    // Don't publish work that was removed while its tree was being built.
                    for (key in pending.removedKeys()) parts.remove(key)
                    publish(parts.values.toList())
                }
                // Bound rebuild frequency during scans without dropping the latest per-anchor events.
                if (withTimeoutOrNull(STATE_POLL_MS) { pending.changed.receive() } != null) delay(COALESCE_MS)
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (unavailable: Exception) {
            // Independent provider failure (including revoked permission) is neutral for collision.
            Log.d(TAG, "Live $name tracking unavailable", unavailable)
        } finally {
            publish(emptyList())
            try {
                subscription?.cancel()
            } catch (unavailable: Exception) {
                Log.d(TAG, "Unable to unsubscribe live $name tracking", unavailable)
            }
            if (startedHere) {
                try {
                    stop()
                } catch (unavailable: Exception) {
                    Log.d(TAG, "Unable to stop live $name tracking", unavailable)
                }
            }
        }
    }

    private class AnchorMailbox<A> {
        val changed = Channel<Unit>(Channel.CONFLATED)
        private var changes = LinkedHashMap<UUID, A?>()

        fun offer(id: UUID, anchor: A?) {
            synchronized(this) { changes[id] = anchor }
            changed.trySend(Unit)
        }

        fun drain(): Map<UUID, A?> = synchronized(this) {
            val batch = changes
            changes = LinkedHashMap()
            batch
        }

        fun removedKeys(): List<UUID> = synchronized(this) {
            changes.entries.mapNotNull { (key, anchor) -> key.takeIf { anchor == null } }
        }
    }

    private companion object {
        const val TAG = "LiveRoomObstacles"
        const val STATE_POLL_MS = 250L
        const val COALESCE_MS = 45L
        const val INITIAL_LOAD_TIMEOUT_MS = 2_000L
    }
}

internal fun meshVerticesInStage(transform: Transform, vertices: List<Vector3>): List<RoomObstaclePoint> {
    val stageFromAnchor = transform.toMatrix4()
    return vertices.map { local ->
        // Anchor-local points (w=1) receive scale, full rotation, and translation exactly once.
        val stage = stageFromAnchor * Vector4(local.x, local.y, local.z, 1f)
        RoomObstaclePoint(stage.x.toDouble(), stage.y.toDouble(), stage.z.toDouble())
    }
}

private fun SemanticLabelType?.collisionLabel(): RoomObstacleLabel = when (this) {
    null, SemanticLabelType.UNKNOWN -> RoomObstacleLabel.UNKNOWN
    SemanticLabelType.FLOOR -> RoomObstacleLabel.FLOOR
    SemanticLabelType.OPENING -> RoomObstacleLabel.OPENING
    SemanticLabelType.HUMAN -> RoomObstacleLabel.HUMAN
    else -> RoomObstacleLabel.SOLID
}
