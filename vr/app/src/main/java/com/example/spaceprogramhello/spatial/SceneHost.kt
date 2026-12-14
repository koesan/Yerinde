package com.example.spaceprogramhello.spatial

import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3

/**
 * Bridges Compose-driven code (button clicks, coroutines) to the static 3D world/room coordinate
 * root inside `SpatialView`.
 *
 * All placed furniture and scanned room geometry are parented strictly beneath a single static,
 * identity-transformed [worldRoot] entity (never under any camera-relative, head-locked, or HUD
 * panel container), so placed items remain locked in true 3D world space from every viewing angle.
 * Entities added before [bindWorldRoot] are queued and flushed once the root enters the scene.
 */
class SceneHost {
    private var worldRoot: Entity? = null
    private var addFn: ((Entity) -> Unit)? = null
    private var removeFn: ((Entity) -> Unit)? = null
    private val pending = mutableListOf<Entity>()

    /**
     * Binds this host to a dedicated static identity [root] entity owned by the Stage's
     * `SpatialViewContent`. Resets [root] to an exact identity transform so world coordinates of
     * child furniture and room scans match Stage space 1:1.
     */
    fun bindWorldRoot(root: Entity) {
        root.setName(WORLD_ROOT_NAME)
        root.components.set(TransformComponent(Vector3.ZERO, Quat.identity(), Vector3.ONE))
        worldRoot = root
        bind(
            add = { entity ->
                root.addChild(entity)
            },
            remove = { entity ->
                root.removeChild(entity)
            },
        )
    }

    fun bind(add: (Entity) -> Unit, remove: (Entity) -> Unit) {
        addFn = add
        removeFn = remove
        pending.forEach(add)
        pending.clear()
    }

    fun add(entity: Entity) {
        val fn = addFn
        if (fn != null) fn(entity) else pending += entity
    }

    fun remove(entity: Entity) {
        if (!pending.remove(entity)) removeFn?.invoke(entity)
    }

    /** Ensures the static world root stays at exact identity transform. */
    fun lockWorldRoot() {
        worldRoot?.components?.get(TransformComponent::class.java)?.apply {
            setPosition(Vector3.ZERO)
            setQuaternion(Quat.identity())
            setScaleVector(Vector3.ONE)
        }
    }

    companion object {
        const val WORLD_ROOT_NAME = "world-room-root"
    }
}
