package com.example.spaceprogramhello.spatial

import android.util.Log
import com.example.spaceprogramhello.data.Product
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import java.io.File

/**
 * A furniture entity in the scene plus its authoritative pose.
 *
 * Pose is kept here as `(x, y, z, yaw)` — position in meters and a yaw about +Y in radians — and
 * pushed to the entity by [applyTransform]. Roll/pitch are never used, so rotation stays yaw-only.
 */
class PlacedItem(
    val name: String,
    val product: Product,
    val entity: Entity,
    val box: ItemBox,
    /** Floor border frame under the item; recolored by [FurnitureScene]. */
    val halo: FootprintHalo,
) {
    var x = 0f
    var y = 0f
    var z = 0f
    var yaw = 0f

    /** User-requested vertical elevation offset in meters relative to the floor or supporting surface. */
    var elevationOffsetM = 0f

    /** Table this (surface) item rests on, if any; it is carried along when the table moves. */
    var supporter: PlacedItem? = null

    /** World height of the top of this item's box at its current pose. */
    val topY: Float get() = y + box.top

    fun applyTransform() {
        val position = Vector3(x, y, z)
        val rotation = Quat(Vector3(0f, 1f, 0f), yaw)
        val transform = entity.components[TransformComponent::class.java]
        if (transform != null) {
            transform.setPosition(position)
            transform.setQuaternion(rotation)
            transform.setScaleVector(Vector3.ONE)
        } else {
            entity.components.set(TransformComponent(position, rotation, Vector3.ONE))
        }
    }

    companion object {
        private const val TAG = "YerindeCatalog"

        /** Loads a verified full model, or builds the category preview when only metadata is ready. */
        suspend fun load(product: Product, name: String, glbFile: File? = null): PlacedItem {
            require(listOf(product.widthM, product.heightM, product.depthM).all { it.isFinite() && it > 0f }) {
                "Invalid product dimensions"
            }
            if (glbFile == null && product.model.isBlank()) return FurniturePreview.create(product, name)
            // The SDK File overload builds file:///…; File.toURI() produces the rejected file:/….
            val model =
                if (glbFile != null) Entity.loadSuspend(glbFile)
                else Entity.loadSuspend(product.assetUri)
            // Yerinde GLBs can store their meter scale and floor offset on the root node.
            // Move the placement entity, leaving that authored transform on its child.
            val entity = if (glbFile != null) Entity() else model
            var attached = entity === model
            try {
                EmulatorSafeMaterials.applyIfNeeded(model)
                entity.setName(name)
                entity.components.set(TransformComponent(Vector3(0f, 0f, 0f), Quat(), Vector3(1f, 1f, 1f)))
                if (!attached) {
                    attached = entity.addChild(model)
                    check(attached) { "Could not attach the downloaded GLB to its placement entity" }
                }
                return configure(product, name, entity)
            } catch (e: Exception) {
                entity.destroy()
                if (!attached) model.destroy()
                throw e
            }
        }

        private fun configure(product: Product, name: String, entity: Entity): PlacedItem {
            // Real visual bounds (fallback: catalog size, origin at the base).
            val bounds = entity.getVisualBounds(entity, true, false)
            val c = bounds.center
            val h = bounds.halfExtent
            val visual = ItemBox(c.x, c.y, c.z, h.x, h.y, h.z)
            val box = visual.takeIf { !bounds.isEmpty() && it.isUsable } ?: ItemBox(
                0f, product.heightM / 2f, 0f,
                product.widthM / 2f, product.heightM / 2f, product.depthM / 2f,
            )
            Log.i(TAG, "Loaded ${product.id}: $box")

            val shape =
                ShapeResource.createBox(Vector3(box.hx * 2f, box.hy * 2f, box.hz * 2f))
                    .offsetByTranslation(Vector3(box.cx, box.cy, box.cz))
            entity.components.set(
                CollisionComponent(
                    collisionShape = listOf(shape),
                    physicsMaterial = PhysicsMaterialResource(),
                )
            )
            entity.components.set(InteractableComponent())
            return PlacedItem(name, product, entity, box, FootprintHalo(product, box, entity))
        }
    }
}
