package com.example.spaceprogramhello.spatial

import com.example.spaceprogramhello.data.Product
import com.pico.spatial.core.ecs.CollisionComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.InteractableComponent
import com.pico.spatial.core.ecs.resource.PhysicsMaterialResource
import com.pico.spatial.core.ecs.resource.ShapeResource
import com.pico.spatial.core.math.Vector3

/** Builds real, untextured furniture geometry; server photo proxies never enter the scene. */
internal object FurniturePreview {
    fun create(product: Product, name: String): PlacedItem {
        val w = product.widthM
        val h = product.heightM
        val d = product.depthM
        require(listOf(w, h, d).all { it.isFinite() && it > 0f }) { "Invalid product dimensions" }
        val shape = FurniturePreviewSpec.shape(product)
        val finish = FurniturePreviewSpec.finish(product, shape)
        val parts = FurniturePreviewSpec.parts(product, shape)
        val root = Entity()
        try {
            root.setName(name)
            for ((tone, group) in parts.groupBy { it.tone }) {
                val builder = BoxMeshBuilder()
                for (p in group) {
                    builder.addRoundedBox(
                        p.x0 * w, p.y0 * h, p.z0 * d, p.x1 * w, p.y1 * h, p.z1 * d,
                        p.radius * minOf(w, h, d), p.round,
                    )
                }
                val label = "preview-${tone.name.lowercase()}"
                val material = finish.materialFor(tone)
                val child = EmulatorSafeMaterials.solidEntity(
                    label, builder.build(label), finish.rgbFor(tone), material.roughness, material.metallic,
                )
                if (!root.addChild(child)) {
                    child.destroy()
                    error("Could not attach the furniture preview")
                }
            }
            val box = ItemBox(0f, h / 2f, 0f, w / 2f, h / 2f, d / 2f)
            val collision = ShapeResource.createBox(Vector3(w, h, d))
                .offsetByTranslation(Vector3(box.cx, box.cy, box.cz))
            root.components.set(CollisionComponent(
                collisionShape = listOf(collision), physicsMaterial = PhysicsMaterialResource(),
            ))
            root.components.set(InteractableComponent())
            return PlacedItem(name, product, root, box, FootprintHalo(product, box, root))
        } catch (e: Exception) {
            root.destroy()
            throw e
        }
    }
}
