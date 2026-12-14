package com.example.spaceprogramhello.spatial

import android.os.Build
import android.util.Log
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.Material
import com.pico.spatial.core.ecs.resource.MaterialCullingMode
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.PhysicallyBasedMaterial
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4

/**
 * Workaround for the PICO Emulator on weak host GPUs.
 *
 * On this dev machine (Intel Iris Xe, below the documented minimum GPU) the emulator's host process
 * crashes with an access violation (0xc0000005) as soon as a PBR material is added to the scene.
 * Meshes with [UnlitMaterial] render fine. So on an emulator every mesh that enters the scene
 * goes through this object and ends up unlit; real PICO hardware keeps full PBR.
 *
 * - Imported glTF models: [applyIfNeeded] / [unlitify].
 * - Procedural geometry (footprint frames): [solidEntity] / [matte].
 */
object EmulatorSafeMaterials {
    private const val TAG = "YerindeCatalog"

    val isEmulator: Boolean =
        Build.HARDWARE.equals("ranchu", ignoreCase = true) ||
            Build.HARDWARE.equals("goldfish", ignoreCase = true)

    /** Applies [unlitify] only when running on an emulator. */
    fun applyIfNeeded(root: Entity) {
        if (isEmulator) {
            Log.i(TAG, "Emulator detected (${Build.HARDWARE}): using unlit materials for glTF model")
            unlitify(root)
        }
    }

    /** Replaces every imported PBR material under [root] with an unlit one (keeps color/texture). */
    fun unlitify(root: Entity) {
        val model = root.components[ModelComponent::class.java]
        if (model != null) {
            val originals = model.materials
            if (originals.any { it is PhysicallyBasedMaterial }) {
                val materials = Array<Material>(originals.size) { i ->
                    val source = originals[i]
                    if (source !is PhysicallyBasedMaterial) source else UnlitMaterial.create().apply {
                        setBaseColor(source.getBaseColor())
                        setCullingMode(source.getCullingMode())
                        source.getBaseColorTextureParameter()?.let(::setBaseColorTextureParameter)
                        // Photo textures are already lit. Preserve glTF base color without a second tone curve.
                        setApplyToneMapping(false)
                    }
                }
                root.components.set(ModelComponent(model.mesh, materials))
            }
        }
        root.getChildren().forEach { unlitify(it) }
    }

    /**
     * Flat, double-sided, opaque material of color [rgb] (`0xRRGGBB`): [UnlitMaterial] on an
     * emulator, with the given finish's PBR values on real hardware.
     */
    fun matte(rgb: Int, roughness: Float = 1f, metallic: Float = 0f): Material {
        val color =
            Color4(
                ((rgb shr 16) and 0xFF) / 255f,
                ((rgb shr 8) and 0xFF) / 255f,
                (rgb and 0xFF) / 255f,
                1f,
            )
        return if (isEmulator) {
            UnlitMaterial.create().apply {
                setBaseColor(color)
                setCullingMode(MaterialCullingMode.NONE)
                setApplyToneMapping(false)
            }
        } else {
            PhysicallyBasedMaterial.create(BlendingMode.OPAQUE).apply {
                setBaseColor(color)
                setRoughness(roughness)
                setMetallic(metallic)
                setCullingMode(MaterialCullingMode.NONE)
            }
        }
    }

    /** Entity named [name] that renders [mesh] with an emulator-safe material. */
    fun solidEntity(
        name: String, mesh: MeshResource, rgb: Int, roughness: Float = 1f, metallic: Float = 0f,
    ): Entity =
        Entity().apply {
            setName(name)
            components.set(ModelComponent(mesh, matte(rgb, roughness, metallic)))
        }
}
