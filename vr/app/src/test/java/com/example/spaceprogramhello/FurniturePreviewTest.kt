package com.example.spaceprogramhello

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.ProductVariant
import com.example.spaceprogramhello.spatial.FinishRequests
import com.example.spaceprogramhello.spatial.FurniturePreviewSpec
import com.example.spaceprogramhello.spatial.PreviewMaterial
import com.example.spaceprogramhello.spatial.PreviewShape
import com.example.spaceprogramhello.spatial.PreviewTone
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FurniturePreviewTest {
    private fun product(title: String, width: Float = 2.15f) =
        Product("ikea-test", title, "Imported", 0, "", width, .86f, .9f, "floor")

    @Test
    fun `SALTSJOBADEN preview has arms cushions and separate wooden legs in both finishes`() {
        val gray = product("SALTSJÖBADEN 3-seat sofa, Tonerud gray")
        val rust = product("SALTSJÖBADEN 3-seat sofa, Tonerud red-brown")
        val shape = FurniturePreviewSpec.shape(gray)
        assertEquals(PreviewShape.SOFA, shape)
        val parts = FurniturePreviewSpec.parts(gray, shape)
        assertEquals(parts, FurniturePreviewSpec.parts(rust, shape))
        assertEquals(4, parts.count { it.tone == PreviewTone.FRAME && it.y0 == 0f })
        assertEquals(6, parts.count { it.tone == PreviewTone.CUSHION })
        val grayFinish = FurniturePreviewSpec.finish(gray, shape)
        val rustFinish = FurniturePreviewSpec.finish(rust, shape)
        assertEquals(0x777677, grayFinish.rgb)
        assertEquals(0x9B5948, rustFinish.rgb)
        assertEquals(PreviewMaterial.FABRIC, rustFinish.material)
        assertEquals(grayFinish.rgbFor(PreviewTone.FRAME), rustFinish.rgbFor(PreviewTone.FRAME))
    }

    @Test
    fun `LILLESATER family distinguishes sofa swivel chair and pouf and preserves fabric finish`() {
        val offWhite = product("LILLESÄTER Swivel chair, Axvall off-white", .70f)
        val darkBlue = offWhite.copy(name = "LILLESÄTER Swivel easy chair, Gunnared dark blue")
        val shape = FurniturePreviewSpec.shape(offWhite)
        assertEquals(PreviewShape.SWIVEL_CHAIR, shape)
        assertEquals(shape, FurniturePreviewSpec.shape(darkBlue))
        assertEquals(PreviewShape.SOFA, FurniturePreviewSpec.shape(product("LILLESÄTER Sofa, Gunnared bright green-yellow")))
        assertEquals(PreviewShape.OTTOMAN, FurniturePreviewSpec.shape(product("LILLESÄTER Pouf, Axvall off-white")))
        assertTrue(FurniturePreviewSpec.parts(offWhite, shape).any { it.round && it.y0 == 0f })
        val warm = FurniturePreviewSpec.finish(offWhite, shape)
        val cool = FurniturePreviewSpec.finish(darkBlue, shape)
        assertEquals(PreviewMaterial.BOUCLE, warm.material)
        assertEquals(PreviewMaterial.FABRIC, cool.material)
        assertEquals(0x364B65, cool.rgb)
        assertNotEquals(warm.rgb, cool.rgb)
    }

    @Test
    fun `selected cover and frame swatches independently style the model`() {
        val cover = ProductVariant("Gunnared dark blue", "Cover", "https://shop.example/blue", null, null, 0x243650, true)
        val frame = ProductVariant("Walnut veneer", "Frame", cover.url, null, null, 0x765844, true)
        val product = product("Armchair, gray").copy(variants = listOf(frame, cover), previewColorRgb = 0x909090)
        val finish = FurniturePreviewSpec.finish(product, FurniturePreviewSpec.shape(product))
        assertEquals(cover.colorRgb, finish.rgb)
        assertEquals(frame.colorRgb, finish.rgbFor(PreviewTone.FRAME))
        assertEquals(PreviewMaterial.WOOD, finish.materialFor(PreviewTone.FRAME))
    }

    @Test
    fun `every generated primitive stays within the catalog envelope and the preview touches the floor`() {
        for (shape in PreviewShape.entries) {
            val parts = FurniturePreviewSpec.parts(product("LILLESÄTER sectional, 4-seat"), shape)
            assertTrue(shape.name, parts.any { it.y0 == 0f })
            assertTrue(shape.name, parts.all {
                it.x0 >= -.5f && it.x0 < it.x1 && it.x1 <= .5f &&
                    it.z0 >= -.5f && it.z0 < it.z1 && it.z1 <= .5f &&
                    it.y0 >= 0f && it.y0 < it.y1 && it.y1 <= 1f
            })
        }
    }

    @Test
    fun `only the latest request for a placement can commit and deletion invalidates it`() {
        val requests = FinishRequests()
        val old = requests.begin("first")
        val current = requests.begin("first")
        val independent = requests.begin("second")
        assertFalse(requests.isCurrent(old))
        requests.finish(old)
        assertTrue(requests.isCurrent(current))
        requests.remove("first")
        assertFalse(requests.isCurrent(current))
        assertTrue(requests.isCurrent(independent))
        requests.clear()
        assertFalse(requests.isCurrent(independent))
    }
}
