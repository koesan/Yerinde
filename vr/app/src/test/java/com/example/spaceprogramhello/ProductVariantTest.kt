package com.example.spaceprogramhello

import com.example.spaceprogramhello.data.ProductVariant
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ProductVariantTest {
    @Test
    fun parsesSameSkuInMultipleOptionGroups() {
        val result = ProductVariant.parse(JSONObject("""
            {"variants":[
              {"name":"Knisa black","group":"Cover","url":"https://www.ikea.com/us/en/p/chair-s79305927/",
               "sku":"s79305927","color_hex":"#25232A","selected":true},
              {"name":"Birch veneer","group":"Frame","url":"https://www.ikea.com/us/en/p/chair-s79305927/",
               "swatch_url":"https://www.ikea.com/image.jpg","selected":true},
              {"name":"Duplicate","group":"Cover","url":"https://www.ikea.com/us/en/p/chair-s79305927/"}
            ]}
        """.trimIndent()))
        assertEquals(listOf("Cover", "Frame"), result.map { it.group })
        assertEquals(0x25232A, result.first().colorRgb)
        assertEquals("s79305927", result.first().sku)
        assertEquals("https://www.ikea.com/image.jpg", result.last().swatchUrl)
        assertTrue(result.all { it.selected })
    }

    @Test
    fun skipsUnusableOptionsAndAcceptsOlderCatalogJson() {
        assertTrue(ProductVariant.parse(JSONObject("{}")).isEmpty())
        val result = ProductVariant.parse(JSONObject("""
            {"variants":[null, 42,
              {"name":"Bad link","url":"file:///variant"},
              {"name":"Missing link","url":null},
              {"name":"Green","url":"https://shop.example/green","color_hex":"green","swatch_url":null}
            ]}
        """.trimIndent()))
        assertEquals("Green", result.single().name)
        assertNull(result.single().colorRgb)
        assertNull(result.single().swatchUrl)
    }

    @Test
    fun `switching with stale or incomplete sibling metadata keeps alternatives and selects the requested SKU`() {
        val gray = ProductVariant(
            "Tonerud gray", "Cover", "https://www.ikea.com/us/en/p/sofa-s19622565/",
            "s19622565", null, 0x777777, true,
        )
        val rust = ProductVariant(
            "Tonerud red-brown", "Cover", "https://www.ikea.com/us/en/p/sofa-s49627533/",
            "s49627533", null, null, false,
        )
        val frame = rust.copy(name = "Walnut", group = "Frame", colorRgb = 0x765844)
        val full = ProductVariant.forSelection(
            listOf(gray, rust.copy(colorRgb = 0x9B5948)), listOf(gray, rust, frame), rust,
        )
        assertEquals(listOf("Tonerud gray", "Tonerud red-brown", "Walnut"), full.map { it.name })
        assertEquals(listOf("Cover", "Frame"), full.filter { it.selected }.map { it.group })
        assertEquals(0x9B5948, full.first { it.group == "Cover" && it.selected }.colorRgb)
        val partial = ProductVariant.forSelection(emptyList(), full, gray)
        assertEquals(gray.sku, partial.single { it.selected }.sku)
        assertEquals(3, partial.size)
        val refined = ProductVariant.forPromotion(listOf(gray), full)
        assertEquals(full, refined)
    }
}
