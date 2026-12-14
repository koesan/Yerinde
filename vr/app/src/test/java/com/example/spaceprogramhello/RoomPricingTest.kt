package com.example.spaceprogramhello

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RetailPrice
import com.example.spaceprogramhello.ui.formatPrice
import com.example.spaceprogramhello.ui.roomPricing
import java.math.BigDecimal
import java.util.Currency
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RoomPricingTest {
    @Test
    fun duplicatePlacedItemsContributeSeparatelyAndMissingPricesStayUnknown() {
        val chair = product(1499)
        val pricing = roomPricing(listOf(chair, chair, product(0), product(-1)))

        assertTrue(pricing.hasKnownPrice)
        assertEquals(BigDecimal("2998"), pricing.totals.single().amount)
        assertEquals(2, pricing.unpricedCount)
        assertEquals("₺2,998", formatPrice(pricing.totals.single()))
    }

    @Test
    fun emptyRoomAndAllUnknownPricesDoNotReportAKnownTotal() {
        val empty = roomPricing(emptyList())
        val unpriced = roomPricing(listOf(product(0)))

        assertFalse(empty.hasKnownPrice)
        assertFalse(unpriced.hasKnownPrice)
        assertEquals(0, empty.unpricedCount)
        assertEquals(1, unpriced.unpricedCount)
    }

    @Test
    fun roomTotalDoesNotOverflowAnInt() {
        val pricing = roomPricing(listOf(product(Int.MAX_VALUE), product(Int.MAX_VALUE)))
        assertEquals(BigDecimal("4294967294"), pricing.totals.single().amount)
    }

    @Test
    fun importedUsdAndBundledLiraAreNotAddedTogether() {
        val imported = product(0).copy(retailPrice = RetailPrice(BigDecimal("1499.50"), Currency.getInstance("USD")))
        val pricing = roomPricing(listOf(imported, product(500), imported))
        assertEquals(listOf("$2,999", "₺500"), pricing.totals.map(::formatPrice))
    }

    private fun product(price: Int) = Product(
        id = "chair",
        name = "Chair",
        category = "Seating",
        priceTry = price,
        model = "chair.glb",
        widthM = 0.5f,
        heightM = 0.8f,
        depthM = 0.5f,
        placement = "floor",
    )
}
