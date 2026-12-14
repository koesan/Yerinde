package com.example.spaceprogramhello.ui

import com.example.spaceprogramhello.data.Product
import com.example.spaceprogramhello.data.RetailPrice
import java.math.BigDecimal
import java.text.NumberFormat
import java.util.Currency
import java.util.Locale

/** Keeps each retailer currency separate; a combined total would imply an exchange rate. */
internal data class RoomPricing(val totals: List<RetailPrice>, val unpricedCount: Int) {
    val hasKnownPrice get() = totals.isNotEmpty()
}

internal fun roomPricing(products: List<Product>): RoomPricing {
    val totals = linkedMapOf<Currency, BigDecimal>()
    val priced = products.mapNotNull { it.listedPrice }
    priced.forEach { price ->
        totals[price.currency] = (totals[price.currency] ?: BigDecimal.ZERO) + price.amount
    }
    return RoomPricing(totals.map { (currency, amount) -> RetailPrice(amount, currency) }, products.size - priced.size)
}

internal fun formatPrice(price: RetailPrice): String {
    val format = NumberFormat.getNumberInstance(Locale.US).apply {
        minimumFractionDigits = 0
        maximumFractionDigits = price.currency.defaultFractionDigits.coerceAtLeast(0)
    }
    val amount = format.format(price.amount)
    return when (price.currency.currencyCode) {
        "USD" -> "$$amount"
        "TRY" -> "₺$amount"
        "EUR" -> "€$amount"
        "GBP" -> "£$amount"
        else -> "${price.currency.currencyCode} $amount"
    }
}
