package com.example.spaceprogramhello.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.spaceprogramhello.data.ProductVariant
import com.example.spaceprogramhello.data.SwatchThumbnails
import com.pico.spatial.ui.design.Text

/** Large circular color/material finish swatches for the selected furniture item. */
@Composable
internal fun VariantSwatches(
    variants: List<ProductVariant>,
    busy: Boolean,
    status: String?,
    onSelect: (ProductVariant) -> Unit,
) {
    if (variants.isEmpty()) return
    val groups = remember(variants) { variants.groupBy { it.group } }
    var preferredGroup by remember { mutableStateOf<String?>(null) }
    val activeGroup = preferredGroup?.takeIf(groups::containsKey)
        ?: variants.firstOrNull { it.selected }?.group
        ?: groups.keys.first()
    val options = groups.getValue(activeGroup)
    val selectedName = options.firstOrNull { it.selected }?.name

    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Color & Material",
                modifier = Modifier.semantics { heading() },
                color = Glass.TextPrimary,
                style = Glass.Label,
            )
            Text(
                text = when {
                    busy -> "Applying finish…"
                    !status.isNullOrBlank() -> status
                    selectedName != null -> selectedName
                    else -> "Choose finish"
                },
                color = if (selectedName != null && !busy && status == null) Glass.Accent else Glass.TextMuted,
                style = Glass.Detail,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
        }
        if (groups.size > 1) {
            LazyRow(
                modifier = Modifier.fillMaxWidth().selectableGroup(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(groups.keys.toList(), key = { it }) { group ->
                    val chosen = group == activeGroup
                    val chip = if (chosen) {
                        Glass.accent(Modifier.heightIn(min = 40.dp))
                    } else {
                        Glass.card(Modifier.heightIn(min = 40.dp), Glass.PillShape, hover = true)
                    }
                    Box(
                        modifier = chip.selectable(chosen, role = Role.Tab) { preferredGroup = group }
                            .padding(horizontal = 14.dp, vertical = 6.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = group,
                            color = if (chosen) Glass.Ink else Glass.TextPrimary,
                            style = Glass.Detail,
                            maxLines = 1,
                        )
                    }
                }
            }
        }
        key(activeGroup) {
            LazyRow(
                modifier = Modifier.fillMaxWidth().selectableGroup(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(options, key = { it.url }) { variant ->
                    FinishSwatch(variant, busy, onSelect)
                }
            }
        }
    }
}

@Composable
private fun FinishSwatch(variant: ProductVariant, busy: Boolean, onSelect: (ProductVariant) -> Unit) {
    val preview = key(variant.swatchUrl) {
        val loaded by produceState<Bitmap?>(null) {
            value = variant.swatchUrl?.let { SwatchThumbnails.load(it) }
        }
        loaded
    }
    val rgb = variant.colorRgb?.let { Color(0xFF000000.toInt() or it) }
    Box(
        modifier = Modifier.size(62.dp).clip(CircleShape)
            .background(if (variant.selected) Glass.SelectedFill else Glass.CardFill)
            .semantics { contentDescription = variant.name }
            .selectable(variant.selected, enabled = !busy, role = Role.RadioButton) {
                if (!variant.selected) onSelect(variant)
            }
            .padding(if (variant.selected) 5.dp else 8.dp)
            .clip(CircleShape)
            .background(rgb ?: Glass.WellFill),
        contentAlignment = Alignment.Center,
    ) {
        val bitmap = preview
        if (bitmap != null) {
            val image = remember(bitmap) { bitmap.asImageBitmap() }
            Image(image, contentDescription = null, modifier = Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
        } else if (rgb == null) {
            Text(
                variant.name.take(2).uppercase(),
                color = Glass.TextPrimary,
                style = Glass.Detail,
                maxLines = 1,
                overflow = TextOverflow.Clip,
            )
        }
    }
}
