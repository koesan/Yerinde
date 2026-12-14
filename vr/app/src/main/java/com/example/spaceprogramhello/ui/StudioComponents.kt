package com.example.spaceprogramhello.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.design.TextField

/** Translucent spatial grab bar and resize control anchored beneath a floating panel. */
@Composable
internal fun ModuleHandles(motion: PanelMotion, label: String, modifier: Modifier = Modifier) {
    Row(modifier, horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        Row(
            Glass.chip(Modifier.height(42.dp), Glass.PillShape)
                .semantics { contentDescription = "Move $label" }
                .then(panelGrabModifier(motion))
                .padding(horizontal = 16.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.size(34.dp, 4.dp).background(Glass.TextPrimary.copy(alpha = 0.55f), Glass.PillShape))
            Text("Move", color = Glass.TextMuted, style = Glass.Detail, maxLines = 1)
        }
        Row(
            Glass.chip(Modifier.height(42.dp), Glass.PillShape)
                .then(panelResizeModifier(motion, label))
                .padding(horizontal = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            StudioIcon(StudioGlyph.Resize, modifier = Modifier.size(18.dp), color = Glass.TextPrimary)
            Text("Resize", color = Glass.TextMuted, style = Glass.Detail, maxLines = 1)
        }
    }
}

/** Recessed smoky-glass text input field paired with a clearly labeled primary action pill. */
@Composable
internal fun StudioInput(
    value: String,
    onValueChange: (String) -> Unit,
    placeholder: String,
    buttonLabel: String,
    glyph: StudioGlyph,
    busy: Boolean,
    onSubmit: () -> Unit,
    modifier: Modifier = Modifier,
    keyboardType: KeyboardType = KeyboardType.Text,
) {
    Row(
        Glass.well(modifier, Glass.PillShape).padding(start = 14.dp, end = 6.dp, top = 5.dp, bottom = 5.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        TextField(
            value = value,
            onValueChange = onValueChange,
            modifier = Modifier.weight(1f).heightIn(min = Glass.Target)
                .semantics { contentDescription = placeholder },
            enabled = !busy,
            placeholder = {
                Text(placeholder, color = Glass.Placeholder, style = Glass.Detail, maxLines = 1, overflow = TextOverflow.Ellipsis)
            },
            singleLine = true,
            textStyle = Glass.Body,
            keyboardOptions = KeyboardOptions(keyboardType = keyboardType, imeAction = ImeAction.Send),
            keyboardActions = KeyboardActions(onSend = { onSubmit() }),
            colors = Glass.fieldColors(background = Color.Transparent),
        )
        GlassAction(
            label = if (busy) "Working…" else buttonLabel,
            enabled = !busy && value.isNotBlank(),
            primary = true,
            glyph = glyph,
            onClick = onSubmit,
        )
    }
}

@Composable
internal fun StudioNote(message: String, modifier: Modifier = Modifier) {
    Text(
        message,
        modifier.semantics { liveRegion = LiveRegionMode.Polite },
        color = Glass.TextMuted,
        style = Glass.Detail,
    )
}
