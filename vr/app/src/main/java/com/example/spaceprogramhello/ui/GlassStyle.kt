package com.example.spaceprogramhello.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.design.TextFieldColors
import com.pico.spatial.ui.design.TextFieldDefaults
import com.pico.spatial.ui.foundation.hover.spatialHoverEffect

/**
 * Translucent visionOS smoky frosted glass painted into transparent spatial attachments.
 *
 * Surfaces use genuine ~22%–38% translucent smoky depth fills with zero white outlines or hard
 * borders so the real 3D room behind every panel and product card clearly shows through.
 * Typography is crisp luminous white on smoky glass, switching to dark ink only on bright frosted
 * active pills and primary buttons.
 */
internal object Glass {
    val TextPrimary = Color(0xFFF7F8FA)
    val TextMuted = Color(0xCCE4E7EE)
    val Placeholder = Color(0x9ED0D5DF)

    /** Luminous secondary accent for kickers and active status text on smoky glass. */
    val Accent = Color(0xFFD6E4FF)

    /** Dark ink used strictly on luminous frosted primary buttons and active category pills. */
    val Ink = Color(0xFF14161A)

    /** Subtle translucent tint for nested cards, inputs, and swatch rings. */
    val CardFill = Color(0x36FFFFFF)
    val WellFill = Color(0x45121418)
    val SelectedFill = Color(0xEBF7F8FA)
    val FieldFocusFill = Color(0x38FFFFFF)
    val ScrollThumb = Color(0x70FFFFFF)
    val ScrollTrack = Color(0x24FFFFFF)

    val FitsFill = Color(0x522ECC71)
    val FitsText = Color(0xFFC8FBE0)
    val CollisionFill = Color(0x59FF453A)
    val CollisionText = Color(0xFFFFC1BC)

    val PanelShape = RoundedCornerShape(36.dp)
    val CardShape = RoundedCornerShape(24.dp)
    val PillShape = RoundedCornerShape(50)
    val Target = 50.dp

    val Title = TextStyle(fontSize = 31.sp, lineHeight = 36.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.5).sp)
    val Section = TextStyle(fontSize = 25.sp, lineHeight = 30.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.25).sp)
    val Label = TextStyle(fontSize = 20.sp, lineHeight = 25.sp, fontWeight = FontWeight.Medium)
    val Body = TextStyle(fontSize = 20.sp, lineHeight = 27.sp, fontWeight = FontWeight.Normal)
    val Detail = TextStyle(fontSize = 17.sp, lineHeight = 22.sp, fontWeight = FontWeight.Normal)
    val Kicker = TextStyle(fontSize = 14.sp, lineHeight = 19.sp, letterSpacing = 1.4.sp, fontWeight = FontWeight.SemiBold)

    /** Primary floating smoky glass pane (~36% to ~27% translucent fill, zero border). */
    private val SmokyPanel = Brush.verticalGradient(
        listOf(
            Color(0x5E26282C),
            Color(0x451C1E22),
        ),
    )

    /** Slightly denser smoky frost for contextual bars and overlapping dialogs (~38% to ~30%). */
    private val LayeredPanel = Brush.verticalGradient(
        listOf(
            Color(0x61222428),
            Color(0x4D191B1F),
        ),
    )

    /** Compact floating glass pill (~34% to ~26% translucent fill). */
    private val SmokyChip = Brush.verticalGradient(
        listOf(
            Color(0x5724262B),
            Color(0x421B1D21),
        ),
    )

    /** Nested interactive control surface (~21% soft light frost on smoky glass, borderless). */
    private val NestedControl = Color(0x36FFFFFF)

    /** Recessed smoky glass well for text inputs and nested list sections (~27% dark tint). */
    private val RecessedWell = Color(0x45121418)

    /** Primary luminous frosted CTA pill (high legibility with dark ink). */
    private val AccentFill = Brush.verticalGradient(
        listOf(
            Color(0xE8FFFFFF),
            Color(0xD1EBEEF5),
        ),
    )

    /** Translucent smoky badge sitting over product imagery. */
    private val TagFill = Color(0x5E181A1E)

    private fun hoverClip(modifier: Modifier, shape: Shape, hover: Boolean): Modifier {
        val clipped = modifier.clip(shape)
        return if (hover) clipped.spatialHoverEffect() else clipped
    }

    /** Free-floating translucent smoky glass panel with zero white outlines or strokes. */
    fun panel(modifier: Modifier, shape: Shape = PanelShape, layered: Boolean = false): Modifier {
        val clipped = modifier.clip(shape)
        return if (layered) clipped.background(LayeredPanel) else clipped.background(SmokyPanel)
    }

    /** Small free-floating translucent glass pill or bar over the 3D room. */
    fun chip(modifier: Modifier, shape: Shape = CardShape, hover: Boolean = false): Modifier =
        hoverClip(modifier, shape, hover).background(SmokyChip)

    /** Nested frosted control inside a [panel] or [chip], separated by opacity alone. */
    fun card(modifier: Modifier, shape: Shape = CardShape, hover: Boolean = false): Modifier =
        hoverClip(modifier, shape, hover).background(NestedControl)

    /** Recessed dark-tinted translucent glass well for text fields and grouped cards. */
    fun well(modifier: Modifier, shape: Shape = CardShape, hover: Boolean = false): Modifier =
        hoverClip(modifier, shape, hover).background(RecessedWell)

    /** Translucent smoky tag overlaid on thumbnails without any outline. */
    fun tag(modifier: Modifier): Modifier = modifier.clip(PillShape).background(TagFill)

    /** Luminous frosted pill for primary actions and active category filters; text uses [Ink]. */
    fun accent(modifier: Modifier): Modifier =
        modifier.clip(PillShape).spatialHoverEffect().background(AccentFill)

    /** Translucent red-tinted destructive pill for individual Delete / Clear Room buttons. */
    fun danger(modifier: Modifier, shape: Shape = PillShape, hover: Boolean = true): Modifier =
        hoverClip(modifier, shape, hover).background(CollisionFill)

    @Composable
    fun fieldColors(background: Color = Color.Transparent): TextFieldColors =
        TextFieldDefaults.textFieldColors(
            textColor = TextPrimary,
            backgroundColor = background,
            focusedColor = FieldFocusFill,
            placeholderColor = Placeholder,
            errorColor = CollisionText,
        )
}

@Composable
internal fun GlassHeading(kicker: String, title: String) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(kicker, color = Glass.Accent, style = Glass.Kicker)
        Text(title, modifier = Modifier.semantics { heading() }, color = Glass.TextPrimary, style = Glass.Title)
    }
}

/**
 * Self-explanatory labeled pill action with comfortable VR hit target and clear visual hierarchy.
 */
@Composable
internal fun GlassAction(
    label: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    primary: Boolean = false,
    floating: Boolean = false,
    danger: Boolean = false,
    tint: Color = Glass.TextPrimary,
    glyph: StudioGlyph? = null,
    onClick: () -> Unit,
) {
    val button = modifier.heightIn(min = Glass.Target)
    val surface = when {
        danger && enabled -> Glass.danger(button)
        primary && enabled -> Glass.accent(button)
        floating -> Glass.chip(button, Glass.PillShape, hover = true)
        else -> Glass.card(button, Glass.PillShape, hover = true)
    }
    val contentColor = when {
        !enabled -> Glass.TextMuted.copy(alpha = 0.50f)
        danger -> Glass.CollisionText
        primary -> Glass.Ink
        else -> tint
    }
    Row(
        modifier = surface
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (glyph != null) {
            StudioIcon(glyph, modifier = Modifier.size(20.dp), color = contentColor)
        }
        Text(
            text = label,
            color = contentColor,
            style = Glass.Label,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
internal fun GlassChevron(up: Boolean, color: Color = Glass.TextPrimary, modifier: Modifier = Modifier) {
    Canvas(modifier.size(16.dp, 10.dp)) {
        val edgeY = if (up) size.height else 0f
        val tip = Offset(size.width / 2, size.height - edgeY)
        drawLine(color, Offset(0f, edgeY), tip, 2.dp.toPx(), StrokeCap.Round)
        drawLine(color, tip, Offset(size.width, edgeY), 2.dp.toPx(), StrokeCap.Round)
    }
}

@Composable
internal fun GlassBadge(label: String, fill: Color, textColor: Color, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.clip(Glass.PillShape).background(fill)
            .padding(horizontal = 12.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.size(7.dp).background(textColor, Glass.PillShape))
        Text(text = label, color = textColor, style = Glass.Detail, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

internal enum class StudioGlyph {
    Left, Right, Send, Resize, Room, Scan, Detect, Turn, Link, Close, Sparkle, Ruler, Dock,
    Trash, Plus, Minus, Floor,
}

@Composable
internal fun StudioIcon(glyph: StudioGlyph, modifier: Modifier = Modifier, color: Color = Glass.TextPrimary) {
    Canvas(modifier.size(24.dp)) {
        val stroke = 2.dp.toPx()
        fun point(x: Float, y: Float) = Offset(size.width * x, size.height * y)
        fun path(vararg coordinates: Float) {
            for (i in 0 until coordinates.size - 2 step 2) {
                drawLine(color, point(coordinates[i], coordinates[i + 1]), point(coordinates[i + 2], coordinates[i + 3]), stroke, StrokeCap.Round)
            }
        }
        when (glyph) {
            StudioGlyph.Left -> path(.63f, .22f, .36f, .5f, .63f, .78f)
            StudioGlyph.Right -> path(.37f, .22f, .64f, .5f, .37f, .78f)
            StudioGlyph.Send -> {
                path(.5f, .79f, .5f, .21f)
                path(.26f, .45f, .5f, .21f, .74f, .45f)
            }
            StudioGlyph.Resize -> {
                path(.23f, .77f, .77f, .23f)
                path(.53f, .23f, .77f, .23f, .77f, .47f)
                path(.23f, .53f, .23f, .77f, .47f, .77f)
            }
            StudioGlyph.Room -> {
                path(.14f, .78f, .14f, .55f, .25f, .46f, .75f, .46f, .86f, .55f, .86f, .78f)
                path(.23f, .46f, .23f, .26f, .33f, .18f, .67f, .18f, .77f, .26f, .77f, .46f)
                path(.14f, .67f, .86f, .67f)
            }
            StudioGlyph.Scan, StudioGlyph.Detect -> {
                path(.16f, .37f, .16f, .16f, .37f, .16f)
                path(.63f, .16f, .84f, .16f, .84f, .37f)
                path(.84f, .63f, .84f, .84f, .63f, .84f)
                path(.37f, .84f, .16f, .84f, .16f, .63f)
                if (glyph == StudioGlyph.Scan) path(.32f, .5f, .68f, .5f)
                else drawCircle(color, stroke, point(.5f, .5f))
            }
            StudioGlyph.Turn -> {
                drawArc(
                    color, 35f, 280f, false,
                    topLeft = point(.15f, .15f),
                    size = androidx.compose.ui.geometry.Size(size.width * .7f, size.height * .7f),
                    style = androidx.compose.ui.graphics.drawscope.Stroke(stroke, cap = StrokeCap.Round),
                )
                path(.57f, .23f, .79f, .25f, .78f, .07f)
            }
            StudioGlyph.Link -> {
                path(.42f, .31f, .23f, .31f, .23f, .79f, .7f, .79f, .7f, .58f)
                path(.51f, .49f, .8f, .2f, .57f, .2f)
                path(.8f, .2f, .8f, .43f)
            }
            StudioGlyph.Close -> {
                path(.28f, .28f, .72f, .72f)
                path(.28f, .72f, .72f, .28f)
            }
            StudioGlyph.Sparkle -> path(.5f, .1f, .61f, .39f, .9f, .5f, .61f, .61f, .5f, .9f, .39f, .61f, .1f, .5f, .39f, .39f, .5f, .1f)
            StudioGlyph.Ruler -> {
                path(.14f, .29f, .86f, .29f, .86f, .72f, .14f, .72f, .14f, .29f)
                for (i in 1..4) path(.14f + i * .144f, .3f, .14f + i * .144f, if (i % 2 == 0) .53f else .43f)
            }
            StudioGlyph.Dock -> {
                path(.16f, .22f, .40f, .22f, .40f, .78f, .16f, .78f, .16f, .22f)
                path(.52f, .38f, .84f, .38f)
                path(.52f, .50f, .84f, .50f)
                path(.52f, .62f, .84f, .62f)
            }
            StudioGlyph.Trash -> {
                path(.15f, .26f, .85f, .26f)
                path(.37f, .14f, .63f, .14f)
                path(.26f, .36f, .31f, .86f, .69f, .86f, .74f, .36f)
            }
            StudioGlyph.Plus -> {
                path(.5f, .22f, .5f, .78f)
                path(.22f, .5f, .78f, .5f)
            }
            StudioGlyph.Minus -> {
                path(.22f, .5f, .78f, .5f)
            }
            StudioGlyph.Floor -> {
                path(.5f, .18f, .5f, .64f)
                path(.30f, .46f, .5f, .66f, .70f, .46f)
                path(.20f, .82f, .80f, .82f)
            }
        }
    }
}

@Composable
internal fun GlassIconAction(
    glyph: StudioGlyph,
    label: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    emphasized: Boolean = false,
    onClick: () -> Unit,
) {
    val target = modifier.size(Glass.Target)
    val bright = emphasized && enabled
    Box(
        (if (bright) Glass.accent(target) else Glass.card(target, Glass.PillShape, hover = true))
            .semantics { contentDescription = label }
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        val color = when {
            bright -> Glass.Ink
            enabled -> Glass.TextPrimary
            else -> Glass.TextMuted.copy(alpha = .46f)
        }
        StudioIcon(glyph, color = color)
    }
}
