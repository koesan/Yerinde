package com.example.spaceprogramhello.ui

import android.graphics.RuntimeShader
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsHoveredAsState
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics

/**
 * An iridescent liquid-glass bubble: pearl, ice-cyan, and lavender-pink ribbons swirl inside a
 * translucent sphere. Outside the glass, a soft smoky aura and wide mist waves fade out with no
 * hard edge and no drawn white line. [state] selects the motion; [amplitude] is sampled every
 * frame so a microphone or speech level can drive the orb without recomposing it.
 *
 * The orb is circular all the way down: the node is clipped to a circle, the shader fades to
 * full transparency before the edge of that circle, and the default press indication (a
 * rectangular fill over the node bounds) is replaced by the orb's own response. Because that
 * also removes the indication's click sound, callers play their own feedback in [onClick].
 */
@Composable
internal fun VoiceOrb(
    state: OrbState,
    onClickLabel: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    amplitude: () -> Float = { 0f },
) {
    val interactions = remember { MutableInteractionSource() }
    val pressed by interactions.collectIsPressedAsState()
    val hovered by interactions.collectIsHoveredAsState()
    val level by rememberUpdatedState(amplitude)
    val motion = remember { OrbMotion(state) }
    val shader = remember { RuntimeShader(ORB_SHADER) }
    val brush = remember(shader) { ShaderBrush(shader) }
    var frame by remember { mutableLongStateOf(0L) }

    SideEffect {
        motion.state = state
        motion.pressed = pressed
        motion.hovered = hovered
    }
    LaunchedEffect(motion) {
        var previous = withFrameNanos { it }
        while (true) {
            val now = withFrameNanos { it }
            motion.amplitude = level()
            motion.advance((now - previous) / 1_000_000_000f)
            previous = now
            frame = now
        }
    }

    Canvas(
        modifier
            .clip(CircleShape)
            .semantics { contentDescription = "Assistant orb: ${state.label}" }
            .clickable(
                interactionSource = interactions,
                indication = null,
                enabled = enabled,
                onClickLabel = onClickLabel,
                role = Role.Button,
                onClick = onClick,
            ),
    ) {
        // Reading the frame stamp redraws the orb each frame without recomposing it.
        frame
        shader.setFloatUniform("uSize", size.width, size.height)
        shader.setFloatUniform("uSwirl", motion.swirlPhase)
        shader.setFloatUniform("uBreath", motion.breathPhase)
        shader.setFloatUniform("uGlow", motion.glow)
        shader.setFloatUniform("uWobble", motion.wobble)
        shader.setFloatUniform("uRipple", motion.ripple)
        shader.setFloatUniform("uRipplePhase", motion.ripplePhase)
        shader.setFloatUniform("uPress", motion.press)
        drawRect(brush)
    }
}

/**
 * Coordinates are normalized so the canvas' inscribed circle has radius 1. The glass body
 * occupies `BODY` of it; the remainder is room for the aura and mist waves to fade out.
 *
 * `uSwirl` wraps at [OrbMotion.SWIRL_PERIOD], so every use of it must be periodic over that
 * span: it only appears inside sin/cos with a rate that is a multiple of 0.05.
 */
private const val ORB_SHADER = """
uniform float2 uSize;
uniform float uSwirl;
uniform float uBreath;
uniform float uGlow;
uniform float uWobble;
uniform float uRipple;
uniform float uRipplePhase;
uniform float uPress;

const float BODY = 0.72;

float hash(float2 p) {
    float3 q = fract(float3(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

float noise(float2 p) {
    float2 cell = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash(cell);
    float b = hash(cell + float2(1.0, 0.0));
    float c = hash(cell + float2(0.0, 1.0));
    float d = hash(cell + float2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(float2 p) {
    float sum = 0.0;
    float gain = 0.5;
    for (int i = 0; i < 4; i++) {
        sum += gain * noise(p);
        p = p * 2.03 + float2(17.3, 9.1);
        gain *= 0.5;
    }
    return sum / 0.9375;
}

// A point circling through noise space: continuous drift that repeats seamlessly.
float2 orbit(float rate, float radius) {
    return radius * float2(cos(uSwirl * rate), sin(uSwirl * rate));
}

half4 main(float2 fragCoord) {
    float3 pearl = float3(1.0, 0.98, 0.99);
    float3 ice = float3(0.60, 0.88, 1.0);
    float3 lavender = float3(0.74, 0.66, 1.0);
    float3 pink = float3(1.0, 0.66, 0.88);

    float radius = 0.5 * min(uSize.x, uSize.y);
    float2 uv = (fragCoord - 0.5 * uSize) / radius;
    float d = length(uv);
    float2 dir = uv / max(d, 0.0001);
    float angle = atan(uv.y, uv.x);

    // Silhouette: a breathing pulse plus an organic wobble that travels around the rim.
    float edgeNoise = noise(dir * 1.5 + orbit(0.60, 1.5)) - 0.5;
    float body = BODY * (1.0 + 0.018 * sin(uBreath) + 0.17 * uWobble * edgeNoise - 0.04 * uPress);
    float r = d / body;
    float inside = 1.0 - smoothstep(1.0 - 1.5 / (radius * body), 1.0, r);
    float z = sqrt(max(0.0, 1.0 - r * r));
    float3 normal = float3(dir * min(r, 1.0), z);

    // Liquid: domain-warped noise seen through a lens that magnifies the center.
    float2 p = (uv / body) * (0.72 + 0.5 * (1.0 - z));
    float turn = uSwirl * 0.45;
    p = float2(cos(turn) * p.x - sin(turn) * p.y, sin(turn) * p.x + cos(turn) * p.y);
    float2 warp = float2(
        fbm(p * 1.2 + orbit(0.10, 3.0)),
        fbm(p * 1.2 + float2(5.2, 1.3) + orbit(-0.10, 2.6)));
    float flow = fbm((p + 1.1 * (warp - 0.5)) * 1.4 + orbit(0.05, 4.0));
    float ribbon = 0.5 + 0.5 * sin(7.0 * flow + 4.0 * warp.x + uSwirl * 0.80);

    float3 liquid = mix(ice, lavender, smoothstep(0.30, 0.70, flow));
    liquid = mix(liquid, pink, smoothstep(0.42, 0.74, warp.y));
    liquid = mix(liquid, pearl, 0.8 * smoothstep(0.55, 1.0, ribbon));

    // The liquid is a soft-edged core; between it and the silhouette the bubble is clear glass.
    float core = 1.0 - smoothstep(0.52, 0.98, r + 0.24 * (warp.x - 0.5));

    // Glass: key light from the upper left and a colored fresnel that dies before the silhouette.
    // There is no white rim stroke — the edge fades into the aura instead of drawing a circle.
    float lit = max(dot(normal, normalize(float3(-0.48, -0.62, 0.62))), 0.0);
    float bounce = max(dot(normal, normalize(float3(0.50, 0.62, 0.60))), 0.0);
    float fresnel = pow(1.0 - z, 2.6) * (1.0 - smoothstep(0.90, 1.0, r));
    float3 glass = mix(mix(pearl, ice, 0.28), liquid * (0.80 + 0.28 * lit), core);
    glass = mix(glass, mix(ice, lavender, 0.35), 0.32 * fresnel);
    glass += 0.36 * pow(lit, 14.0) + 0.70 * pow(lit, 140.0);
    glass += 0.10 * pow(bounce, 10.0) * pink;
    glass *= 0.90 + 0.20 * uGlow + 0.10 * uPress;
    float highlight = clamp(0.45 * pow(lit, 14.0) + 0.85 * pow(lit, 140.0), 0.0, 1.0);
    float glassAlpha = mix(0.16, 0.84, core);
    glassAlpha = max(glassAlpha, max(0.22 * fresnel, 0.75 * highlight));
    glassAlpha *= 1.0 - smoothstep(0.94, 1.0, r);

    // Soft bloom around the body. A wide gaussian, so it reads as mist rather than a ring.
    float gap = max(d - body, 0.0);
    float aura = (0.10 + 0.20 * uGlow) * (1.0 + 0.10 * sin(uBreath)) * exp(-gap * gap * 36.0);
    float3 auraColor = mix(lavender, ice, 0.5 + 0.5 * sin(angle + uSwirl * 0.60));
    auraColor = mix(auraColor, pearl, 0.10);

    // Four mist waves leave the glass, widen, and dissolve. The crest is broad smoke, not a line.
    float mist = 0.0;
    for (int i = 0; i < 4; i++) {
        float t = fract(uRipplePhase + float(i) / 4.0);
        float ringRadius = mix(body * 0.98, 0.82, t) * (1.0 + 0.04 * uWobble * edgeNoise);
        float width = 0.075 + 0.10 * t;
        float x = (d - ringRadius) / width;
        float haze = exp(-x * x * 0.35);
        float crest = exp(-x * x);
        float fade = (1.0 - t) * (1.0 - t) * smoothstep(0.0, 0.28, t);
        mist += (0.30 * crest + 0.70 * haze) * fade;
    }
    float mistAlpha = clamp((0.08 + 0.12 * uGlow) * uRipple * mist, 0.0, 0.34);
    float3 mistColor = mix(auraColor, mix(ice, lavender, 0.5), 0.35);

    float3 color = mix(mix(auraColor, mistColor, mistAlpha), clamp(glass, 0.0, 1.0), inside);
    float alpha = mix(clamp(aura + mistAlpha, 0.0, 0.48), glassAlpha, inside);

    // Radial falloff: fully transparent before the inscribed circle, so no bounding box can show.
    alpha *= 1.0 - smoothstep(0.86, 0.99, d);
    return half4(half3(color * alpha), half(alpha));
}
"""
