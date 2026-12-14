package com.example.spaceprogramhello.ui

import kotlin.math.PI
import kotlin.math.exp

/**
 * Presentation states of the assistant orb.
 *
 * Voice capture is not wired yet. To drive the orb from a real voice assistant, select
 * [Listening] or [Speaking] and feed the live level into [OrbMotion.amplitude].
 *
 * @property swirl how fast the liquid inside turns, in phase units per second.
 * @property glow brightness of the body and its aura, 0..1.
 * @property wobble how far the silhouette deforms, 0..1.
 * @property ripple strength of the rings that travel outward from the rim, 0..1.
 */
internal enum class OrbState(
    val label: String,
    val swirl: Float,
    val glow: Float,
    val wobble: Float,
    val ripple: Float,
) {
    Idle("Design with AI", swirl = .32f, glow = .30f, wobble = .16f, ripple = 0f),
    Listening("Listening…", swirl = 1.15f, glow = .78f, wobble = .62f, ripple = 1f),
    Thinking("Thinking…", swirl = 1.6f, glow = .60f, wobble = .36f, ripple = .3f),
    Speaking("Speaking…", swirl = 1.25f, glow = 1f, wobble = .8f, ripple = .65f),
}

/**
 * Frame-by-frame motion of the orb, independent of Compose and the shader so it can be unit tested.
 *
 * Phases are integrated from a smoothed speed instead of being derived from wall time, so a
 * state change speeds the liquid up or slows it down without ever making it jump.
 */
internal class OrbMotion(initial: OrbState = OrbState.Idle) {
    var state = initial

    /** Live voice level, 0..1. Microphone or speech-output amplitude plugs in here. */
    var amplitude = 0f
        set(value) {
            field = if (value.isFinite()) value.coerceIn(0f, 1f) else 0f
        }
    var pressed = false
    var hovered = false

    /** Position of the liquid, wrapped at [SWIRL_PERIOD]. */
    var swirlPhase = 0f
        private set

    /** Breathing pulse in radians, wrapped at a full turn. */
    var breathPhase = 0f
        private set

    /** Progress of the ripple rings from the rim outward, 0..1. */
    var ripplePhase = 0f
        private set
    var glow = initial.glow
        private set
    var wobble = initial.wobble
        private set
    var ripple = initial.ripple
        private set

    /** How far the orb is squeezed by a press, 0..1. */
    var press = 0f
        private set
    private var speed = initial.swirl

    fun advance(seconds: Float) {
        if (!seconds.isFinite() || seconds <= 0f) return
        val step = seconds.coerceAtMost(MAX_STEP)
        val ease = 1f - exp(-RESPONSE * step)
        val attention = if (pressed || hovered) ATTENTION_GLOW else 0f

        speed += (state.swirl * (1f + VOICE_SPEED * amplitude) - speed) * ease
        glow += ((state.glow + VOICE_GLOW * amplitude + attention).coerceAtMost(1f) - glow) * ease
        wobble += ((state.wobble + VOICE_WOBBLE * amplitude).coerceAtMost(1f) - wobble) * ease
        ripple += (state.ripple - ripple) * ease
        press += ((if (pressed) 1f else 0f) - press) * (1f - exp(-PRESS_RESPONSE * step))

        swirlPhase = (swirlPhase + speed * step) % SWIRL_PERIOD
        breathPhase = (breathPhase + (BREATH_RATE + BREATH_GAIN * speed) * step) % TURN
        ripplePhase = (ripplePhase + RIPPLE_RATE * step) % 1f
    }

    companion object {
        /**
         * The shader reads the swirl phase only through rates that are multiples of 1/20, so
         * wrapping here is seamless and keeps the value small enough for float precision.
         */
        const val SWIRL_PERIOD = (40 * PI).toFloat()

        private const val TURN = (2 * PI).toFloat()
        private const val MAX_STEP = .05f
        private const val RESPONSE = 4.5f
        private const val PRESS_RESPONSE = 14f
        private const val ATTENTION_GLOW = .18f
        private const val VOICE_SPEED = .6f
        private const val VOICE_GLOW = .35f
        private const val VOICE_WOBBLE = .5f
        private const val BREATH_RATE = 1.2f
        private const val BREATH_GAIN = .9f
        private const val RIPPLE_RATE = .42f
    }
}
