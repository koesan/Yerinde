package com.example.spaceprogramhello

import com.example.spaceprogramhello.ui.OrbMotion
import com.example.spaceprogramhello.ui.OrbState
import org.junit.Assert.*
import org.junit.Test

class OrbMotionTest {
    private fun OrbMotion.run(seconds: Float) = repeat((seconds * 60).toInt()) { advance(1f / 60f) }

    /** Unwrapped swirl travel over [seconds], measured in steps small enough to see every wrap. */
    private fun OrbMotion.swirlTravel(seconds: Float): Float {
        var travel = 0f
        repeat((seconds * 60).toInt()) {
            val before = swirlPhase
            advance(1f / 60f)
            travel += (swirlPhase - before + OrbMotion.SWIRL_PERIOD) % OrbMotion.SWIRL_PERIOD
        }
        return travel
    }

    @Test
    fun idleOrbSwirlsSlowlyWithoutRipples() {
        val orb = OrbMotion()
        assertEquals(OrbState.Idle.swirl * 2f, orb.swirlTravel(2f), 0.01f)
        assertEquals(OrbState.Idle.glow, orb.glow, 0.0001f)
        assertEquals(OrbState.Idle.wobble, orb.wobble, 0.0001f)
        assertEquals(0f, orb.ripple, 0f)
    }

    @Test
    fun listeningOrbTurnsFasterGlowsBrighterAndRipples() {
        val orb = OrbMotion()
        orb.state = OrbState.Listening
        orb.run(3f)
        assertEquals(OrbState.Listening.glow, orb.glow, 0.001f)
        assertEquals(OrbState.Listening.wobble, orb.wobble, 0.001f)
        assertEquals(OrbState.Listening.ripple, orb.ripple, 0.001f)
        assertEquals(OrbState.Listening.swirl, orb.swirlTravel(1f), 0.01f)
        assertTrue(OrbState.Listening.swirl > OrbState.Idle.swirl * 3f)
    }

    @Test
    fun stateChangeEasesInsteadOfJumping() {
        val orb = OrbMotion()
        orb.run(1f)
        val phase = orb.swirlPhase
        orb.state = OrbState.Listening
        orb.advance(1f / 60f)
        // One frame later the liquid has moved at close to its idle speed and the glow has barely risen.
        assertEquals(OrbState.Idle.swirl / 60f, orb.swirlPhase - phase, 0.002f)
        assertTrue(orb.glow > OrbState.Idle.glow)
        assertTrue(orb.glow < OrbState.Idle.glow + 0.05f)
        assertTrue(orb.ripple in 0.001f..0.1f)
    }

    @Test
    fun voiceAmplitudeIsClampedAndAddsEnergy() {
        val quiet = OrbMotion(OrbState.Listening)
        val loud = OrbMotion(OrbState.Listening)
        loud.amplitude = 7f
        assertEquals(1f, loud.amplitude, 0f)
        loud.amplitude = Float.NaN
        assertEquals(0f, loud.amplitude, 0f)
        loud.amplitude = -2f
        assertEquals(0f, loud.amplitude, 0f)

        loud.amplitude = 0.8f
        val quietTravel = quiet.swirlTravel(2f)
        val loudTravel = loud.swirlTravel(2f)
        assertTrue(loudTravel > quietTravel * 1.2f)
        assertTrue(loud.glow > quiet.glow)
        assertTrue(loud.wobble > quiet.wobble)
        assertTrue(loud.glow <= 1f && loud.wobble <= 1f)
    }

    @Test
    fun pressSqueezesAndReleases() {
        val orb = OrbMotion()
        orb.pressed = true
        orb.run(0.5f)
        assertEquals(1f, orb.press, 0.01f)
        assertTrue(orb.glow > OrbState.Idle.glow + 0.1f)
        orb.pressed = false
        orb.run(1.5f)
        assertEquals(0f, orb.press, 0.01f)
        assertEquals(OrbState.Idle.glow, orb.glow, 0.001f)
    }

    @Test
    fun phasesStayBoundedOverLongSessionsAndBadFramesAreIgnored() {
        val orb = OrbMotion(OrbState.Thinking)
        orb.advance(Float.NaN)
        orb.advance(-1f)
        orb.advance(0f)
        assertEquals(0f, orb.swirlPhase, 0f)

        // A stalled frame advances by a capped step, not by the whole stall.
        orb.advance(10f)
        assertTrue(orb.swirlPhase < 0.1f)

        repeat(60 * 60 * 10) { // ten minutes at 60 fps
            orb.advance(1f / 60f)
            assertTrue(orb.swirlPhase >= 0f && orb.swirlPhase < OrbMotion.SWIRL_PERIOD)
            assertTrue(orb.breathPhase >= 0f && orb.breathPhase < 2 * Math.PI)
            assertTrue(orb.ripplePhase >= 0f && orb.ripplePhase < 1f)
        }
    }
}
