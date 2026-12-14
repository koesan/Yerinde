package com.example.spaceprogramhello.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.platform.LocalAudioEffectPlayer
import com.pico.spatial.ui.platform.SpatialSoundEffect

private val STARTER_PROMPTS = listOf(
    "Analyze Room",
    "Suggest Living Set",
    "Build Reading Corner",
)

private val WELCOME_ORB_SIZE = 152.dp
private val DOCKED_ORB_SIZE = 112.dp

/**
 * Spatial AI Room Designer with two states:
 * - Front-center welcome at startup (`docked == false`): animated liquid-glass orb + spacious
 *   translucent welcome & command panel with clear voice/text guidance and quick-start prompts.
 * - Docked side assistant (`docked == true`): compact right-side orb and quick command panel that
 *   leaves the center of the room completely open while furnishing.
 */
@Composable
internal fun AiAssistantPanel(
    motion: PanelMotion,
    docked: Boolean,
    response: String?,
    note: String?,
    busy: Boolean,
    proposalCount: Int,
    onAsk: (String) -> Unit,
    onPlace: () -> Unit,
    onToggleDock: () -> Unit,
) {
    var question by rememberSaveable { mutableStateOf("") }
    var voiceAttentive by rememberSaveable { mutableStateOf(false) }
    val scroll = rememberScrollState()
    val keyboard = LocalSoftwareKeyboardController.current
    val focus = LocalFocusManager.current
    val sounds = LocalAudioEffectPlayer.current
    LaunchedEffect(response) { scroll.scrollTo(0) }

    fun submit(prompt: String) {
        if (busy || prompt.isBlank()) return
        keyboard?.hide()
        focus.clearFocus()
        voiceAttentive = false
        onAsk(prompt.trim())
    }

    val orbState = when {
        busy -> OrbState.Thinking
        voiceAttentive || question.isNotBlank() -> OrbState.Listening
        else -> OrbState.Idle
    }

    Column(
        Modifier.fillMaxSize().padding(horizontal = 6.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Column(
            Glass.panel(Modifier.fillMaxWidth()).padding(horizontal = 20.dp, vertical = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            // Top bar with clear title and Dock/Expand toggle.
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = if (docked) "AI Designer" else "AI Room Designer",
                        modifier = Modifier.semantics { heading() },
                        color = Glass.TextPrimary,
                        style = if (docked) Glass.Section else Glass.Title,
                        maxLines = 1,
                    )
                    Text(
                        text = if (docked) "Docked on side" else "Voice & text spatial interior assistant",
                        color = Glass.TextMuted,
                        style = Glass.Detail,
                        maxLines = 1,
                    )
                }
                GlassAction(
                    label = if (docked) "Expand AI" else "Dock to Side",
                    glyph = StudioGlyph.Dock,
                    onClick = onToggleDock,
                )
            }

            // Animated iridescent liquid-glass AI orb.
            VoiceOrb(
                state = orbState,
                onClickLabel = if (docked) "Expand AI Room Designer" else "Toggle attentive listening",
                onClick = {
                    if (docked) {
                        onToggleDock()
                        sounds.playSystem(SpatialSoundEffect.StateOn)
                    } else {
                        voiceAttentive = !voiceAttentive
                        sounds.playSystem(if (voiceAttentive) SpatialSoundEffect.StateOn else SpatialSoundEffect.StateOff)
                    }
                },
                modifier = Modifier.size(if (docked) DOCKED_ORB_SIZE else WELCOME_ORB_SIZE),
                enabled = !busy,
            )

            Text(
                text = when {
                    busy -> "Thinking about your room layout…"
                    voiceAttentive -> "Listening — choose a prompt below or type a request"
                    docked -> "Tap orb to expand or ask a quick layout question"
                    else -> "Welcome! Ask me to analyze your room, check furniture fit, or arrange a full set."
                },
                color = Glass.TextMuted,
                style = Glass.Detail,
                textAlign = TextAlign.Center,
            )

            // Quick-start prompt pills (always visible in welcome mode for effortless discovery).
            if (!docked) {
                Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
                ) {
                    STARTER_PROMPTS.forEach { prompt ->
                        GlassAction(
                            label = prompt,
                            enabled = !busy,
                            modifier = Modifier.weight(1f),
                            onClick = { submit(prompt) },
                        )
                    }
                }
            }

            // Clear text command bar.
            StudioInput(
                value = question,
                onValueChange = { question = it },
                placeholder = if (docked) "Ask AI about your room…" else "Type a request (e.g., Will the sofa fit?)",
                buttonLabel = "Ask",
                glyph = StudioGlyph.Sparkle,
                busy = busy,
                onSubmit = {
                    if (!busy && question.isNotBlank()) {
                        submit(question)
                        question = ""
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            )

            // AI answer & verified one-tap placement card.
            if (response != null && !busy) {
                val maxHeight = if (docked) 110.dp else 130.dp
                Column(
                    Glass.well(Modifier.fillMaxWidth()).padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Column(
                        Modifier.fillMaxWidth().heightIn(max = maxHeight).verticalScroll(scroll),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(response, color = Glass.TextPrimary, style = Glass.Detail)
                        if (!note.isNullOrBlank()) StudioNote(note)
                    }
                    if (proposalCount > 0) {
                        val label = if (proposalCount == 1) "Place Suggested Item" else "Place $proposalCount Suggested Items"
                        GlassAction(label, Modifier.fillMaxWidth(), primary = true, onClick = onPlace)
                    }
                }
            }
        }

        ModuleHandles(motion, "AI room designer")
    }
}
