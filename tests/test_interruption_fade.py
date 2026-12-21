#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for fading out queued bot audio on interruption."""

import asyncio
import time
import unittest
from unittest.mock import AsyncMock

import numpy as np

from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    CancelFrame,
    InterruptionFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import BaseOutputTransport

from .test_base_output_transport import _make_transport


class _MarkMixer(BaseAudioMixer):
    """Adds nothing, counts the chunks that pass through it."""

    def __init__(self):
        self.mixed = 0

    async def start(self, sample_rate: int):
        pass

    async def stop(self):
        pass

    async def process_frame(self, frame):
        pass

    async def mix(self, audio: bytes) -> bytes:
        self.mixed += 1
        return audio


class TestInterruptionFade(unittest.IsolatedAsyncioTestCase):
    def _audio(self, transport: BaseOutputTransport, samples: int, value: int = 1000):
        return TTSAudioRawFrame(
            audio=np.full(samples, value, dtype=np.int16).tobytes(),
            sample_rate=transport.sample_rate,
            num_channels=1,
        )

    def _stopped(self, transport) -> bool:
        return any(
            isinstance(call.args[0], BotStoppedSpeakingFrame)
            for call in transport.push_frame.call_args_list
        )

    async def _play_and_interrupt(self, transport, queued_samples: int, interruptions: int = 1):
        """Hold the second write, queue audio behind it, interrupt, release.

        Returns the samples written after the held chunk.
        """
        release = asyncio.Event()
        writes = 0

        async def held(frame):
            # The first chunk goes out, which starts the bot speaking; the
            # second holds the write so the rest stays queued.
            # write_frame also gets non-audio frames; count bot audio only.
            nonlocal writes
            if not isinstance(frame, TTSAudioRawFrame):
                return True
            writes += 1
            if writes > 1:
                await release.wait()
            return True

        transport.write_frame = AsyncMock(side_effect=held)
        for _ in range(2):
            await transport.process_frame(
                self._audio(transport, transport.audio_chunk_size // 2), FrameDirection.DOWNSTREAM
            )
        await asyncio.sleep(0.1)
        await transport.process_frame(
            self._audio(transport, queued_samples), FrameDirection.DOWNSTREAM
        )
        for _ in range(interruptions):
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        release.set()
        await asyncio.sleep(0.8)
        # The mixer path also writes mixer-only chunks, which are not bot audio.
        calls = [
            c
            for c in transport.write_frame.call_args_list
            if isinstance(c.args[0], TTSAudioRawFrame)
        ][2:]
        if not calls:
            return np.array([], dtype=np.int16)
        return np.concatenate([np.frombuffer(c.args[0].audio, dtype=np.int16) for c in calls])

    async def test_fade_tail_length(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            tail = await self._play_and_interrupt(transport, transport.sample_rate)  # 1 s queued

            self.assertEqual(len(tail), transport.sample_rate // 4)
            self.assertTrue(self._stopped(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_tail_ramps_to_zero(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            tail = (await self._play_and_interrupt(transport, transport.sample_rate)).astype(int)

            self.assertLessEqual(abs(tail[0] - 1000), 2)
            self.assertLessEqual(abs(tail[-1]), 2)
            self.assertTrue(np.all(np.diff(tail) <= 0))
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_short_queue(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            tail = (await self._play_and_interrupt(transport, transport.sample_rate // 10)).astype(
                int
            )  # 100 ms

            self.assertEqual(len(tail), transport.sample_rate // 10)
            self.assertLessEqual(abs(tail[-1]), 2)
            self.assertTrue(np.all(np.diff(tail) <= 0))
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_off_is_unchanged(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(0)
            tail = await self._play_and_interrupt(transport, transport.sample_rate)

            self.assertEqual(len(tail), 0)
            self.assertTrue(self._stopped(transport))
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_tail_survives_second_interruption(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            tail = await self._play_and_interrupt(transport, transport.sample_rate, interruptions=2)

            self.assertEqual(len(tail), transport.sample_rate // 4)
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_not_applied_when_bot_silent(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            await transport.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.2)

            transport.write_frame.assert_not_called()
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_with_mixer(self):
        mixer = _MarkMixer()
        transport = await _make_transport(mixer=mixer, bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(250)
            tail = await self._play_and_interrupt(transport, transport.sample_rate)

            self.assertEqual(len(tail), transport.sample_rate // 4)
            self.assertGreaterEqual(mixer.mixed, 13)
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_applies_to_senders_created_later(self):
        transport = await _make_transport(bot_vad_stop_secs=0.2)
        try:
            transport.set_interruption_fade_ms(120)
            self.assertEqual(transport._media_senders[None].interruption_fade_ms, 120)
            await transport.register_audio_destination("x")
            transport._params.audio_out_destinations = ["x"]
            await transport.set_transport_ready(
                StartFrame(audio_out_sample_rate=transport.sample_rate)
            )
            self.assertEqual(transport._media_senders["x"].interruption_fade_ms, 120)
        finally:
            await transport.cancel(CancelFrame())


class TestFadeBotStopped(unittest.IsolatedAsyncioTestCase):
    """BotStoppedSpeakingFrame follows the fade tail, with the default fallback timeout."""

    def _audio(self, transport, samples: int):
        return TTSAudioRawFrame(
            audio=np.full(samples, 1000, dtype=np.int16).tobytes(),
            sample_rate=transport.sample_rate,
            num_channels=1,
        )

    async def _interrupt(self, transport, interruptions: list, wait: float):
        """Play, queue 1 s behind a held write, interrupt, release.

        Returns (release time, [(time, frame)] of the downstream BotStoppedSpeakingFrames).
        """
        stopped = []

        async def record(frame, direction=FrameDirection.DOWNSTREAM):
            if isinstance(frame, BotStoppedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
                stopped.append((time.monotonic(), frame))

        transport.push_frame = AsyncMock(side_effect=record)
        release = asyncio.Event()
        writes = 0

        async def held(frame):
            # write_frame also gets non-audio frames; count bot audio only.
            nonlocal writes
            if not isinstance(frame, TTSAudioRawFrame):
                return True
            writes += 1
            if writes > 1:
                await release.wait()
            return True

        transport.write_frame = AsyncMock(side_effect=held)
        for _ in range(2):
            await transport.process_frame(
                self._audio(transport, transport.audio_chunk_size // 2), FrameDirection.DOWNSTREAM
            )
        await asyncio.sleep(0.1)
        await transport.process_frame(
            self._audio(transport, transport.sample_rate), FrameDirection.DOWNSTREAM
        )
        for interruption in interruptions:
            await transport.process_frame(interruption, FrameDirection.DOWNSTREAM)
        released = time.monotonic()
        release.set()
        await asyncio.sleep(wait)
        return released, stopped

    async def test_bot_stopped_right_after_tail(self):
        transport = await _make_transport()
        try:
            transport.set_interruption_fade_ms(250)
            interruption = InterruptionFrame()
            released, stopped = await self._interrupt(transport, [interruption], 1.0)

            self.assertEqual(len(stopped), 1)
            at, frame = stopped[0]
            self.assertLess(at - released, 0.25 + 0.15)
            self.assertTrue(frame.interrupted)
            self.assertEqual(frame.interruption_id, interruption.interruption_id)
        finally:
            await transport.cancel(CancelFrame())

    async def test_bot_stopped_once_with_second_interruption(self):
        transport = await _make_transport()
        try:
            transport.set_interruption_fade_ms(250)
            first = InterruptionFrame()
            _, stopped = await self._interrupt(transport, [first, InterruptionFrame()], 1.0)

            self.assertEqual(len(stopped), 1)
            self.assertEqual(stopped[0][1].interruption_id, first.interruption_id)
        finally:
            await transport.cancel(CancelFrame())

    async def test_fade_off_bot_stopped_immediately(self):
        transport = await _make_transport()
        try:
            transport.set_interruption_fade_ms(0)
            interruption = InterruptionFrame()
            released, stopped = await self._interrupt(transport, [interruption], 0.3)

            self.assertEqual(len(stopped), 1)
            self.assertLess(stopped[0][0] - released, 0.1)
            self.assertEqual(stopped[0][1].interruption_id, interruption.interruption_id)
        finally:
            await transport.cancel(CancelFrame())
