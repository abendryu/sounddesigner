import unittest

import numpy as np
from scipy import signal

from room_echo import reduce_room_echo


class RoomEchoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Vary pitch and articulation. The known silent gaps let us measure
        # reflections without mistaking changes in voice level for improvement.
        cls.sr = 16000
        t = np.arange(12 * cls.sr) / cls.sr
        pitch = 112 + 29 * np.sin(2.6 * t) + 16 * np.sin(5.2 * t)
        phase = np.cumsum(2 * np.pi * pitch / cls.sr)
        voiced = sum(np.sin(k * phase) / k for k in range(1, 16))
        noise = np.random.default_rng(31).standard_normal(len(t))
        highpass = signal.butter(2, 1500, "highpass", fs=cls.sr, output="sos")
        consonants = signal.sosfilt(highpass, noise)
        syllables = np.sin(2 * np.pi * (3.3 * t + .09 * np.sin(1.3 * t)))
        phrase_time = np.mod(t, 1.5)
        speech = (.25 * voiced + .1 * consonants) * (.12 + .88 * syllables**2)
        cls.dry = np.where(phrase_time < .94, speech, 0).astype(np.float32)
        cls.late = (phrase_time > 1.02) & (phrase_time < 1.18)
        cls.voice = phrase_time < .88

    def test_dry_speech_is_untouched(self):
        out, report = reduce_room_echo(self.dry.copy(), self.sr)
        self.assertFalse(report["applied"])
        np.testing.assert_array_equal(out, self.dry)

    def test_slapback_delay_and_residual(self):
        delay = round(.087 * self.sr)
        wet = self.dry.copy()
        wet[delay:] += .42 * self.dry[:-delay]
        out, report = reduce_room_echo(wet, self.sr)
        self.assertAlmostEqual(report["echo_delay_ms"], 87, delta=.2)
        self.assertLess(np.linalg.norm(out - self.dry), .48 * np.linalg.norm(wet - self.dry))

    def test_diffuse_tail_relative_to_active_voice(self):
        t = np.arange(self.sr // 2) / self.sr
        impulse = np.random.default_rng(62).standard_normal(len(t)) * np.exp(-np.log(1000) * t / .54)
        impulse[t < .028] = 0
        impulse *= .7 / np.linalg.norm(impulse)
        impulse[0] = 1
        wet = signal.oaconvolve(self.dry, impulse.astype(np.float32))[:len(self.dry)]
        out, report = reduce_room_echo(wet, self.sr)
        self.assertTrue(report["reverb_reduced"])
        self.assertEqual(out.shape, self.dry.shape)
        tail_before = np.linalg.norm(wet[self.late]) / np.linalg.norm(wet[self.voice])
        tail_after = np.linalg.norm(out[self.late]) / np.linalg.norm(out[self.voice])
        self.assertLess(tail_after, .8 * tail_before)
