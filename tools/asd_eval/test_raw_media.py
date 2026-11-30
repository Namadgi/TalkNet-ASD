"""FFmpeg/PyAV media plumbing tests; no model inference or GPU benchmarking.

Run: python -m unittest tools.asd_eval.test_raw_media
"""

import os
import shutil
import subprocess
import tempfile
import unittest

import av
import numpy as np

from src.ml_models.raw_media import InvalidMediaError, raw_media_command, read_raw_media


class RawMediaCommandTests(unittest.TestCase):
    def test_muxing_queue_is_raised_for_every_input(self):
        # BM-570: FFmpeg 4.2 aborts iPhone Safari WebM with "Too many packets
        # buffered" at its default of 128; those files need about 240. GCS
        # object names carry no extension, so this must not depend on one.
        for path in ('login-original-video', 'clip.webm', 'clip.mp4'):
            with self.subTest(path=path):
                cmd = raw_media_command(path)
                index = cmd.index('-max_muxing_queue_size')
                self.assertGreaterEqual(int(cmd[index + 1]), 1024)
                # Output option: must come after the input and before the output.
                self.assertGreater(index, cmd.index('-i'))
                self.assertLess(index, cmd.index('pipe:1'))


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
class RawMediaTests(unittest.TestCase):
    def make_clip(self, directory, duration='0.4', audio_delay=None, audio=True):
        path = os.path.join(directory, 'source.mkv')
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi',
               '-i', 'color=c=red:size=64x128:rate=30:duration=' + duration]
        if audio:
            if audio_delay is not None:
                cmd += ['-itsoffset', str(audio_delay)]
            cmd += ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=' + duration,
                    '-c:a', 'pcm_s16le']
        cmd += ['-c:v', 'ffv1', path]
        subprocess.run(cmd, check=True, capture_output=True)
        return path

    def test_normalized_shapes_and_rgb_order(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_clip(directory)
            video, audio, timings = read_raw_media(source)
            reference = os.path.join(directory, 'reference.mp4')
            subprocess.run([
                'ffmpeg', '-y', '-loglevel', 'error', '-i', source,
                '-vf', 'scale=-2:640', '-qscale:v', '2', '-async', '1',
                '-r', '25', '-qscale:a', '0', '-ac', '1', '-threads', '10',
                '-ar', '16000', reference,
            ], check=True, capture_output=True)
            with av.open(reference) as container:
                expected_frames = sum(1 for _ in container.decode(video=0))
        # Match the previous normalizer's frame count, including its tail
        # flush behavior (which can vary between FFmpeg versions).
        self.assertEqual(video.shape, (expected_frames, 640, 320, 3))
        self.assertEqual(video.dtype, np.uint8)
        self.assertEqual(audio.dtype, np.int16)
        self.assertAlmostEqual(len(audio) / 16000, 0.4, places=2)
        self.assertGreater(video[..., 0].mean(), 240)
        self.assertLess(video[..., 2].mean(), 10)
        self.assertGreater(timings['normalize_unpack_seconds'], 0)

    def test_ten_second_endpoint_is_inclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            video, audio, _ = read_raw_media(self.make_clip(directory, duration='11'))
        self.assertEqual(len(video), 251)
        self.assertEqual(len(audio), 160640)

    def test_compressed_mp4_mov_and_webm_inputs(self):
        # Exercise the corpus containers and stereo-to-mono resampling, not
        # only the lossless fixture used for exact timestamp assertions.
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_clip(directory)
            for suffix, video_codec, audio_codec in (
                ('mp4', 'libx264', 'aac'),
                ('mov', 'libx264', 'aac'),
                ('webm', 'libvpx-vp9', 'libopus'),
            ):
                with self.subTest(container=suffix):
                    path = os.path.join(directory, 'compressed.' + suffix)
                    subprocess.run([
                        'ffmpeg', '-y', '-loglevel', 'error', '-i', source,
                        '-c:v', video_codec, '-c:a', audio_codec, '-ac', '2', path,
                    ], check=True, capture_output=True)
                    video, audio, _ = read_raw_media(path)
                    self.assertEqual(video.shape[1:], (640, 320, 3))
                    self.assertGreaterEqual(len(video), 10)
                    self.assertEqual(video.dtype, np.uint8)
                    self.assertEqual(audio.ndim, 1)
                    self.assertEqual(audio.dtype, np.int16)
                    self.assertGreater(len(audio), 5000)
                    self.assertGreater(np.abs(audio).max(), 100)

    def test_delayed_audio_keeps_timestamp_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            _, audio, _ = read_raw_media(self.make_clip(directory, audio_delay=0.12))
        np.testing.assert_array_equal(audio[:1600], 0)
        self.assertGreater(np.abs(audio[2500:]).max(), 100)

    def test_missing_audio_and_bad_input_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in (self.make_clip(directory, audio=False), os.path.join(directory, 'missing.mp4')):
                with self.subTest(path=path), self.assertRaises((ValueError, RuntimeError)):
                    read_raw_media(path)

    def test_unreadable_uploads_are_invalid_media(self):
        # These are client errors (HTTP 400), not service faults (HTTP 500).
        with tempfile.TemporaryDirectory() as directory:
            garbage = os.path.join(directory, 'login-original-video')
            with open(garbage, 'wb') as handle:
                # Fixed text, not random bytes: random data is sometimes
                # probed as MP3 and fails with a different message.
                handle.write(b'this is not a video file\n' * 200)
            truncated_webm = os.path.join(directory, 'truncated')
            with open(truncated_webm, 'wb') as handle:
                handle.write(b'\x1aE\xdf\xa3')  # EBML magic, nothing after it
            cases = {
                'video only': self.make_clip(directory, audio=False),
                'text bytes': garbage,
                'truncated webm': truncated_webm,
            }
            for name, path in cases.items():
                with self.subTest(case=name), self.assertRaises(InvalidMediaError):
                    read_raw_media(path)

    def test_missing_local_file_is_a_service_fault(self):
        # The download step should have produced the file; if it is gone that
        # is our bug (HTTP 500), not bad client media.
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                read_raw_media(os.path.join(directory, 'missing.mp4'))

    def test_webm_without_extension_decodes(self):
        # Prod stores uploads as "login-original-video", with no extension.
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'login-original-video')
            subprocess.run([
                'ffmpeg', '-y', '-loglevel', 'error', '-i', self.make_clip(directory, duration='1'),
                '-c:v', 'libvpx-vp9', '-c:a', 'libopus', '-f', 'webm', path,
            ], check=True, capture_output=True)
            video, audio, _ = read_raw_media(path)
        self.assertGreaterEqual(len(video), 20)
        self.assertGreater(len(audio), 10000)

    def test_timeout_stops_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_clip(directory)
            with self.assertRaises(TimeoutError):
                read_raw_media(path, timeout=0.00001)


if __name__ == '__main__':
    unittest.main()
