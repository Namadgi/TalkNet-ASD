"""FFmpeg/PyAV media plumbing tests; no model inference or GPU benchmarking.

Run: python -m unittest tools.asd_eval.test_raw_media
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import av
import numpy as np

from src.ml_models import raw_media
from src.ml_models.raw_media import (
    probe_video_codec,
    raw_media_command,
    read_raw_media,
    select_nvdec_decoder,
)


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

    def test_timeout_stops_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_clip(directory)
            with self.assertRaises(TimeoutError):
                read_raw_media(path, timeout=0.00001)


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
class DecodeBackendTests(unittest.TestCase):
    """NVDEC selection, codec probe, and CPU fallback (BM-514).

    These run on CPU-only hosts: NVDEC itself is not exercised, but the codec
    probe, decoder-selection policy, and the fallback-to-CPU path are.
    """

    def make_h264(self, directory):
        path = os.path.join(directory, 'clip.mp4')
        subprocess.run(
            ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi',
             '-i', 'color=c=red:size=64x128:rate=30:duration=0.4',
             '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=0.4',
             '-c:v', 'libx264', '-c:a', 'aac', path],
            check=True, capture_output=True)
        return path

    def test_probe_reports_codec(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(probe_video_codec(self.make_h264(directory)), 'h264')

    def test_probe_missing_file_returns_none(self):
        self.assertIsNone(probe_video_codec('/no/such/file.mp4'))

    def test_probe_strips_trailing_comma(self):
        # ffprobe can report e.g. "hevc," on some inputs; the bare token must map.
        with mock.patch('subprocess.run') as run:
            run.return_value = subprocess.CompletedProcess([], 0, stdout='hevc,\n', stderr='')
            self.assertEqual(probe_video_codec('x.mp4'), 'hevc')

    def test_command_adds_nvdec_decoder_flags(self):
        cmd = raw_media_command('clip.mp4', 'h264_cuvid')
        self.assertIn('-hwaccel', cmd)
        self.assertEqual(cmd[cmd.index('-c:v')], '-c:v')
        self.assertEqual(cmd[cmd.index('-hwaccel') + 1], 'cuda')
        # Decoder/hwaccel must precede the input.
        self.assertLess(cmd.index('h264_cuvid'), cmd.index('-i'))
        # CPU command is byte-identical to the pre-BM-514 command.
        self.assertNotIn('-hwaccel', raw_media_command('clip.mp4'))

    def test_gpu_scale_command_uses_npp_and_stays_on_gpu(self):
        # Option B: decode + scale on the GPU, single hwdownload to host.
        cmd = ' '.join(raw_media_command('clip.mp4', 'h264_cuvid', gpu_scale=True))
        self.assertIn('-hwaccel_output_format cuda', cmd)
        self.assertIn('scale_npp=-2:640:format=yuv420p,hwdownload', cmd)
        self.assertNotIn('-vf scale=-2:640 ', cmd)
        # Option A (default) keeps CPU scaling and no hwdownload.
        cpu_scale = ' '.join(raw_media_command('clip.mp4', 'h264_cuvid'))
        self.assertIn('-vf scale=-2:640', cpu_scale)
        self.assertNotIn('scale_npp', cpu_scale)
        self.assertNotIn('hwaccel_output_format', cpu_scale)

    def test_selection_honors_backend_and_availability(self):
        with mock.patch.object(raw_media, 'nvdec_available', return_value=True):
            self.assertEqual(select_nvdec_decoder('h264'), 'h264_cuvid')
            self.assertEqual(select_nvdec_decoder('vp9'), 'vp9_cuvid')
            self.assertIsNone(select_nvdec_decoder('vp8'))  # no Turing NVDEC
            self.assertIsNone(select_nvdec_decoder(None))
            with mock.patch.object(raw_media, 'DECODE_BACKEND', 'cpu'):
                self.assertIsNone(select_nvdec_decoder('h264'))
        with mock.patch.object(raw_media, 'nvdec_available', return_value=False):
            self.assertIsNone(select_nvdec_decoder('h264'))

    def test_nvdec_failure_falls_back_to_cpu(self):
        # Force an NVDEC attempt with a decoder this (CPU) FFmpeg lacks, so the
        # first attempt fails and the software fallback must still succeed.
        with tempfile.TemporaryDirectory() as directory:
            path = self.make_h264(directory)
            with mock.patch.object(raw_media, 'select_nvdec_decoder', return_value='h264_cuvid'):
                video, audio, timings = read_raw_media(path)
        self.assertEqual(video.shape[1:], (640, 320, 3))
        self.assertEqual(video.dtype, np.uint8)
        self.assertGreater(len(audio), 0)
        self.assertEqual(timings['decode_path'], 'cpu')
        self.assertEqual(timings['decode_codec'], 'h264')

    def test_cpu_path_tags_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, timings = read_raw_media(self.make_h264(directory))
        self.assertEqual(timings['decode_path'], 'cpu')
        self.assertEqual(timings['decode_codec'], 'h264')


if __name__ == '__main__':
    unittest.main()
