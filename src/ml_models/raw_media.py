"""Decode source media once into normalized RGB video and PCM16 audio.

FFmpeg writes uncompressed YUV video and PCM16 audio into a timestamped NUT
pipe. PyAV only unpacks raw frames (and converts YUV to RGB), not a second
compressed video/audio stream. Face crops remain in memory downstream.

Video decode runs on the T4's NVDEC hardware block when the build and input
codec allow it (BM-514); otherwise FFmpeg decodes in software on the CPU. The
NUT pipe contract and PyAV unpack are identical on both paths, so only the
decoder selection differs. Any NVDEC failure falls back to software decode.
"""

import functools
import logging
import os
import subprocess
import tempfile
import threading
import time
from typing import List, Optional, Tuple

import av
import numpy as np

from src.ml_models.audio import audio_to_pcm16


log = logging.getLogger(__name__)

FPS = 25
SAMPLE_RATE = 16000
END_SECONDS = 10
# Output-codec thread setting; decoder and filter pools have separate settings.
# This does not impose a total per-request CPU thread cap.
FFMPEG_THREADS = os.getenv('ASD_FFMPEG_THREADS', '2')
# read_video(end_pts=10) includes the frame at exactly 10.0 seconds. Allow
# FFmpeg one extra frame; filter by PTS below, not by a rounded duration.
OUTPUT_SECONDS = END_SECONDS + 2 / FPS

# Decode backend selection (BM-514). 'auto' uses NVDEC when the FFmpeg build and
# input codec support it and falls back to CPU otherwise; 'cpu' forces software
# decode; 'nvdec' prefers NVDEC but still falls back to CPU on failure (logged).
DECODE_BACKEND = os.getenv('ASD_DECODE_BACKEND', 'auto').lower()
# NVDEC scaling location (BM-514 Option A vs B). 'cpu' (default, Option A): decode
# on NVDEC, download frames, scale + convert on CPU. 'npp' (Option B): decode AND
# scale on the GPU via scale_npp, frames stay device-side until a single download —
# the only variant that can actually reclaim decode+scale CPU. Needs an FFmpeg
# built with --enable-libnpp.
NVDEC_SCALE = os.getenv('ASD_NVDEC_SCALE', 'cpu').lower()
# FFprobe codec name -> T4 NVDEC cuvid decoder. VP8 has no NVDEC decoder on
# Turing, so it (and anything unlisted) stays on the CPU software path.
NVDEC_DECODERS = {
    'h264': 'h264_cuvid',
    'hevc': 'hevc_cuvid',
    'h265': 'hevc_cuvid',
    'vp9': 'vp9_cuvid',
}


@functools.lru_cache(maxsize=1)
def nvdec_available() -> bool:
    """True when this FFmpeg build exposes the CUDA hwaccel and a cuvid decoder.

    Probed once and cached: the result is a property of the binary/image, not of
    the request. A build without NVDEC (e.g. stock apt FFmpeg) returns False so
    the service transparently stays on the CPU path.
    """
    try:
        hwaccels = subprocess.run(
            ['ffmpeg', '-hide_banner', '-hwaccels'],
            capture_output=True, text=True, timeout=10,
        )
        if 'cuda' not in hwaccels.stdout:
            return False
        decoders = subprocess.run(
            ['ffmpeg', '-hide_banner', '-decoders'],
            capture_output=True, text=True, timeout=10,
        )
        return any(dec in decoders.stdout for dec in set(NVDEC_DECODERS.values()))
    except Exception:
        return False


def probe_video_codec(path: str, timeout: float = 30) -> Optional[str]:
    """Return the first video stream's codec name (e.g. 'h264'), or None."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', path],
            capture_output=True, text=True, timeout=timeout,
        )
        name = result.stdout.strip().splitlines()
        # ffprobe can emit a trailing comma / extra field (e.g. "hevc,"); take the
        # bare codec token so the NVDEC decoder map still matches (BM-514).
        return name[0].split(',')[0].strip() if name else None
    except Exception:
        return None


def select_nvdec_decoder(codec: Optional[str]) -> Optional[str]:
    """NVDEC decoder for this codec, or None if software decode should be used.

    Honors ASD_DECODE_BACKEND and the one-time NVDEC capability probe.
    """
    if DECODE_BACKEND == 'cpu':
        return None
    if not codec or not nvdec_available():
        return None
    return NVDEC_DECODERS.get(codec)


def raw_media_command(path: str, decoder: Optional[str] = None, gpu_scale: bool = False):
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error']
    # Decoder/hwaccel are input options and must precede -i. When decoder is set
    # the source video is decoded on NVDEC; the audio branch below is unchanged,
    # so the output contract is identical.
    if decoder:
        cmd += ['-hwaccel', 'cuda']
        if gpu_scale:
            # Option B: keep decoded frames on the GPU so scale_npp runs there too.
            cmd += ['-hwaccel_output_format', 'cuda']
        cmd += ['-c:v', decoder]
    if path.lower().endswith('.webm'):
        cmd += ['-fflags', '+genpts']
    if decoder and gpu_scale:
        # Scale + pixel-format on the GPU (NPP); a single hwdownload crosses to host.
        video_filter = 'scale_npp=-2:640:format=yuv420p,hwdownload'
    else:
        # CPU scale (software decode, or NVDEC Option A with host-side scaling).
        video_filter = 'scale=-2:640'
    cmd += [
        '-i', path, '-map', '0:v:0', '-map', '0:a:0',
        '-vf', video_filter, '-r', str(FPS), '-vsync', 'cfr',
        '-c:v', 'rawvideo', '-pix_fmt', 'yuv420p',
        '-async', '1', '-ac', '1', '-ar', str(SAMPLE_RATE),
        '-c:a', 'pcm_s16le', '-threads', FFMPEG_THREADS,
        '-t', str(OUTPUT_SECONDS), '-f', 'nut', 'pipe:1',
    ]
    return cmd


def read_raw_media(path: str, timeout: float = 120) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Return RGB THWC uint8 video, mono PCM16 audio, and stage timings.

    Decode the source video on NVDEC when the build and codec allow it, else in
    software. A failed NVDEC decode falls back to software so a single codec/GPU
    quirk never fails a request; a timeout is not retried. The returned timings
    carry `decode_path` ('nvdec'|'cpu') and `decode_codec` for telemetry.
    """
    codec = probe_video_codec(path)
    decoder = select_nvdec_decoder(codec)

    # Ordered attempts: NVDEC first when selected, software as the final fallback.
    # The fallback always uses plain CPU scaling, even if the NVDEC attempt used
    # GPU scaling (Option B), so a GPU-scale failure still recovers on software.
    gpu_scale = NVDEC_SCALE == 'npp'
    attempts: List[Tuple[str, list]] = []
    if decoder:
        label = 'nvdec_npp' if gpu_scale else 'nvdec'
        attempts.append((label, raw_media_command(path, decoder, gpu_scale=gpu_scale)))
    attempts.append(('cpu', raw_media_command(path, None)))

    for index, (decode_path, command) in enumerate(attempts):
        last = index == len(attempts) - 1
        try:
            video, audio, timings = _decode_pipe(command, timeout)
            timings['decode_path'] = decode_path
            timings['decode_codec'] = codec or 'unknown'
            return video, audio, timings
        except TimeoutError:
            raise
        except (RuntimeError, ValueError):
            if last:
                raise
            log.warning('NVDEC decode failed for %s (codec=%s); falling back to CPU',
                        os.path.basename(path), codec, exc_info=True)


def _decode_pipe(command: list, timeout: float) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Run one FFmpeg decode command and unpack its NUT pipe via PyAV.

    Drain a single interleaved pipe, so neither audio nor video can deadlock
    behind an unread second pipe. Preserve audio timestamp gaps with silence;
    never independently reset the two streams' origins. No MP4 is produced.
    """
    frames = []
    audio_parts = []
    start = time.perf_counter()
    expired = threading.Event()
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)

        def expire():
            expired.set()
            process.kill()

        timer = threading.Timer(timeout, expire)
        timer.daemon = True
        timer.start()
        try:
            with av.open(process.stdout, mode='r', format='nut') as container:
                if not container.streams.video or not container.streams.audio:
                    raise ValueError('Expected video and audio streams')
                for packet in container.demux():
                    for frame in packet.decode():
                        if frame.pts is None:
                            raise ValueError('Normalized frame has no timestamp')
                        position = frame.pts * frame.time_base
                        if packet.stream.type == 'video':
                            if 0 <= position <= END_SECONDS:
                                if len(frames) >= END_SECONDS * FPS + 1:
                                    raise ValueError('Unexpected normalized video frame count')
                                frames.append(frame.to_ndarray(format='rgb24'))
                        elif packet.stream.type == 'audio':
                            if frame.sample_rate != SAMPLE_RATE:
                                raise ValueError('Expected 16000 Hz normalized audio')
                            offset = round(position * SAMPLE_RATE)
                            samples = audio_to_pcm16(frame.to_ndarray())
                            if offset < 0:
                                samples = samples[-offset:]
                                offset = 0
                            # Include one video's frame of audio beyond 10s,
                            # because the last included video frame spans it.
                            stop = (END_SECONDS * FPS + 1) * (SAMPLE_RATE // FPS)
                            if offset < stop and len(samples):
                                audio_parts.append((offset, samples[:stop - offset].copy()))
            returncode = process.wait()
            if expired.is_set():
                raise TimeoutError('Raw media normalization timed out')
            if returncode:
                errors.seek(0)
                raise RuntimeError('FFmpeg raw normalization failed: ' + errors.read(2000).decode(errors='replace'))
        except Exception as exc:
            if process.poll() is None:
                process.kill()
            if expired.is_set():
                raise TimeoutError('Raw media normalization timed out') from exc
            errors.seek(0)
            detail = errors.read(2000).decode(errors='replace')
            if detail:
                raise RuntimeError('Raw media read failed: ' + detail) from exc
            raise
        finally:
            timer.cancel()
            process.stdout.close()
            process.wait()

    unpacked_at = time.perf_counter()
    if not frames or not audio_parts:
        raise ValueError('Normalized media contains no video/audio samples')
    # Copy once into a contiguous video array and release packet/frame buffers.
    video = np.stack(frames)
    audio = np.zeros(max(offset + len(samples) for offset, samples in audio_parts), dtype=np.int16)
    for offset, samples in audio_parts:
        audio[offset:offset + len(samples)] = samples
    return video, audio, {
        'normalize_unpack_seconds': unpacked_at - start,
        'assemble_seconds': time.perf_counter() - unpacked_at,
    }
