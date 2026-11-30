import json
import logging
import time
import os
import shutil
import tempfile
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from fastapi import UploadFile, HTTPException
import numpy as np
import torch
import asyncio
from typing import Optional, List, Dict, Any, Tuple
from src.models import GCSRequest, ResponseModel
from src.ml_models.mono import Mono
from src.ml_models.raw_media import InvalidMediaError, read_raw_media

# OpenTelemetry imports
import uuid
from opentelemetry import trace, metrics, context as otel_context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
from opentelemetry.exporter.cloud_monitoring import CloudMonitoringMetricsExporter
from opentelemetry.trace import Status, StatusCode


class MonoService:
    def __init__(self):
        self.initialized = False
        self.device = None
        self.model = None
        # Pool sizes limit concurrently executing stages, not queued requests.
        # Download/normalization runs up to ASD_CPU_WORKERS in parallel; the
        # single inference worker serializes face detection, CPU face features,
        # and TalkNet. Bound request admission separately in the serving config.
        cpu_workers = max(1, int(os.getenv("ASD_CPU_WORKERS", "2")))
        self._cpu_pool = ThreadPoolExecutor(max_workers=cpu_workers, thread_name_prefix="asd-cpu")
        self._gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asd-gpu")
        self._setup_telemetry()
        self.initialize()

    @staticmethod
    def _in_otel_context(ctx, fn, *args):
        """Run fn inside a captured OTel context so spans created in a worker
        thread nest under the request span (contextvars don't cross threads)."""
        token = otel_context.attach(ctx)
        try:
            return fn(*args)
        finally:
            otel_context.detach(token)

    def _setup_telemetry(self) -> None:
        """Initialize OpenTelemetry tracer and meter for GCP."""
        # Identify instances and workers uniquely using Cloud Run Instance ID and PID
        instance_id = os.getenv("CLOUD_RUN_INSTANCE", os.getenv("HOSTNAME", str(uuid.uuid4())))
        process_id = os.getpid()
        host_id = f"{instance_id}-{process_id}"

        resource = Resource.create({
            "service.name": "ml-asd",
            "host.id": host_id
        })

        # Tracing
        trace.set_tracer_provider(TracerProvider(resource=resource))
        tracer_provider = trace.get_tracer_provider()
        tracer_provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
        self.tracer = trace.get_tracer(__name__)

        # Metrics
        reader = PeriodicExportingMetricReader(
            exporter=CloudMonitoringMetricsExporter(),
            export_interval_millis=60000,
        )
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader], resource=resource))
        self.meter = metrics.get_meter(__name__)

        # Metric instruments. HTTP-level request count + duration are now recorded
        # by the app-level FastAPI middleware (http.server.request.*); keep the
        # per-step histograms below, which the middleware does not capture.
        self.preprocess_duration = self.meter.create_histogram(
            name="mono_preprocess_duration_seconds",
            description="Duration of preprocessing operations",
            unit="s",
        )
        self.inference_duration = self.meter.create_histogram(
            name="mono_inference_duration_seconds",
            description="Duration of inference operations",
            unit="s",
        )
        self.postprocess_duration = self.meter.create_histogram(
            name="mono_postprocess_duration_seconds",
            description="Duration of postprocessing operations",
            unit="s",
        )

    def initialize(self):
        try:
            with self.tracer.start_as_current_span("model_initialization") as span:
                span.set_attribute("device.type", "cuda" if torch.cuda.is_available() else "cpu")
                self.initialized = True
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model = Mono()
                self.model.load_state_dict(torch.load('src/model_weights/mono.pth'))
                self.model.to(self.device)
                span.set_status(Status(StatusCode.OK))
                span.set_attribute("model.loaded", True)
        except Exception as e:
            with self.tracer.start_as_current_span("model_initialization") as span:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.set_attribute("model.loaded", False)
            self.initialized = False
            raise HTTPException(status_code=500, detail="Failed to initialize model")

    def _preprocess_stage(self, data: Any) -> Tuple[np.ndarray, np.ndarray]:
        """CPU/IO stage: download + ffmpeg normalize. Runs in the CPU pool."""
        with self.tracer.start_as_current_span("preprocess") as preprocess_span:
            step_start_time = time.time()
            X, audio = self.preprocess(data)
            preprocess_duration = time.time() - step_start_time
            self.preprocess_duration.record(preprocess_duration)
            preprocess_span.set_attribute("duration_seconds", preprocess_duration)
            preprocess_span.set_attribute("media_mode", "raw")
            preprocess_span.set_attribute("audio_samples", len(audio))
            return X, audio

    def _inference_stage(self, X: np.ndarray, audio: np.ndarray) -> Any:
        """GPU stage: face detection + TalkNet. Runs in the single-worker GPU pool."""
        with self.tracer.start_as_current_span("inference") as inference_span:
            step_start_time = time.time()
            Y = self.inference(X, audio)
            inference_duration = time.time() - step_start_time
            self.inference_duration.record(inference_duration)
            inference_span.set_attribute("duration_seconds", inference_duration)
            return Y

    async def process_video(self, data: Any) -> ResponseModel:
        """
        Asynchronously process video with telemetry instrumentation.

        Blocking stages run in bounded thread pools so the event loop stays free
        and concurrent requests overlap: while one request holds the GPU, another
        can be downloading/decoding on the CPU pool.
        """
        loop = asyncio.get_running_loop()
        with self.tracer.start_as_current_span("mono_process_video") as span:
            try:
                span.set_attribute("service.name", "mono_service")
                span.set_attribute("operation", "process_video")
                overall_start_time = time.time()
                ctx = otel_context.get_current()

                # Preprocess (CPU/IO pool)
                X, audio = await loop.run_in_executor(
                    self._cpu_pool, self._in_otel_context, ctx, self._preprocess_stage, data
                )

                # Inference (GPU pool, serialized)
                Y = await loop.run_in_executor(
                    self._gpu_pool, self._in_otel_context, ctx, self._inference_stage, X, audio
                )

                # Postprocess + form response (light CPU, inline on the event loop)
                with self.tracer.start_as_current_span("postprocess") as postprocess_span:
                    step_start_time = time.time()
                    if len(Y) == 0:
                        response = self.form_response(code=2)
                    else:
                        res = self.postprocess(Y)
                        response = self.form_response(result=res)
                    postprocess_duration = time.time() - step_start_time
                    self.postprocess_duration.record(postprocess_duration)
                    postprocess_span.set_attribute("duration_seconds", postprocess_duration)
                    postprocess_span.set_attribute("response.code", response.code)
                    postprocess_span.set_attribute("response.score", response.score)

                overall_duration = time.time() - overall_start_time

                span.set_attribute("overall_duration_seconds", overall_duration)
                span.set_attribute("response_code", response.code)
                span.set_attribute("response_description", response.description)
                span.set_attribute("score", response.score)
                span.set_status(Status(StatusCode.OK))
                return response
            except HTTPException as e:
                # Preserve the real status code (400/404/502/...) from the
                # stages instead of masking everything as 500.
                span.set_status(Status(StatusCode.ERROR, str(e.detail)))
                span.set_attribute("error", True)
                span.set_attribute("error_message", str(e.detail))
                span.set_attribute("http_status", e.status_code)
                raise
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.set_attribute("error", True)
                span.set_attribute("error_message", str(e))
                raise HTTPException(status_code=500, detail=str(e))

    def preprocess(self, data: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform raw input into model input data.
        :param data: Input data (either file upload or GCS request)
        :return: tuple of (RGB video frames, mono PCM16 audio samples)
        """
        if data is None:
            raise HTTPException(status_code=400, detail="Input data is required")

        cur_time = time.time()

        # Each request gets an isolated working directory so concurrent requests
        # never share input/temp file paths. Removed on the way out.
        work_dir = tempfile.mkdtemp(prefix="asd_")
        try:
            if isinstance(data, UploadFile):
                # Handle file upload
                with self.tracer.start_as_current_span("upload_file_handling") as span:
                    span.set_attribute("input_type", "upload_file")
                    span.set_attribute("file_name", getattr(data, 'filename', 'unknown'))
                    start_ts = time.time()
                    media_path = os.path.join(work_dir, "input.mp4")
                    with open(media_path, 'wb') as out_file:
                        content = data.file.read()
                        out_file.write(content)
                    duration = time.time() - start_ts
                    span.set_attribute("upload_duration_seconds", duration)
                    span.set_attribute("file_size_bytes", len(content))
            else:
                # Handle GCS request
                with self.tracer.start_as_current_span("gcs_request_handling") as span:
                    try:
                        gcs_request: GCSRequest = data
                    except Exception as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, "Invalid GCS request format"))
                        raise HTTPException(status_code=400, detail=f"Invalid GCS request format: {str(e)}")

                    if not gcs_request.instances or len(gcs_request.instances) == 0:
                        span.set_status(Status(StatusCode.ERROR, "No instances provided"))
                        raise HTTPException(status_code=400, detail="No instances provided in GCS request")

                    try:
                        instance = gcs_request.instances[0]
                    except (IndexError, TypeError) as e:
                        span.record_exception(e)
                        span.set_status(Status(StatusCode.ERROR, "No usable instances provided"))
                        raise HTTPException(status_code=400, detail="No valid instances provided in GCS request")
                    if not instance.token or not instance.bucket_name or not instance.object_name:
                        span.set_status(Status(StatusCode.ERROR, "Missing GCS parameters"))
                        raise HTTPException(status_code=400, detail="Missing required GCS parameters")

                    span.set_attribute("gcs.bucket_name", instance.bucket_name)
                    span.set_attribute("gcs.object_name", instance.object_name)

                    result_object_name = os.path.basename(instance.object_name) or "input.media"
                    media_path = os.path.join(work_dir, result_object_name)
                    self._download_gcs(
                        instance.token, instance.bucket_name, instance.object_name, media_path
                    )

            logging.info(f"DL: {time.time() - cur_time:.4f}s")

            # Decode and normalize directly into raw arrays, avoiding an MP4 roundtrip.
            with self.tracer.start_as_current_span("media_normalization") as read_span:
                try:
                    video, audio, timings = read_raw_media(media_path)
                    read_span.set_attribute("media_mode", "raw")
                    read_span.set_attribute("audio_samples", len(audio))
                    read_span.set_attribute("video_frames", len(video))
                    for name, value in timings.items():
                        read_span.set_attribute(name, value)
                    read_span.set_status(Status(StatusCode.OK))
                    # VP includes download and pipe processing; IP is array assembly.
                    logging.info(f"VP: {time.time() - cur_time - timings['assemble_seconds']:.4f}s")
                    logging.info(f"IP: {timings['assemble_seconds']:.4f}s")
                    return video, audio
                except HTTPException:
                    raise
                except InvalidMediaError as e:
                    # The upload itself is not decodable media: a client error.
                    logging.warning(f"Invalid media: {str(e)[:1000]}")
                    read_span.record_exception(e)
                    read_span.set_status(Status(StatusCode.ERROR, "Invalid media"))
                    raise HTTPException(status_code=400, detail="Invalid or unreadable media")
                except Exception as e:
                    logging.error(f"Failed to read video data: {type(e).__name__}: {str(e)[:1000]}")
                    read_span.record_exception(e)
                    read_span.set_status(Status(StatusCode.ERROR, "Failed to read video data"))
                    raise HTTPException(status_code=500, detail="Failed to read video data")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _download_gcs(self, token: str, bucket_name: str, object_name: str, dest_path: str) -> None:
        """Stream a GCS object to dest_path via an authenticated GET.

        Uses urllib with list-free header args: the bearer token never reaches a
        shell or a process argv, closing the injection and token-leak holes of
        the previous os.system(curl) call.
        """
        object_encoded_name = object_name.replace('/', '%2F')
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{bucket_name}"
            f"/o/{object_encoded_name}?alt=media"
        )
        with self.tracer.start_as_current_span("gcs_download") as download_span:
            start_ts = time.time()
            request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response, \
                        open(dest_path, 'wb') as out_file:
                    shutil.copyfileobj(response, out_file)
            except urllib.error.HTTPError as e:
                download_span.set_status(Status(StatusCode.ERROR, "GCS download failed"))
                download_span.set_attribute("http_status", e.code)
                raise HTTPException(status_code=404, detail="Failed to download file from GCS")
            except urllib.error.URLError as e:
                download_span.record_exception(e)
                download_span.set_status(Status(StatusCode.ERROR, "GCS download failed"))
                raise HTTPException(status_code=502, detail="Failed to download file from GCS")
            download_span.set_attribute("download_duration_seconds", time.time() - start_ts)
            download_span.set_attribute("download_success", True)

    def inference(self, X: np.ndarray, audio: np.ndarray) -> Optional[Any]:
        """
        Internal inference methods
        :param X: Input video data
        :param audio: Normalized 16 kHz mono int16 audio
        :return: output
        """
        if not self.initialized:
            raise HTTPException(status_code=503, detail="Model not initialized")

        if X is None or audio is None:
            raise HTTPException(status_code=400, detail="Invalid input parameters")

        with self.tracer.start_as_current_span("model_inference") as span:
            span.set_attribute("video_frames", len(X))
            span.set_attribute("audio_samples", len(audio))
            span.set_attribute("device", str(self.device))
            try:
                self.model.eval()
                with self.tracer.start_as_current_span("torch_inference"):
                    with torch.no_grad():
                        y = self.model(X, audio, self.device)
                span.set_attribute("prediction_success", True)
                span.set_status(Status(StatusCode.OK))
                return y
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, f"Inference error: {str(e)}"))
                span.set_attribute("prediction_success", False)
                raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    def postprocess(self, y: Any) -> np.ndarray:
        """
        Return inference result.
        :param y: Model output
        :return: result
        """
        with self.tracer.start_as_current_span("postprocess_outputs") as span:
            try:
                if not isinstance(y, (list, np.ndarray)) or len(y) == 0:
                    span.set_status(Status(StatusCode.ERROR, "Invalid model output"))
                    raise HTTPException(status_code=500, detail="Invalid model output")
                result = np.round((np.mean(np.array(y), axis=0)), 1).astype(float)
                try:
                    # Add basic stats
                    result_np = np.array(result)
                    span.set_attribute("result.mean", float(np.mean(result_np)))
                    span.set_attribute("result.min", float(np.min(result_np)))
                    span.set_attribute("result.max", float(np.max(result_np)))
                except Exception:
                    pass
                span.set_status(Status(StatusCode.OK))
                return result
            except Exception as e:
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, f"Post-processing error: {str(e)}"))
                raise HTTPException(status_code=500, detail=f"Post-processing error: {str(e)}")

    def form_response(self, code: Optional[int] = None, result: float = 0.0) -> ResponseModel:
        descriptions = [
            'Successful check',
            'Person is not speaking',
            'No face present',
        ]

        with self.tracer.start_as_current_span("form_response") as span:
            if code != 2:
                result = round((result > 0).mean() * 100, 2)
                code = int(result < 4.0)

            if result < 10:
                score = round((result / 10) * 50, 2)
            else:
                score = round(50 + (result - 10) * 5 / 9, 2)

            try:
                description = descriptions[code]
            except (IndexError, TypeError):
                description = "Unknown response state"
                span.set_status(Status(StatusCode.ERROR, "Invalid response code generated"))
                span.set_attribute("response.code_invalid", True)

            response = ResponseModel(
                code=code,
                description=description,
                result=result,
                score=score
            )

            span.set_attribute("response.code", response.code)
            span.set_attribute("response.description", response.description)
            span.set_attribute("response.score", response.score)
            span.set_attribute("response.result", float(response.result) if isinstance(response.result, (int, float)) else 0.0)
            span.set_status(Status(StatusCode.OK))
            return response
