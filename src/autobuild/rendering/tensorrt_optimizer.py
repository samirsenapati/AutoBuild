"""
TensorRT optimization for real-time inference.

Converts PyTorch models to TensorRT for faster GPU inference.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class OptimizationConfig:
    """TensorRT optimization configuration."""

    fp16: bool = True  # Use FP16 precision
    int8: bool = False  # Use INT8 quantization
    max_batch_size: int = 1
    workspace_size_mb: int = 1024
    dynamic_shapes: bool = False
    min_shape: tuple[int, ...] = (1, 3, 256, 256)
    opt_shape: tuple[int, ...] = (1, 3, 512, 512)
    max_shape: tuple[int, ...] = (1, 3, 1024, 1024)


@dataclass
class OptimizationResult:
    """Result of model optimization."""

    success: bool
    engine_path: Optional[str] = None
    original_latency_ms: float = 0.0
    optimized_latency_ms: float = 0.0
    speedup: float = 1.0
    error_message: Optional[str] = None


class TensorRTOptimizer:
    """
    Optimizes PyTorch models using TensorRT.

    Provides significant speedups for real-time inference on NVIDIA GPUs.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        config: Optional[OptimizationConfig] = None,
    ):
        """Initialize TensorRT optimizer.

        Args:
            cache_dir: Directory to cache optimized engines
            config: Optimization configuration
        """
        self.cache_dir = Path(cache_dir or Path.home() / ".autobuild" / "tensorrt_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or OptimizationConfig()

        self._trt_available = self._check_tensorrt()

    def _check_tensorrt(self) -> bool:
        """Check if TensorRT is available."""
        try:
            import tensorrt  # noqa

            return True
        except ImportError:
            return False

    @property
    def is_available(self) -> bool:
        """Check if TensorRT optimization is available."""
        return self._trt_available

    def optimize_model(
        self,
        model,
        model_name: str,
        input_shape: tuple[int, ...],
        force_rebuild: bool = False,
    ) -> OptimizationResult:
        """Optimize a PyTorch model with TensorRT.

        Args:
            model: PyTorch model to optimize
            model_name: Name for the optimized engine
            input_shape: Input tensor shape (N, C, H, W)
            force_rebuild: Force rebuild even if cached

        Returns:
            Optimization result
        """
        engine_path = self.cache_dir / f"{model_name}.trt"

        # Check cache
        if engine_path.exists() and not force_rebuild:
            return OptimizationResult(
                success=True,
                engine_path=str(engine_path),
            )

        if not self._trt_available:
            return OptimizationResult(
                success=False,
                error_message="TensorRT not available",
            )

        try:
            import time

            import torch

            # Measure original latency
            model.eval()
            device = next(model.parameters()).device
            dummy_input = torch.randn(input_shape, device=device)

            # Warmup
            for _ in range(10):
                with torch.no_grad():
                    _ = model(dummy_input)

            # Measure
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                with torch.no_grad():
                    _ = model(dummy_input)
            torch.cuda.synchronize()
            original_latency = (time.perf_counter() - start) / 100 * 1000

            # Convert to TensorRT
            optimized_model = self._convert_to_tensorrt(model, input_shape)

            # Measure optimized latency
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                with torch.no_grad():
                    _ = optimized_model(dummy_input)
            torch.cuda.synchronize()
            optimized_latency = (time.perf_counter() - start) / 100 * 1000

            # Save engine
            self._save_engine(optimized_model, engine_path)

            return OptimizationResult(
                success=True,
                engine_path=str(engine_path),
                original_latency_ms=original_latency,
                optimized_latency_ms=optimized_latency,
                speedup=original_latency / max(optimized_latency, 0.001),
            )

        except Exception as e:
            return OptimizationResult(
                success=False,
                error_message=str(e),
            )

    def _convert_to_tensorrt(self, model, input_shape: tuple[int, ...]):
        """Convert PyTorch model to TensorRT."""
        import torch

        try:
            import torch_tensorrt

            # Compile with torch_tensorrt
            inputs = [
                torch_tensorrt.Input(
                    min_shape=self.config.min_shape,
                    opt_shape=self.config.opt_shape,
                    max_shape=self.config.max_shape,
                    dtype=torch.float16 if self.config.fp16 else torch.float32,
                )
            ]

            enabled_precisions = {torch.float32}
            if self.config.fp16:
                enabled_precisions.add(torch.float16)
            if self.config.int8:
                enabled_precisions.add(torch.int8)

            trt_model = torch_tensorrt.compile(
                model,
                inputs=inputs,
                enabled_precisions=enabled_precisions,
                workspace_size=self.config.workspace_size_mb * 1024 * 1024,
            )

            return trt_model

        except ImportError:
            # Fallback to ONNX -> TensorRT path
            return self._convert_via_onnx(model, input_shape)

    def _convert_via_onnx(self, model, input_shape: tuple[int, ...]):
        """Convert via ONNX intermediate format."""
        import tempfile

        import torch

        # Export to ONNX
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx_path = f.name

        dummy_input = torch.randn(input_shape, device=next(model.parameters()).device)
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}
            if self.config.dynamic_shapes
            else None,
            opset_version=17,
        )

        # Convert ONNX to TensorRT
        trt_model = self._onnx_to_tensorrt(onnx_path)

        # Cleanup
        os.unlink(onnx_path)

        return trt_model

    def _onnx_to_tensorrt(self, onnx_path: str):
        """Convert ONNX model to TensorRT engine."""
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)

        # Parse ONNX
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                raise RuntimeError("ONNX parsing failed")

        # Build config
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.config.workspace_size_mb * 1024 * 1024)

        if self.config.fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        if self.config.int8 and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)

        # Build engine
        engine = builder.build_serialized_network(network, config)

        return TRTEngine(engine, logger)

    def _save_engine(self, engine, path: Path) -> None:
        """Save TensorRT engine to file."""
        if hasattr(engine, "serialize"):
            with open(path, "wb") as f:
                f.write(engine.serialize())
        elif hasattr(engine, "engine"):
            with open(path, "wb") as f:
                f.write(engine.engine)

    def load_engine(self, engine_path: str) -> Optional["TRTEngine"]:
        """Load a cached TensorRT engine.

        Args:
            engine_path: Path to the engine file

        Returns:
            Loaded engine or None if loading fails
        """
        if not self._trt_available:
            return None

        try:
            import tensorrt as trt

            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)

            with open(engine_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())

            return TRTEngine(engine, logger)

        except Exception as e:
            print(f"Failed to load TensorRT engine: {e}")
            return None

    def clear_cache(self) -> None:
        """Clear the TensorRT engine cache."""
        import shutil

        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True)


class TRTEngine:
    """Wrapper for TensorRT engine inference."""

    def __init__(self, engine, logger):
        """Initialize TRT engine wrapper.

        Args:
            engine: Serialized TensorRT engine
            logger: TensorRT logger
        """
        import tensorrt as trt

        self.logger = logger

        if isinstance(engine, bytes):
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(engine)
        else:
            self.engine = engine

        self.context = self.engine.create_execution_context()

        # Allocate buffers
        self._allocate_buffers()

    def _allocate_buffers(self):
        """Allocate input/output buffers."""
        import torch

        self.inputs = []
        self.outputs = []
        self.bindings = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)

            # Convert TRT dtype to torch dtype
            if dtype == 1:  # trt.float32
                torch_dtype = torch.float32
            elif dtype == 2:  # trt.float16
                torch_dtype = torch.float16
            else:
                torch_dtype = torch.float32

            # Allocate buffer
            size = 1
            for s in shape:
                size *= abs(s)

            buffer = torch.zeros(size, dtype=torch_dtype, device="cuda")
            self.bindings.append(buffer.data_ptr())

            if self.engine.get_tensor_mode(name) == 0:  # Input
                self.inputs.append((name, buffer, shape))
            else:
                self.outputs.append((name, buffer, shape))

    def __call__(self, x):
        """Run inference.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        import torch

        # Copy input
        input_name, input_buffer, input_shape = self.inputs[0]
        input_buffer.copy_(x.flatten())

        # Set input shape for dynamic batch
        self.context.set_input_shape(input_name, tuple(x.shape))

        # Execute
        self.context.execute_v2(self.bindings)

        # Get output
        output_name, output_buffer, output_shape = self.outputs[0]

        # Reshape output
        batch_size = x.shape[0]
        output_shape_list = list(output_shape)
        output_shape_list[0] = batch_size

        return output_buffer[: np.prod(output_shape_list)].reshape(output_shape_list)

    def serialize(self) -> bytes:
        """Serialize engine to bytes."""
        return self.engine.serialize()
