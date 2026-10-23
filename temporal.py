"""Windowed Video Depth Anything adapter; intermediate depth lives on disk.

Uses the upstream 32-frame / 10-overlap keyframe alignment algorithm.
"""
from pathlib import Path
import tempfile
import time
import gc
import cv2
import numpy as np

class DepthCache:
    def __init__(self, directory):
        self.file = tempfile.TemporaryFile(dir=directory)
        self.shape = None
        self.count = 0
        self.low, self.high = float('inf'), -float('inf')

    def append(self, depth):
        if not np.isfinite(depth).all():
            raise RuntimeError('稳定模型产生了无效数值，请降低推理精度后重试。')
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        self.shape = depth.shape
        self.file.write(depth.tobytes())
        lo, hi = np.percentile(depth, [1, 99])
        self.low = min(self.low, float(lo))
        self.high = max(self.high, float(hi))
        self.count += 1

    def read(self):
        n = int(np.prod(self.shape))
        buffer = self.file.read(n * 4)
        if len(buffer) != n * 4:
            raise RuntimeError('稳定深度缓存不完整，未保存不完整视频。')
        return np.frombuffer(buffer, dtype=np.float32).reshape(self.shape)

    def close(self):
        self.file.close()

def prepare(engine, source, progress):
    import torch
    from torchvision.transforms import Compose
    from video_depth_anything.video_depth import VideoDepthAnything, KEYFRAMES
    from video_depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
    from video_depth_anything.alignment import compute_scale_and_shift, get_interpolate_frames
    from engine import ROOT
    engine.check()
    if not hasattr(engine, 'video_model'):
        path = ROOT / 'models' / 'video-depth-anything-small' / 'video_depth_anything_vits.pth'
        if not path.exists():
            engine.status('首次下载视频稳定模型（约 110 MB）…')
            from huggingface_hub import hf_hub_download
            hf_hub_download('depth-anything/Video-Depth-Anything-Small', path.name, local_dir=str(path.parent))
        engine.check()
        engine.status('正在加载视频时序模型…')
        model = VideoDepthAnything(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        engine.video_model = model.eval().to(engine.device)
    cap = cv2.VideoCapture(str(source))
    cache = DepthCache(engine.options.output_dir)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        def read_frames(count):
            frames = []
            for _ in range(count):
                engine.check()
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return frames
        first = read_frames(32)
        if not first:
            raise RuntimeError('视频没有可解码的画面。')
        height, width = first[0].shape[:2]
        ratio = max(height, width) / min(height, width)
        requested = engine.options.size
        if ratio > 1.78:
            requested = max(14, round((requested * 1.777 / ratio) / 14) * 14)

        def make_transform(size):
            return Compose([
                Resize(size, size, resize_target=False, keep_aspect_ratio=True,
                       ensure_multiple_of=14, resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
                NormalizeImage([.485, .456, .406], [.229, .224, .225]), PrepareForNet(),
            ])

        def tensor_of(frames):
            return torch.stack([torch.from_numpy(transform({'image': f.astype(np.float32) / 255})['image']) for f in frames])

        def forward(inputs):
            engine.check()
            with torch.inference_mode(), torch.autocast(engine.device, enabled=engine.device == 'cuda', dtype=torch.float16):
                result = engine.video_model(inputs.unsqueeze(0).to(engine.device))[0]
            return result.float().cpu().numpy()

        started = time.monotonic()
        candidates = sorted({requested, *[x for x in (392, 280, 196) if x < requested]}, reverse=True)
        for size in candidates:
            transform = make_transform(size)
            current = tensor_of(first + [first[-1]] * (32 - len(first)))
            engine.status(f'视频稳定模式 · 推理尺寸 {size} · 正在分析前 32 帧…')
            try:
                predictions = forward(current)
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                engine.check()
                if size == candidates[-1]:
                    raise RuntimeError('稳定模式显存不足，请关闭其他占用显卡的软件或切换 CPU。')
                engine.status('显存不足，自动降低稳定模式推理尺寸后重试…')

        import shutil
        needed = max(total, len(first)) * predictions[0].nbytes
        if shutil.disk_usage(engine.options.output_dir).free < needed * 1.1 + 256 * 1024**2:
            raise RuntimeError(f'稳定模式的深度缓存空间不足，预计至少需要 {needed / 1024**3:.1f} GB。请更换输出目录或降低推理精度。')

        actual = len(first)
        ref = [predictions[0].copy(), predictions[12].copy()]
        valid = predictions[:actual]
        if actual < 32:
            for depth in valid:
                cache.append(depth)
            pending = []
        else:
            for depth in valid[:-8]:
                cache.append(depth)
            pending = [d.copy() for d in valid[-8:]]
        previous = current
        del first, current, valid
        progress(actual, total, actual / max(.01, time.monotonic() - started))
        while actual >= 32 and pending:
            frames = read_frames(22)
            if not frames:
                for depth in pending:
                    cache.append(depth)
                break
            n = len(frames)
            current = torch.cat([previous[KEYFRAMES], tensor_of(frames + [frames[-1]] * (22 - n))])
            predictions = forward(current)
            scale, shift = compute_scale_and_shift(np.concatenate(predictions[:2]), np.concatenate(ref), np.ones_like(np.concatenate(ref), dtype=bool))
            if not np.isfinite(scale) or not np.isfinite(shift) or scale <= 0:
                scale, shift = 1., 0.
            aligned = np.maximum(predictions * scale + shift, 0)
            for depth in get_interpolate_frames(pending, list(aligned[2:10])):
                cache.append(depth)
            new = aligned[10:10 + n]
            if n < 22:
                for depth in new:
                    cache.append(depth)
                pending = []
            else:
                for depth in new[:-8]:
                    cache.append(depth)
                pending = [d.copy() for d in new[-8:]]
            ref = [ref[0], aligned[12].copy()]
            previous = current
            actual += n
            progress(actual, total, actual / max(.01, time.monotonic() - started))
            engine.status(f'视频稳定模式 · 已分析 {actual}/{total or "?"} 帧（第一阶段）')
        engine.check()
        cache.file.seek(0)
        engine.status('时序深度分析完成，正在生成最终视频（第二阶段）…')
        return cache
    except BaseException:
        cache.close()
        raise
    finally:
        cap.release()
