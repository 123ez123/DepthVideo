"""Local relative depth inference and cancellable video encoding."""
from __future__ import annotations
import os
import sys
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(sys.executable).parent if getattr(sys, 'frozen', False) else Path(__file__).parent
MODEL_DIR = ROOT / 'models' / 'depth-anything-v2-small'
MODEL_ID = 'depth-anything/Depth-Anything-V2-Small-hf'
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.wmv', '.mpg', '.mpeg', '.ts'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | IMAGE_EXTENSIONS
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

class Cancelled(Exception):
    pass

@dataclass
class Options:
    output_dir: str
    device: str = 'auto'
    size: int = 518
    invert: bool = False
    audio: bool = True
    smoothing: float = 0.0
    video_mode: str = 'fast'

class DepthEngine:
    def __init__(self, options, cancel=None, status=lambda message: None):
        self.options = options
        self.cancel = cancel or threading.Event()
        self.status = status
        self.model = None

    def check(self):
        if self.cancel.is_set():
            raise Cancelled('任务已取消')

    def load(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.check()
        if self.options.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('未检测到可用 CUDA 显卡。请选择“自动”或“CPU”，或更新 NVIDIA 驱动。')
        self.device = 'cuda' if self.options.device != 'cpu' and torch.cuda.is_available() else 'cpu'
        self.status('使用 ' + (torch.cuda.get_device_name(0) if self.device == 'cuda' else 'CPU（处理速度较慢）'))
        if not (MODEL_DIR / 'model.safetensors').exists():
            self.status('首次下载深度模型（约 100 MB），请保持网络连接…')
            from huggingface_hub import snapshot_download
            snapshot_download(MODEL_ID, local_dir=str(MODEL_DIR), allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'])
        self.check()
        self.processor = AutoImageProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(str(MODEL_DIR), local_files_only=True).eval().to(self.device)
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.model.to(dtype=self.dtype)
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
        self.status('模型就绪 · ' + self.device.upper())

    def infer(self, frame):
        import torch
        self.check()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, size={'height': self.options.size, 'width': self.options.size}, return_tensors='pt')
        inputs = {k: v.to(self.device, dtype=self.dtype) for k, v in inputs.items()}
        with torch.inference_mode():
            depth = self.model(**inputs).predicted_depth[0].float().cpu().numpy()
        return depth

    def convert(self, source, progress=lambda *args: None, preview=lambda *args: None):
        if Path(source).suffix.lower() in IMAGE_EXTENSIONS:
            return self.convert_image(source, progress, preview)
        import imageio_ffmpeg
        self.check()
        source = Path(source)
        output_dir = Path(self.options.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output = output_dir / (source.stem + '_depth.mp4')
        index = 2
        while output.exists():
            output = output_dir / f'{source.stem}_depth_{index}.mp4'
            index += 1
        cap = cv2.VideoCapture(str(source))
        proc = None
        temporary = None
        depth_cache = None
        errorlog = tempfile.TemporaryFile()
        try:
            if not cap.isOpened():
                raise RuntimeError('无法读取该视频，文件可能损坏或格式不受支持。')
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps <= 0:
                raise RuntimeError('无法读取有效帧率。请先转码为普通 MP4。')
            if self.options.video_mode == 'stable':
                from temporal import prepare
                depth_cache = prepare(self, source, progress)
            self.status('采样全片深度范围，减少逐帧亮度跳变…' if depth_cache is None else '使用视频时序深度缓存…')
            samples = []
            if depth_cache is not None:
                positions = []
            elif count > 0:
                positions = np.linspace(0, max(0, count - 1), min(12, count)).astype(int)
            else:
                positions = [0]
            for pos in positions:
                self.check()
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
                ok, frame = cap.read()
                if ok:
                    samples.append(self.infer(frame).ravel()[::8])
            if not samples and depth_cache is None:
                raise RuntimeError('视频没有可解码的画面。')
            low, high = (depth_cache.low, depth_cache.high) if depth_cache is not None else np.percentile(np.concatenate(samples), [1, 99])
            span = max(float(high - low), 1e-6)
            cap.release()
            cap = cv2.VideoCapture(str(source))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('重新读取视频失败。')
            h, w = frame.shape[:2]
            fd, name = tempfile.mkstemp(prefix='.depth_', suffix='.mp4', dir=output_dir)
            os.close(fd)
            temporary = Path(name)
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', f'{w}x{h}', '-r', f'{fps:.12g}', '-i', 'pipe:0']
            if self.options.audio:
                cmd += ['-i', str(source), '-map', '0:v:0', '-map', '1:a:0?', '-c:a', 'aac', '-b:a', '192k']
            cmd += ['-c:v', 'libx264', '-preset', 'fast', '-crf', '17', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errorlog, creationflags=HIDDEN)
            previous = None
            previous_thumb = None
            done = 0
            started = time.monotonic()
            self.status('正在生成黑白深度视频…')
            while ok:
                self.check()
                raw = depth_cache.read() if depth_cache is not None else self.infer(frame)
                depth = np.clip((raw - low) / span, 0, 1)
                thumb = cv2.resize(frame, (64, 36)).astype(np.float32)
                if depth_cache is None and previous is not None and self.options.smoothing and np.mean(np.abs(thumb - previous_thumb)) < 30:
                    depth = (1 - self.options.smoothing) * depth + self.options.smoothing * previous
                previous, previous_thumb = depth, thumb
                if self.options.invert:
                    depth = 1 - depth
                gray = cv2.resize((depth * 255).round().astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
                try:
                    proc.stdin.write(gray.tobytes())
                except BrokenPipeError:
                    errorlog.seek(0)
                    raise RuntimeError('视频编码失败：' + errorlog.read().decode('utf-8', 'replace')[-1800:])
                done += 1
                if done == 1 or done % 4 == 0:
                    progress(done, count, done / max(time.monotonic() - started, 0.01))
                if done == 1 or done % 8 == 0:
                    preview(frame, gray)
                ok, frame = cap.read()
            self.check()
            self.status('正在写入视频和音轨…')
            proc.stdin.close()
            while proc.poll() is None:
                self.check()
                time.sleep(0.1)
            if proc.returncode:
                errorlog.seek(0)
                raise RuntimeError('FFmpeg 编码失败：' + errorlog.read().decode('utf-8', 'replace')[-1800:])
            if count > 0 and done < count - max(2, int(count * 0.01)):
                raise RuntimeError(f'视频解码提前结束：读取 {done}/{count} 帧，未保存不完整结果。')
            self.check()
            temporary.rename(output)
            temporary = None
            progress(done, done, done / max(time.monotonic() - started, .01))
            return output
        finally:
            cap.release()
            if depth_cache is not None:
                depth_cache.close()
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc and proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            errorlog.close()
            if temporary:
                temporary.unlink(missing_ok=True)

    def convert_image(self, source, progress=lambda *args: None, preview=lambda *args: None):
        from PIL import Image, ImageOps, UnidentifiedImageError
        self.check()
        self.status('正在生成黑白深度图片…')
        started = time.monotonic()
        try:
            with Image.open(source) as image:
                if getattr(image, 'n_frames', 1) > 1:
                    raise RuntimeError('仅支持静态图片；请先将动画或多页图片拆成单张图片。')
                image = ImageOps.exif_transpose(image)
                if 'A' in image.getbands() or 'transparency' in image.info:
                    rgba = image.convert('RGBA')
                    background = Image.new('RGBA', rgba.size, 'white')
                    image = Image.alpha_composite(background, rgba).convert('RGB')
                else:
                    image = image.convert('RGB')
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise RuntimeError(f'无法读取该图片，文件可能损坏或格式不受支持：{exc}') from exc
        progress(0, 1, 0)
        raw = self.infer(frame)
        low, high = np.percentile(raw, [1, 99])
        depth = np.clip((raw - low) / max(float(high - low), 1e-6), 0, 1)
        if self.options.invert:
            depth = 1 - depth
        h, w = frame.shape[:2]
        gray = cv2.resize((depth * 255).round().astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
        self.check()
        output_dir = Path(self.options.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(source).stem
        output = output_dir / f'{stem}_depth.png'
        index = 2
        while output.exists():
            output = output_dir / f'{stem}_depth_{index}.png'
            index += 1
        fd, name = tempfile.mkstemp(prefix='.depth_', suffix='.png', dir=output_dir)
        os.close(fd)
        temporary = Path(name)
        try:
            Image.fromarray(gray).save(temporary, format='PNG')
            self.check()
            temporary.rename(output)
        finally:
            temporary.unlink(missing_ok=True)
        preview(frame, gray)
        progress(1, 1, 1 / max(time.monotonic() - started, .01))
        return output
