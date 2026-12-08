"""FFmpeg HLS process manager — schedule-driven with seek support.

Architecture:
  [File 1 @ seek] → FFmpeg encoder → MPEG-TS stdout ─┐
  [File 2]        → FFmpeg encoder → MPEG-TS stdout ──┼──→ pipe ──→ FFmpeg HLS segmenter → .m3u8 + .ts
  [File 3]        → FFmpeg encoder → MPEG-TS stdout ──┘

Each file is independently encoded to identical MPEG-TS params.
The pipe never breaks between files, so the HLS stream is continuous.
The first file may be seeked into (via -ss) to match the schedule position.
"""

import json
import os
import subprocess
import threading
import time
import logging

from core.nfo import read_nfo_title, find_poster


class ChannelStream:
    def __init__(self, channel_id: str, schedule: list, start_index: int = 0,
                 start_seek: float = 0.0, hls_dir: str = "",
                 hls_time: int = 6, hls_list_size: int = 10, loglevel: str = "warning",
                 loop: bool = True, channel_mgr=None,
                 video_preset: str = "fast", crf: str = "",
                 encoder: str = "libx264", vaapi_device: str = "/dev/dri/renderD128",
                 ffmpeg_threads: str = "1", x264_threads: str = "4",
                 audio_bitrate: str = "192k", show_next: bool = False,
                 branding_logo_path: str = "",
                 preroll_seconds: float = 48.0, remote_seed: bool = True,
                 gpu_filters: bool = True):
        self.channel_id = channel_id
        self.schedule = schedule
        self.start_index = start_index
        self.start_seek = start_seek
        self.hls_dir = hls_dir
        self.hls_time = hls_time
        self.hls_list_size = hls_list_size
        self.loglevel = loglevel
        self.loop = loop
        self.channel_mgr = channel_mgr
        self.video_preset = video_preset
        self.crf = crf
        self.encoder = encoder
        self.vaapi_device = vaapi_device
        self.ffmpeg_threads = ffmpeg_threads
        self.x264_threads = x264_threads
        self.audio_bitrate = audio_bitrate
        self.show_next = show_next
        self.branding_logo_path = branding_logo_path
        self.preroll_seconds = preroll_seconds
        self.remote_seed = remote_seed
        self.gpu_filters = gpu_filters
        # Flipped off for the session if the GPU filter chain fails at runtime.
        self._gpu_chain_ok = True

        self._enc_proc = None
        self._hls_proc = None
        self._thread = None
        self._stop_event = threading.Event()
        self._gen = ""
        self._last_gpu_chain = False
        self._started_at = None
        self._current_title = ""
        self._last_access = time.time()

        # YouTube pre-fetch tracking
        self._yt_downloads = {}   # yt_id -> threading.Event
        self._yt_failures = set() # yt_ids that failed to download

    def touch(self):
        """Update last access time — called when clients request segments."""
        self._last_access = time.time()

    @property
    def last_access(self) -> float:
        return self._last_access

    def start(self):
        if self._thread and self._thread.is_alive():
            logging.error("[STREAM] start() called on a running stream %s — ignored",
                          self.channel_id)
            return
        os.makedirs(self.hls_dir, exist_ok=True)
        for f in os.listdir(self.hls_dir):
            if f.endswith(".ts") or f.endswith(".m3u8") or f.endswith(".tmp"):
                os.remove(os.path.join(self.hls_dir, f))
        # Generation token: a stale run-loop thread from a previous stream
        # instance must not wipe this stream's segments in its finally block.
        self._gen = os.urandom(8).hex()
        try:
            with open(os.path.join(self.hls_dir, ".gen"), "w") as fh:
                fh.write(self._gen)
        except OSError:
            pass

        self._stop_event.clear()
        self._started_at = time.time()
        self._last_access = time.time()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logging.info("[STREAM] Started channel %s at index %d, seek %.1fs",
                     self.channel_id, self.start_index, self.start_seek)

    @staticmethod
    def _find_next_content(entries: list, current_idx: int) -> dict | None:
        """Find the next non-bump entry after current_idx."""
        for j in range(current_idx + 1, len(entries)):
            if entries[j]["type"] != "bump":
                return entries[j]
        return None

    @staticmethod
    def _wrap_title(text: str, max_chars: int = 28) -> list:
        words = text.split()
        lines = []
        current = ""
        for word in words:
            if current and len(current) + 1 + len(word) > max_chars:
                lines.append(current)
                current = word
            else:
                current = f"{current} {word}" if current else word
        if current:
            lines.append(current)
        return lines[:4]

    def _build_encoder_cmd(self, filepath: str, ts_offset: float = 0.0,
                           seek_seconds: float = 0.0,
                           is_bump: bool = False, bump_duration: float = 0.0,
                           next_title: str = "", next_poster: str = "",
                           is_youtube: bool = False, realtime: bool = True,
                           duration_limit: float = 0.0, remote: bool = False) -> list:
        """Build FFmpeg command to encode a single file to MPEG-TS on stdout.

        seek_seconds: if > 0, seek into the file before encoding (for schedule catch-up).
        ts_offset: chains PTS timestamps across files for seamless HLS.
        realtime: False drops -re so the encode bursts as fast as possible
            (used by the cold-start priming burst).
        duration_limit: if > 0, encode at most this many seconds (-t).
        remote: input is a remote URL; add HTTP reconnect resilience.
        """
        font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        font_bold = font
        hw_upload = self.encoder == "h264_vaapi"
        pix_fmt = "nv12" if hw_upload else "yuv420p"
        use_poster = bool(is_bump and next_title and next_poster and os.path.isfile(next_poster))
        # Full-GPU chain: hardware decode with frames staying in VRAM, plus
        # GPU scale/pad. Plain content entries only — bumps use
        # drawtext/drawbox (CPU-only filters) and poster overlays keep the
        # software path. self._gpu_chain_ok flips off at runtime on failure.
        use_gpu_chain = (hw_upload and self.gpu_filters and self._gpu_chain_ok
                         and not is_bump and not use_poster)
        self._last_gpu_chain = use_gpu_chain
        if use_gpu_chain:
            base_vf = ("scale_vaapi=w=1920:h=1080:force_original_aspect_ratio=decrease,"
                       "pad_vaapi=w=1920:h=1080:x=(ow-iw)/2:y=(oh-ih)/2")
        else:
            base_vf = (
                "scale=1920:1080:force_original_aspect_ratio=decrease,"
                "pad=1920:1080:(ow-iw)/2:(oh-ih)/2,"
                f"format={pix_fmt}"
            )
        # YouTube content uses a faster preset to reduce CPU load
        preset = "veryfast" if is_youtube else self.video_preset

        if is_bump and bump_duration > 0:
            dur = f"{bump_duration:.2f}"
            countdown = (
                f"drawbox=x=(w-400)/2:y=h-80:w=400:h=50:color=black@0.6:t=fill,"
                f"drawtext=fontfile={font}:"
                f"text='RESUMING IN "
                f"%{{eif\\:trunc(max(0\\,{dur}-t)/60)\\:d}}"
                f"\\:"
                f"%{{eif\\:mod(max(0\\,{dur}-t)\\,60)\\:d\\:2}}':"
                f"fontsize=28:fontcolor=white@0.9:"
                f"x=(w-text_w)/2:y=h-70"
            )

            if next_title:
                safe_title = next_title.replace("'", "\u2019").replace(":", "\\:").replace("\\", "\\\\")
                if use_poster:
                    text_x = 280
                    box_w = 640
                    box_h = 340
                    text_lines = self._wrap_title(safe_title, max_chars=28)
                    title_draws = ""
                    for li, line in enumerate(text_lines):
                        y = 100 + li * 30
                        title_draws += (
                            f",drawtext=fontfile={font}:"
                            f"text='{line}':"
                            f"fontsize=22:fontcolor=white@0.95:"
                            f"x={text_x}:y={y}"
                        )
                    next_overlay = (
                        f",drawbox=x=40:y=35:w={box_w}:h={box_h}:color=black@0.65:t=fill,"
                        f"drawtext=fontfile={font_bold}:"
                        f"text='UP NEXT':"
                        f"fontsize=22:fontcolor=0x5aa9ff:"
                        f"x={text_x}:y=60"
                        f"{title_draws}"
                    )
                else:
                    text_lines = self._wrap_title(safe_title, max_chars=40)
                    box_h = 60 + len(text_lines) * 30
                    title_draws = ""
                    for li, line in enumerate(text_lines):
                        y = 80 + li * 30
                        title_draws += (
                            f",drawtext=fontfile={font}:"
                            f"text='{line}':"
                            f"fontsize=22:fontcolor=white@0.95:"
                            f"x=(w-text_w)/2:y={y}"
                        )
                    next_overlay = (
                        f",drawbox=x=(w-600)/2:y=40:w=600:h={box_h}:color=black@0.65:t=fill,"
                        f"drawtext=fontfile={font_bold}:"
                        f"text='UP NEXT':"
                        f"fontsize=18:fontcolor=0x5aa9ff:"
                        f"x=(w-text_w)/2:y=50"
                        f"{title_draws}"
                    )
            else:
                next_overlay = ""

            vf = f"{base_vf},{countdown}{next_overlay}"
        else:
            vf = base_vf

        use_wm = self.branding_logo_path and os.path.isfile(self.branding_logo_path)
        wm_chain = ""
        wm_scale = ""
        if use_wm:
            # Tiny (80px) logo: the alpha fade stays on the CPU even in the
            # GPU chain — negligible cost — and only the overlay is uploaded.
            wm_scale = "scale=80:-1,format=rgba,colorchannelmixer=aa=0.6"

        hwup = ",hwupload" if (hw_upload and not use_gpu_chain) else ""

        cmd = [
            "ffmpeg", "-y",
            "-threads", self.ffmpeg_threads,
            "-loglevel", self.loglevel,
        ]
        if hw_upload:
            cmd.extend(["-vaapi_device", self.vaapi_device])
        if use_gpu_chain:
            cmd.extend(["-hwaccel", "vaapi",
                        "-hwaccel_device", self.vaapi_device,
                        "-hwaccel_output_format", "vaapi"])
        if remote:
            # Resilient HTTP reads for CDN remote-seed input: retry stalled
            # connections instead of dying (URL expiry is handled by the
            # caller's supervisor).
            cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1",
                        "-reconnect_delay_max", "5"])
            # googlevideo binds resolved URLs to the resolving client:
            # ffmpeg must present the same user-agent (and the cookies the
            # resolve used, when present) or the CDN answers 403.
            from core.youtube import STREAM_UA, yt_cookies_path
            cmd.extend(["-user_agent", STREAM_UA,
                        "-referer", "https://www.youtube.com/"])
            _ck = yt_cookies_path()
            if _ck:
                cmd.extend(["-cookies", _ck])
        if realtime:
            cmd.append("-re")
        if seek_seconds > 0:
            cmd.extend(["-ss", f"{seek_seconds:.3f}"])
        cmd.extend(["-i", filepath])

        if use_poster and use_wm:
            cmd.extend(["-i", next_poster, "-loop", "1", "-i", self.branding_logo_path])
            fc = (
                f"[1:v]scale=200:300[poster];"
                f"[2:v]{wm_scale}[wm];"
                f"[0:v]{vf}[main];"
                f"[main][poster]overlay=55:50[wp];"
                f"[wp][wm]overlay=W-w-20:H-h-20:shortest=1{hwup}"
            )
            cmd.extend(["-filter_complex", fc, "-map", "0:a:0?"])
        elif use_poster:
            cmd.extend(["-i", next_poster])
            fc = (
                f"[1:v]scale=200:300[poster];"
                f"[0:v]{vf}[main];"
                f"[main][poster]overlay=55:50{hwup}"
            )
            cmd.extend(["-filter_complex", fc, "-map", "0:a:0?"])
        elif use_wm:
            cmd.extend(["-loop", "1", "-i", self.branding_logo_path])
            if use_gpu_chain:
                # radeonsi VPE rejects per-pixel premultiplied-alpha blends,
                # so overlay_vaapi with an RGBA watermark always fails (-22)
                # on this driver. Hybrid instead: GPU decode + scale/pad, one
                # hwdownload, CPU overlay of just the small logo region,
                # hwupload back to VRAM for the hardware encode. Costs a few
                # % CPU per stream instead of the full software chain's ~77%.
                fc = (
                    f"[1:v]{wm_scale}[wm];"
                    f"[0:v]{vf},hwdownload,format=nv12[main];"
                    f"[main][wm]overlay=W-w-20:H-h-20:shortest=1,"
                    f"format=nv12,hwupload=extra_hw_frames=16"
                )
            else:
                fc = (
                    f"[1:v]{wm_scale}[wm];"
                    f"[0:v]{vf}[main];"
                    f"[main][wm]overlay=W-w-20:H-h-20:shortest=1{hwup}"
                )
            cmd.extend(["-filter_complex", fc, "-map", "0:a:0?"])
        else:
            cmd.extend(["-map", "0:v:0", "-map", "0:a:0?", "-vf", vf + hwup])

        # Video encoder selection: libx264 (CPU) or hardware (VAAPI/QSV/NVENC).
        # For hardware encoders VIDEO_CRF doubles as the QP/quality value.
        q = self.crf or "23"
        if self.encoder == "h264_vaapi":
            vcodec = ["-c:v", "h264_vaapi", "-global_quality", q, "-profile:v", "high"]
        elif self.encoder == "h264_qsv":
            vcodec = ["-c:v", "h264_qsv", "-preset", preset, "-global_quality", q, "-profile:v", "high"]
        elif self.encoder == "h264_nvenc":
            vcodec = ["-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr", "-cq", q, "-profile:v", "high"]
        else:
            vcodec = ["-c:v", "libx264", "-x264-params", f"threads={self.x264_threads}",
                      "-preset", preset, "-profile:v", "high"]

        cmd.extend([
            "-progress", "pipe:2",
            "-r", "30",
            *vcodec,
            "-force_key_frames", f"expr:gte(t,n_forced*{self.hls_time})",
            "-c:a", "aac",
            "-b:a", self.audio_bitrate,
            "-ac", "2",
            "-ar", "48000",
            "-output_ts_offset", f"{ts_offset:.3f}",
        ])
        if duration_limit > 0:
            cmd.extend(["-t", f"{duration_limit:.3f}"])
        cmd.extend([
            "-f", "mpegts",
            "pipe:1",
        ])
        if self.crf and self.encoder == "libx264":
            idx = cmd.index("-profile:v")
            cmd.insert(idx, self.crf)
            cmd.insert(idx, "-crf")
        return cmd

    def _build_hls_cmd(self) -> list:
        playlist = os.path.join(self.hls_dir, "stream.m3u8")
        segment_pattern = os.path.join(self.hls_dir, "seg_%05d.ts")
        return [
            "ffmpeg", "-y",
            "-loglevel", self.loglevel,
            "-f", "mpegts",
            "-i", "pipe:0",
            "-c", "copy",
            "-f", "hls",
            "-hls_time", str(self.hls_time),
            "-hls_list_size", str(self.hls_list_size),
            # temp_file: segments are written as <name>.tmp and renamed once
            # finalized, so the HTTP layer can never serve a partial segment
            # (a partial segment served → player rejects → re-fetch storm).
            "-hls_flags", "delete_segments+omit_endlist+temp_file",
            "-hls_segment_filename", segment_pattern,
            playlist,
        ]

    def _prefetch_yt(self, schedule: list, current_idx: int, lookahead: int = 2):
        """Start background downloads for the next N YouTube entries."""
        for offset in range(1, lookahead + 1):
            next_idx = current_idx + offset
            if next_idx >= len(schedule):
                if self.loop:
                    next_idx = next_idx % len(schedule)
                else:
                    break
            entry = schedule[next_idx]
            if entry.get("type") != "youtube":
                continue
            yt_id = entry.get("yt_id", "")
            if not yt_id or yt_id in self._yt_downloads or yt_id in self._yt_failures:
                continue
            if os.path.isfile(entry["path"]):
                continue
            self._start_yt_download(entry)
            logging.info("[YT] Pre-fetching %s", yt_id)

    def _start_yt_download(self, entry: dict):
        """Kick off a background download for a YouTube entry (idempotent)."""
        from core.youtube import yt_download
        yt_id = entry.get("yt_id", "")
        path = entry["path"]
        if not yt_id or os.path.isfile(path):
            return
        if yt_id in self._yt_downloads or yt_id in self._yt_failures:
            return
        event = threading.Event()
        self._yt_downloads[yt_id] = event

        def _dl(e=entry, ev=event, vid=yt_id):
            ok = yt_download(e.get("url", ""), e["path"], yt_id=vid,
                             expected_duration=e.get("duration", 0) or 0)
            if not ok:
                self._yt_failures.add(vid)
            ev.set()

        threading.Thread(target=_dl, daemon=True).start()

    def _ensure_yt_ready(self, entry: dict, timeout: float = 900) -> bool:
        """Wait for a YouTube video to be downloaded. Returns True if ready."""
        yt_id = entry.get("yt_id", "")
        path = entry["path"]

        if os.path.isfile(path):
            return True
        if yt_id in self._yt_failures:
            return False

        self._start_yt_download(entry)

        event = self._yt_downloads.get(yt_id)
        if event:
            event.wait(timeout=timeout)
        return os.path.isfile(path)

    def _encode_chunk(self, input_path: str, ts_offset: float, seek: float,
                      realtime: bool = True, duration_limit: float = 0.0,
                      remote: bool = False, is_youtube: bool = False,
                      is_bump: bool = False, bump_duration: float = 0.0,
                      next_title: str = "", next_poster: str = "",
                      stop_check=None):
        """Spawn one encoder process and pump its MPEG-TS stdout into the
        HLS segmenter's stdin. Returns (returncode, wall_elapsed, out_seconds)
        where out_seconds is the encoded content duration reported by ffmpeg
        -progress (0.0 if unavailable).

        stop_check: optional callable polled after each pumped chunk (~1 s at
        realtime pacing); returning True terminates the encoder early so the
        caller can switch inputs (e.g. seed slice -> landed download). The
        segmenter's temp_file flag guarantees the partial last segment is
        never published, so a mid-segment kill is clean.

        If the GPU filter chain fails before emitting any bytes, retries
        once with the software chain and disables the GPU chain for the
        rest of this session (runtime fallback for driver/filter
        incompatibility). Never retries once bytes reached the segmenter —
        re-pumping the same PTS range would corrupt the stream.
        """
        attempts = 0
        while True:
            attempts += 1
            cmd = self._build_encoder_cmd(
                input_path, ts_offset, seek_seconds=seek,
                is_bump=is_bump, bump_duration=bump_duration,
                next_title=next_title, next_poster=next_poster,
                is_youtube=is_youtube, realtime=realtime,
                duration_limit=duration_limit, remote=remote,
            )
            gpu_used = self._last_gpu_chain
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self._enc_proc = proc

            # Drain stderr on a daemon thread: ffmpeg must NEVER block on a
            # full stderr pipe (it would stall stdout and deadlock the pump).
            # The -progress blocks written to stderr are parsed for the last
            # out_time_us so callers learn the true encoded duration.
            err_tail = []
            out_us = [0]

            def _drain(p=proc, tail=err_tail, ou=out_us):
                try:
                    if p.stderr is None:
                        return
                    for raw in p.stderr:
                        line = raw.decode("utf-8", errors="replace").rstrip()
                        if line:
                            tail.append(line)
                            if len(tail) > 60:
                                del tail[:-60]
                            if line.startswith("out_time_us="):
                                try:
                                    ou[0] = max(ou[0], int(line.split("=", 1)[1]))
                                except ValueError:
                                    pass
                except Exception:
                    pass

            drainer = threading.Thread(target=_drain, daemon=True)
            drainer.start()

            started = time.time()
            bytes_written = 0
            stopped_early = False
            try:
                while not self._stop_event.is_set():
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    bytes_written += len(chunk)
                    try:
                        self._hls_proc.stdin.write(chunk)
                    except (BrokenPipeError, OSError):
                        logging.error("[STREAM] HLS pipe broke for %s", self.channel_id)
                        self._stop_event.set()
                        break
                    if stop_check is not None and stop_check():
                        # Publish the just-read chunk FIRST so the encoded
                        # content counted by -progress is all on air; a
                        # mid-segment kill is clean (segmenter temp_file flag).
                        logging.info("[STREAM] Early switch requested for %s — "
                                     "stopping encoder", self.channel_id)
                        stopped_early = True
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                        break
                proc.stdout.close()
                proc.wait()
                rc = proc.returncode
                elapsed = time.time() - started
            finally:
                self._enc_proc = None
                drainer.join(timeout=2)
                try:
                    if proc.stderr:
                        proc.stderr.close()
                except Exception:
                    pass
            err = "\n".join(err_tail[-12:])[-500:]
            out_seconds = out_us[0] / 1_000_000.0
            if rc != 0 and not stopped_early and not self._stop_event.is_set():
                # Only blame the GPU chain when the failure is NOT an input
                # error (a CDN 403 dying fast with no output must not
                # disable the GPU chain). Zero bytes were pumped, so the
                # retry itself is always safe — no keyword gate needed.
                low = err.lower()
                input_err = ("error opening input" in low
                             or "server returned" in low)
                if (gpu_used and bytes_written == 0 and elapsed < 5
                        and attempts == 1 and not input_err):
                    logging.warning(
                        "[STREAM] GPU filter chain failed with no output for %s (%s) — "
                        "falling back to software chain for this session",
                        self.channel_id, "\n".join(err_tail[-40:])[-900:])
                    self._gpu_chain_ok = False
                    continue
                logging.error("[STREAM] Encoder exited %d for [%s]: %s",
                              rc, self._current_title, err)
            return rc, elapsed, out_seconds

    def _run_loop(self):
        try:
            self._run_loop_inner()
        finally:
            # Always clean up HLS files when the loop exits for any reason
            self._clean_hls_dir()
            logging.info("[STREAM] Cleaned HLS files for channel %s", self.channel_id)

    def _run_loop_inner(self):
        while not self._stop_event.is_set():
            schedule = self.schedule
            if not schedule:
                logging.error("[STREAM] No schedule for channel %s", self.channel_id)
                break

            hls_cmd = self._build_hls_cmd()
            logging.info("[STREAM] HLS segmenter: %s", " ".join(hls_cmd))
            self._hls_proc = subprocess.Popen(
                hls_cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )

            # Drain the segmenter's stderr too: an undrained PIPE eventually
            # fills (e.g. per-segment non-monotonous DTS warnings on a long
            # run), blocking the segmenter, then its stdin, then the encoder.
            def _drain_hls_err(p=self._hls_proc):
                tail = []
                try:
                    if p.stderr is None:
                        return
                    for raw in p.stderr:
                        line = raw.decode("utf-8", errors="replace").rstrip()
                        if line:
                            tail.append(line)
                            if len(tail) > 30:
                                del tail[:-30]
                    rc = p.wait()
                    if rc not in (0, None):
                        logging.error("[STREAM] HLS segmenter exited %s for %s: %s",
                                      rc, self.channel_id,
                                      "\n".join(tail[-8:])[-400:])
                except Exception:
                    pass

            threading.Thread(target=_drain_hls_err, daemon=True).start()

            ts_offset = 0.0
            is_first_file = True

            for i in range(self.start_index, len(schedule)):
                if self._stop_event.is_set():
                    break
                entry = schedule[i]
                filepath = entry["path"]
                is_bump = entry["type"] == "bump"
                is_youtube = entry.get("type") == "youtube"
                self._current_title = entry.get("title", os.path.basename(filepath))
                seek = self.start_seek if is_first_file else 0.0
                is_first = is_first_file
                is_first_file = False
                entry_start_seek = seek

                # YouTube: pre-fetch upcoming and make current available
                input_path = filepath
                remote = False
                seeded = False
                seed_path = ""
                if is_youtube:
                    self._prefetch_yt(schedule, i)
                    if not os.path.isfile(filepath):
                        # Start the download immediately (don't wait for the worker tick)
                        self._start_yt_download(entry)
                        # Cold tune-in with no cached file: try playing straight
                        # from the CDN (ffmpeg -ss into the resolved URL via
                        # HTTP Range) instead of making the viewer wait for the
                        # full download. The download continues in the
                        # background and serves the NEXT transition.
                        if self.remote_seed and is_first:
                            from core.youtube import yt_get_stream_url
                            cdn_url = yt_get_stream_url(entry.get("url", ""))
                            if cdn_url:
                                input_path = cdn_url
                                remote = True
                                logging.info("[STREAM] Remote-seeding [%s] from CDN "
                                             "(download running in background)",
                                             self._current_title)
                        if (not remote and is_first and self.preroll_seconds > 0):
                            # Section-seed: fetch just the slice we are about to
                            # play (HTTP Range, a few MB, seconds) so priming
                            # can start now while the full download continues.
                            from core.youtube import yt_get_section
                            seed_path = filepath + ".seed.mp4"
                            if yt_get_section(entry.get("url", ""), seek,
                                              seek + self.preroll_seconds + 15,
                                              seed_path):
                                input_path = seed_path
                                seeded = True
                                seek = 0.0  # slice already starts at the schedule position
                                logging.info("[STREAM] Section-seeded [%s] from a %.0fs "
                                             "slice (full download running in background)",
                                             self._current_title,
                                             self.preroll_seconds + 15)
                        if not remote and not seeded and not self._ensure_yt_ready(entry):
                            logging.warning("[STREAM] Skipping YouTube item %s — download failed",
                                            entry.get("yt_id", ""))
                            continue

                logging.info("[STREAM] Channel %s [%d/%d] (offset=%.1fs, seek=%.1fs%s%s%s): %s",
                             self.channel_id, i + 1, len(schedule), ts_offset, seek,
                             ", bump" if is_bump else "",
                             ", yt" if is_youtube else "",
                             ", remote" if remote else "",
                             self._current_title)

                bump_duration = 0.0
                next_title = ""
                next_poster = ""
                if is_bump:
                    bump_duration = entry.get("duration", 0)
                    if seek > 0:
                        bump_duration = max(0, bump_duration - seek)
                    if self.show_next:
                        next_content = self._find_next_content(schedule, i)
                        if next_content:
                            next_title = read_nfo_title(next_content["path"])
                            next_poster = find_poster(next_content["path"]) or ""

                try:
                    # ── Cold-start priming ──
                    # Burst-encode the first PREROLL_SECONDS of the entry
                    # (no -re) so the player's first playlist already carries
                    # a full buffer window. With -re pacing the buffer never
                    # grows, so players catch the live edge ~30s in and stall.
                    primed = 0.0
                    if is_first and self.preroll_seconds > 0 and not is_bump \
                            and not self._stop_event.is_set():
                        dur = entry.get("duration", 0) or 0
                        avail = (dur - seek) if dur > 0 else self.preroll_seconds + 1
                        prime_len = min(self.preroll_seconds,
                                        max(0.0, avail - self.hls_time))
                        if prime_len >= self.hls_time:
                            rc, elapsed, out_s = self._encode_chunk(
                                input_path, ts_offset, seek,
                                realtime=False, duration_limit=prime_len,
                                remote=remote, is_youtube=is_youtube,
                            )
                            if rc == 0 and not self._stop_event.is_set():
                                # Trust ffmpeg's reported output duration, not
                                # the nominal prime_len: the input may have
                                # ended early (short/wrong duration metadata),
                                # and advancing seek past EOF would make the
                                # realtime encode skip the entry entirely.
                                primed = min(prime_len, out_s) if out_s > 0 else prime_len
                                ts_offset += primed
                                seek += primed
                                logging.info("[STREAM] Primed %.1fs for %s in %.1fs",
                                             primed, self.channel_id, elapsed)
                            else:
                                logging.warning("[STREAM] Priming failed (rc=%s) for %s",
                                                rc, self.channel_id)

                    # ── Main encode (realtime paced) ──
                    rc, elapsed, out_s = self._encode_chunk(
                        input_path, ts_offset, seek,
                        realtime=True, remote=remote, is_youtube=is_youtube,
                        is_bump=is_bump, bump_duration=bump_duration,
                        next_title=next_title, next_poster=next_poster,
                    )
                    # Advance the PTS chain by actual encoded content, not
                    # wall clock: reconnect stalls on remote inputs inflate
                    # elapsed without producing content.
                    ts_offset += out_s if out_s > 0 else elapsed

                    if (remote or seeded) and not self._stop_event.is_set():
                        # Resume decision from the local file once ready.
                        # Content position comes from ffmpeg's out_time
                        # ONLY: out_s == 0 means nothing was encoded, while
                        # wall-clock elapsed may include reconnect stalls —
                        # falling back to it would skip unplayed content.
                        # A seeded slice starts at the schedule position, so
                        # its absolute position adds entry_start_seek back.
                        content_pos = seek + out_s + (entry_start_seek if seeded else 0.0)
                        dur = entry.get("duration", 0) or 0
                        remaining = (dur - content_pos) if dur > 0 else 0.0
                        short = (rc != 0) or seeded or (dur > 0 and remaining > 2 * self.hls_time)
                        # Seed exhausted but the full download has not landed:
                        # KEEP STREAMING instead of blocking on the download —
                        # a blocking wait starves the segmenter and the player
                        # freezes the moment its buffer drains. Fetch ONE
                        # generous slice (15 min of low-res ~ 25 MB, seconds
                        # to fetch) and encode it with an early-switch watcher:
                        # the instant the local file lands the encoder is
                        # stopped mid-slice and we resume from the local file
                        # — no low-res tail after the file arrives. The loop
                        # only iterates if the download is slower than the
                        # slice itself (rare).
                        if short and not os.path.isfile(filepath):
                            from core.youtube import yt_get_section, yt_get_stream_url
                            while (not self._stop_event.is_set()
                                   and not os.path.isfile(filepath)
                                   and entry.get("yt_id", "") not in self._yt_failures
                                   and (dur == 0
                                        or content_pos < dur - self.hls_time)):
                                slice_end = content_pos + 900.0
                                if dur > 0:
                                    slice_end = min(slice_end, dur)
                                if seeded:
                                    ok_s = yt_get_section(entry.get("url", ""),
                                                          content_pos, slice_end,
                                                          seed_path, timeout=300)
                                    src, src_seek = seed_path, 0.0
                                else:
                                    src = yt_get_stream_url(entry.get("url", "")) or ""
                                    src_seek = content_pos
                                    ok_s = bool(src)
                                if not ok_s:
                                    break
                                if os.path.isfile(filepath):
                                    break  # landed during the fetch: skip the slice
                                rc_s, el_s, out_s3 = self._encode_chunk(
                                    src, ts_offset, src_seek,
                                    realtime=True, is_youtube=is_youtube,
                                    stop_check=lambda: (os.path.isfile(filepath)
                                                        or self._stop_event.is_set()))
                                elapsed += el_s
                                out_s += out_s3
                                step = out_s3 if out_s3 > 0 else el_s
                                ts_offset += step
                                content_pos += step
                                if out_s3 <= 0:
                                    break  # slice yielded no content: stop spinning
                            remaining = (dur - content_pos) if dur > 0 else 0.0
                        if short and (remaining > self.hls_time or (dur == 0 and seeded)) \
                                and self._ensure_yt_ready(entry):
                            logging.info("[STREAM] Remote seed ended after %.1fs of "
                                         "content (rc=%s) — resuming [%s] from local file",
                                         out_s or elapsed, rc, self._current_title)
                            input_path = filepath
                            remote = False
                            # If the remote seed died before priming produced
                            # anything, burst-prime from the local file now —
                            # otherwise the player gets a 1-segment playlist
                            # and stalls (or black-screens) at cold start.
                            if primed == 0 and self.preroll_seconds > 0:
                                prime_len = min(self.preroll_seconds,
                                                max(0.0, remaining - self.hls_time))
                                if prime_len >= self.hls_time:
                                    rc_p, _, out_p = self._encode_chunk(
                                        filepath, ts_offset, content_pos,
                                        realtime=False, duration_limit=prime_len,
                                        is_youtube=is_youtube,
                                    )
                                    if rc_p == 0 and not self._stop_event.is_set():
                                        p = min(prime_len, out_p) if out_p > 0 else prime_len
                                        primed += p
                                        ts_offset += p
                                        content_pos += p
                                        logging.info("[STREAM] Primed %.1fs on "
                                                     "local resume for %s",
                                                     p, self.channel_id)
                            rc, elapsed2, out_s2 = self._encode_chunk(
                                filepath, ts_offset, content_pos,
                                realtime=True, is_youtube=is_youtube,
                            )
                            elapsed += elapsed2
                            out_s += out_s2
                            ts_offset += out_s2 if out_s2 > 0 else elapsed2
                    if seeded and seed_path and os.path.isfile(seed_path):
                        try:
                            os.remove(seed_path)
                        except OSError:
                            pass
                except Exception as e:
                    logging.error("[STREAM] Encoder failed for %s: %s", self._current_title, e)
                    continue

                if rc == 0 or self._stop_event.is_set():
                    file_elapsed = primed + elapsed
                    logging.info("[STREAM] Finished [%s] in %.1fs, next offset=%.1fs",
                                 self._current_title, file_elapsed, ts_offset)
                    # -re paces the encoder's input read to realtime, so
                    # a file that took longer than its own duration to
                    # encode means the encoder fell behind under CPU
                    # contention — same signal ContinuousRelaySource
                    # tracks, just derived from wall-clock instead of a
                    # -progress read since -re already gives us realtime
                    # pacing for free.
                    expected = (bump_duration if is_bump
                                else max(0.0, entry.get("duration", 0) - entry_start_seek))
                    if expected > 0 and file_elapsed > 0:
                        from core.diagnostics import record_sample
                        record_sample(self.channel_id, "encode_speed_ratio",
                                     expected / file_elapsed)
                    # Clean up YouTube file after successful encoding.
                    # Skipped when remote-seeded: the local file may still
                    # be downloading — the cache worker's grace period
                    # handles it.
                    if is_youtube and not remote:
                        yt_id = entry.get("yt_id", "")
                        try:
                            if os.path.isfile(filepath):
                                os.remove(filepath)
                                logging.info("[YT] Cleaned up after playback: %s", yt_id)
                        except OSError as e:
                            logging.warning("[YT] Cleanup failed for %s: %s", yt_id, e)
                        self._yt_downloads.pop(yt_id, None)

            # Close HLS pipe
            if self._hls_proc and self._hls_proc.stdin:
                try:
                    self._hls_proc.stdin.close()
                except Exception:
                    pass
            if self._hls_proc:
                self._hls_proc.wait()
                self._hls_proc = None

            if self._stop_event.is_set():
                break

            if self.loop:
                logging.info("[STREAM] Channel %s playlist ended, looping...", self.channel_id)
                self._yt_downloads.clear()
                self._yt_failures.clear()
                # On loop, recalculate position from schedule
                if self.channel_mgr:
                    from core.channels import find_schedule_position
                    ch = self.channel_mgr.get_channel(self.channel_id)
                    if ch and ch.get("materialized_schedule"):
                        self.schedule = ch["materialized_schedule"]
                        idx, seek = find_schedule_position(ch)
                        if idx is not None:
                            self.start_index = idx
                            self.start_seek = seek
                        else:
                            self.start_index = 0
                            self.start_seek = 0.0
                    else:
                        self.start_index = 0
                        self.start_seek = 0.0
                else:
                    self.start_index = 0
                    self.start_seek = 0.0
            else:
                logging.info("[STREAM] Channel %s finished (no loop)", self.channel_id)
                break

    def stop(self):
        self._stop_event.set()
        for proc in (self._enc_proc, self._hls_proc):
            if proc:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self._enc_proc = None
        self._hls_proc = None
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        # Clean up HLS files so stale segments don't get served
        self._clean_hls_dir()
        logging.info("[STREAM] Stopped channel %s", self.channel_id)

    def _clean_hls_dir(self):
        """Remove all .ts, .m3u8, .tmp and concat.txt files from this channel's HLS dir.

        Skipped when a newer stream instance has claimed the dir (generation
        token mismatch) — a stale run-loop thread must never wipe a
        restarted stream's segments.
        """
        if not os.path.isdir(self.hls_dir):
            return
        try:
            with open(os.path.join(self.hls_dir, ".gen")) as fh:
                if self._gen and fh.read().strip() != self._gen:
                    logging.info("[STREAM] Skipping HLS cleanup for %s — "
                                 "dir owned by a newer stream", self.channel_id)
                    return
        except OSError:
            # Fail closed: without a readable token we cannot prove we own
            # the dir, and a stale thread wiping a newer stream is the worse
            # failure. (self._gen empty = stream never started; nothing to
            # protect, proceed.)
            if self._gen:
                logging.info("[STREAM] Skipping HLS cleanup for %s — "
                             "generation token unreadable", self.channel_id)
                return
        for f in os.listdir(self.hls_dir):
            if (f.endswith(".ts") or f.endswith(".m3u8")
                    or f.endswith(".tmp") or f == "concat.txt"):
                try:
                    os.remove(os.path.join(self.hls_dir, f))
                except OSError:
                    pass

    def status(self) -> dict:
        alive = self._thread is not None and self._thread.is_alive()
        uptime = 0
        if self._started_at and alive:
            uptime = int(time.time() - self._started_at)
        return {
            "running": alive,
            "uptime": uptime,
            "now_playing": self._current_title if alive else "",
        }


class StreamerManager:
    def __init__(self, get_setting_fn):
        self._get = get_setting_fn
        # Holds either ChannelStream (scheduled) or ResolvedChannelStream
        # (resolved+transcode_mediated). Both expose the same lifecycle:
        # start(), stop(), touch(), last_access, status().
        self._streams: dict = {}
        self._cleanup_thread = None
        self._cleanup_stop = threading.Event()

    def _resolve_branding_path(self, branding_logo):
        if not branding_logo:
            return ""
        base = self._get("DATA_PATH", "/app/data")
        path = os.path.join(base, "branding", branding_logo)
        return path if os.path.isfile(path) else ""

    def _kick_off_player_evaluation(self, channel_id: str, manifest_id: str):
        """Fire-and-forget: probe this channel's known player paths in the
        background when a viewer actually starts watching. Replaces the old
        periodic due-channels sweep -- for fixed-structure multi-player
        sources (a known, unchanging set of player paths) there's nothing to
        gain from probing on a timer regardless of viewership; evaluating
        once per real watch session is enough to keep the fallback chain
        ranked. discover_and_record no-ops on its own for anything that
        isn't a multi-player native-resolver source, so this is safe to call
        unconditionally."""
        def _run():
            try:
                from core.resolver.player_health import discover_and_record
                discover_and_record(channel_id, manifest_id)
            except Exception as e:
                logging.warning("[STREAM] player evaluation failed for %s: %s", channel_id, e)
        threading.Thread(target=_run, daemon=True).start()

    def start_channel(self, channel_id: str, schedule: list,
                      start_index: int = 0, start_seek: float = 0.0,
                      loop: bool = True, show_next: bool = False,
                      channel_mgr=None, branding_logo_path: str = "") -> bool:
        if channel_id in self._streams:
            if self._streams[channel_id].status()["running"]:
                return False

        from core.diagnostics import clear_channel, set_meta
        clear_channel(channel_id)
        set_meta(channel_id, source_kind="local", encoder_mode="schedule", fallback_active=False)

        hls_base = self._get("HLS_OUTPUT_PATH", "/app/data/hls")
        hls_dir = os.path.join(hls_base, channel_id)

        stream = ChannelStream(
            channel_id=channel_id,
            schedule=schedule,
            start_index=start_index,
            start_seek=start_seek,
            hls_dir=hls_dir,
            hls_time=int(self._get("HLS_TIME", "6")),
            hls_list_size=int(self._get("HLS_LIST_SIZE", "10")),
            loglevel=self._get("FFMPEG_LOGLEVEL", "warning"),
            loop=loop,
            channel_mgr=channel_mgr,
            video_preset=self._get("VIDEO_PRESET", "veryfast"),
            crf=self._get("VIDEO_CRF", ""),
            encoder=self._get("VIDEO_ENCODER", "libx264"),
            vaapi_device=self._get("VAAPI_DEVICE", "/dev/dri/renderD128"),
            ffmpeg_threads=self._get("FFMPEG_THREADS", "1"),
            x264_threads=self._get("X264_THREADS", "4"),
            audio_bitrate=self._get("AUDIO_BITRATE", "192k"),
            show_next=show_next,
            branding_logo_path=branding_logo_path,
            preroll_seconds=float(self._get("PREROLL_SECONDS", "48") or 0),
            remote_seed=self._get("YT_REMOTE_SEED", "false").lower() == "true",
            gpu_filters=self._get("GPU_FILTERS", "true").lower() != "false",
        )
        stream.start()
        self._streams[channel_id] = stream
        return True

    def start_resolved_channel(self, channel_id: str, manifest_id: str,
                                manifest_url: str, bump_config: dict,
                                bump_manager, channel_name: str = "",
                                logo_dir: str = "/app/data/logos",
                                profile_name: str = "auto",
                                branding_logo_path: str = "",
                                encoder_mode: str = "single",
                                source_kind: str = "hls") -> bool:
        """Start a transcode-mediated resolved channel.

        Builds a ResolvedChannelStream that polls the upstream playlist,
        downloads/decrypts segments, and inserts bumps at SCTE-35 cue
        boundaries. Output goes to the same /app/data/hls/{channel_id}/
        directory as scheduled channels — the existing HLS endpoints serve
        it without any changes.
        """
        from core.resolver.transcoder import ResolvedChannelStream
        from core.channels import ffprobe_duration

        if channel_id in self._streams:
            existing = self._streams[channel_id]
            try:
                if existing.status().get("running"):
                    return False
            except Exception:
                pass
            try:
                existing.stop()
            except Exception:
                pass
            del self._streams[channel_id]

        from core.diagnostics import clear_channel, set_meta
        clear_channel(channel_id)
        set_meta(channel_id, source_kind=source_kind or "hls", encoder_mode=encoder_mode,
                  fallback_active=False)

        # Resolve bump folders into a flat list of files with durations
        folders = (bump_config or {}).get("folders") or []
        if not folders and (bump_config or {}).get("folder"):
            folders = [bump_config["folder"]]
        bump_paths: list = []
        bump_durations: dict = {}
        for folder in folders:
            try:
                clips = bump_manager.get_clips(folder)
            except Exception as e:
                logging.warning("[STREAM] couldn't get bumps for %s: %s", folder, e)
                continue
            for clip_path in clips:
                bump_paths.append(clip_path)
                bump_durations[clip_path] = ffprobe_duration(clip_path)

        hls_base = self._get("HLS_OUTPUT_PATH", "/app/data/hls")
        hls_dir = os.path.join(hls_base, channel_id)

        # Channel logo path — used for the UP NEXT overlay during bumps
        logo_path = os.path.join(logo_dir, f"{channel_id}.png")
        if not os.path.isfile(logo_path):
            logo_path = ""

        stream = ResolvedChannelStream(
            channel_id=channel_id,
            manifest_id=manifest_id,
            manifest_url=manifest_url,
            bump_paths=bump_paths,
            bump_durations=bump_durations,
            hls_dir=hls_dir,
            channel_name=channel_name,
            logo_path=logo_path,
            show_next=bool((bump_config or {}).get("show_next", False)),
            profile_name=profile_name or "auto",
            branding_logo_path=branding_logo_path,
            hls_time=int(self._get("HLS_TIME", "6")),
            hls_list_size=int(self._get("HLS_LIST_SIZE", "10")),
            loglevel=self._get("FFMPEG_LOGLEVEL", "warning"),
            video_preset=self._get("VIDEO_PRESET", "veryfast"),
            crf=self._get("VIDEO_CRF", ""),
            ffmpeg_threads=self._get("FFMPEG_THREADS", "1"),
            x264_threads=self._get("X264_THREADS", "4"),
            audio_bitrate=self._get("AUDIO_BITRATE", "192k"),
            encoder_mode=encoder_mode,
            source_kind=source_kind or "hls",
        )
        stream.start()
        self._streams[channel_id] = stream
        self._kick_off_player_evaluation(channel_id, manifest_id)
        return True

    def start_proxy_channel(self, channel_id: str, manifest_id: str,
                            manifest_url: str, sequential_fetch_only: bool = False) -> bool:
        """Start a proxy-mode resolved channel. Downloads segments with
        proper auth headers and serves them locally. No re-encode."""
        from core.resolver.proxy_stream import ProxyStream

        if channel_id in self._streams:
            existing = self._streams[channel_id]
            try:
                if existing.status().get("running"):
                    return False
            except Exception:
                pass
            try:
                existing.stop()
            except Exception:
                pass
            del self._streams[channel_id]

        from core.diagnostics import clear_channel, set_meta
        clear_channel(channel_id)
        set_meta(channel_id, source_kind="hls", encoder_mode="proxy", fallback_active=False)

        hls_base = self._get("HLS_OUTPUT_PATH", "/app/data/hls")
        hls_dir = os.path.join(hls_base, channel_id)

        stream = ProxyStream(
            channel_id=channel_id,
            manifest_id=manifest_id,
            manifest_url=manifest_url,
            hls_dir=hls_dir,
            hls_time=int(self._get("HLS_TIME", "6")),
            hls_list_size=int(self._get("HLS_LIST_SIZE", "10")),
            sequential_fetch_only=sequential_fetch_only,
        )
        stream.start()
        self._streams[channel_id] = stream
        self._kick_off_player_evaluation(channel_id, manifest_id)
        return True

    def start_remux_channel(self, channel_id: str, manifest_id: str,
                            manifest_url: str, sequential_fetch_only: bool = False) -> bool:
        """Start a remux-mode resolved channel. Feeds the master URL to ffmpeg
        -c copy so fMP4/CMAF + demuxed-audio streams (which the proxy can't
        carry) are muxed to MPEG-TS HLS. No re-encode. Output goes to the same
        /app/data/hls/{channel_id}/ dir the other modes use."""
        from core.resolver.remux_stream import RemuxStream

        if channel_id in self._streams:
            existing = self._streams[channel_id]
            try:
                if existing.status().get("running"):
                    return False
            except Exception:
                pass
            try:
                existing.stop()
            except Exception:
                pass
            del self._streams[channel_id]

        from core.diagnostics import clear_channel, set_meta
        clear_channel(channel_id)
        set_meta(channel_id, source_kind="hls", encoder_mode="remux", fallback_active=False)

        hls_base = self._get("HLS_OUTPUT_PATH", "/app/data/hls")
        hls_dir = os.path.join(hls_base, channel_id)

        stream = RemuxStream(
            channel_id=channel_id,
            manifest_id=manifest_id,
            manifest_url=manifest_url,
            hls_dir=hls_dir,
            hls_time=int(self._get("HLS_TIME", "6")),
            # Separate from the shared HLS_LIST_SIZE (used by every other
            # mode) — remux-mode's output window is a hand-written playlist
            # (core/resolver/remux_stream.py's _write_output_playlist), not
            # ffmpeg's own HLS segmenter, so it can be tuned independently.
            # Testing a deeper window (20 vs the global default of 10) to
            # absorb the multi-second upstream fetch stalls diagnostics
            # surfaced on remux channels — trades live-edge latency for
            # stall resistance, see project memory for the tradeoff.
            hls_list_size=int(self._get("HLS_LIST_SIZE_REMUX", "20")),
            loglevel=self._get("FFMPEG_LOGLEVEL", "warning"),
            sequential_fetch_only=sequential_fetch_only,
        )
        stream.start()
        self._streams[channel_id] = stream
        self._kick_off_player_evaluation(channel_id, manifest_id)
        return True

    def stop_channel(self, channel_id: str) -> bool:
        stream = self._streams.get(channel_id)
        if not stream:
            return False
        stream.stop()
        del self._streams[channel_id]
        return True

    def stop_all(self):
        for cid in list(self._streams.keys()):
            self.stop_channel(cid)

    def touch(self, channel_id: str):
        """Update last access time for a channel stream."""
        stream = self._streams.get(channel_id)
        if stream:
            stream.touch()

    def get_status(self, channel_id: str) -> dict:
        stream = self._streams.get(channel_id)
        if not stream:
            return {"running": False, "uptime": 0}
        return stream.status()

    def get_all_status(self) -> dict:
        return {cid: s.status() for cid, s in self._streams.items()}

    def running_count(self) -> int:
        return sum(1 for s in self._streams.values() if s.status()["running"])

    def cleanup_idle(self, timeout_seconds: int = 300):
        """Stop channels that haven't been accessed recently."""
        now = time.time()
        to_stop = []
        for cid, stream in self._streams.items():
            st = stream.status()
            if st.get("running") and (now - stream.last_access) > timeout_seconds:
                to_stop.append(cid)
        for cid in to_stop:
            logging.info("[STREAM] Idle timeout — stopping channel %s", cid)
            self.stop_channel(cid)

    def start_idle_cleanup(self, interval: int = 60, timeout: int = 300):
        """Start background thread to periodically clean up idle streams."""
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            return

        def _cleanup_loop():
            while not self._cleanup_stop.is_set():
                self.cleanup_idle(timeout)
                self._cleanup_stop.wait(interval)

        self._cleanup_stop.clear()
        self._cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True,
                                                 name="stream-idle-cleanup")
        self._cleanup_thread.start()
        logging.info("[STREAM] Idle cleanup started (interval=%ds, timeout=%ds)",
                     interval, timeout)
