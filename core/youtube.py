"""YouTube metadata, download, cache management, and background pre-cache worker."""

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time

import requests as http_requests

from core.config import get_setting


# ── Cookie management (shared with selenium-uc sidecar) ──

_COOKIES_PATH = "/app/data/yt_cookies.txt"
_COOKIE_REFRESH_MIN_INTERVAL = 300  # seconds — don't hammer selenium-uc
_AUTH_ERROR_MARKERS = (
    "from-browser or --cookies",
    "Sign in to confirm",
    "confirm you're not a bot",
    "cookies for the authentication",
)

_cookie_lock = threading.Lock()
_last_cookie_refresh = 0.0


def _selenium_url() -> str:
    return get_setting("SELENIUM_URL", "http://localhost:4445")


def _has_cookies() -> bool:
    return os.path.isfile(_COOKIES_PATH) and os.path.getsize(_COOKIES_PATH) > 0


def refresh_youtube_cookies(force: bool = False) -> bool:
    """Fetch fresh YouTube cookies from the selenium-uc sidecar.

    Rate-limited to once per _COOKIE_REFRESH_MIN_INTERVAL unless force=True.
    Returns True if cookies were successfully refreshed (or were already fresh).
    """
    global _last_cookie_refresh
    with _cookie_lock:
        now = time.time()
        if not force and (now - _last_cookie_refresh) < _COOKIE_REFRESH_MIN_INTERVAL:
            logging.debug("[YT] Cookie refresh skipped (cooldown)")
            return _has_cookies()

        try:
            url = f"{_selenium_url()}/cookies/youtube"
            logging.info("[YT] Refreshing YouTube cookies via selenium-uc")
            resp = http_requests.post(url, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                logging.error("[YT] Cookie refresh failed: %s", data.get("error"))
                return False
            netscape = data.get("netscape") or ""
            if not netscape.strip():
                logging.error("[YT] Cookie refresh returned empty cookies")
                return False

            os.makedirs(os.path.dirname(_COOKIES_PATH), exist_ok=True)
            tmp = _COOKIES_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(netscape)
            os.replace(tmp, _COOKIES_PATH)
            _last_cookie_refresh = now
            logging.info("[YT] Cookies refreshed (%d entries)", data.get("count", 0))
            return True
        except Exception as e:
            logging.error("[YT] Cookie refresh error: %s", e)
            return False


def _cookies_for_invocation() -> str | None:
    """Return a tmp copy of the cookies file for one yt-dlp invocation, or None.

    yt-dlp rewrites its --cookies file in place; using a per-invocation copy
    avoids races between concurrent calls (browse, duration, download).
    """
    if not _has_cookies():
        return None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".txt", prefix="ytcookies_")
        os.close(fd)
        shutil.copy(_COOKIES_PATH, tmp_path)
        return tmp_path
    except Exception as e:
        logging.warning("[YT] Failed to prepare cookies tmp: %s", e)
        return None


def _cleanup_cookies_tmp(path: str | None):
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _is_auth_error(stderr: str) -> bool:
    if not stderr:
        return False
    return any(marker in stderr for marker in _AUTH_ERROR_MARKERS)


# ── Failure tracking for cache worker backoff ──

_failure_tracker: dict[str, tuple[int, float]] = {}  # yt_id -> (count, last_fail_ts)
_failure_lock = threading.Lock()
_FAILURE_COOLDOWN = 600  # 10 minutes
_FAILURE_THRESHOLD = 2   # skip after this many failures inside the cooldown window


def _record_yt_failure(yt_id: str):
    if not yt_id:
        return
    with _failure_lock:
        count, _ = _failure_tracker.get(yt_id, (0, 0.0))
        _failure_tracker[yt_id] = (count + 1, time.time())


def _record_yt_success(yt_id: str):
    if not yt_id:
        return
    with _failure_lock:
        _failure_tracker.pop(yt_id, None)


def _should_skip_yt(yt_id: str) -> bool:
    if not yt_id:
        return False
    with _failure_lock:
        entry = _failure_tracker.get(yt_id)
        if not entry:
            return False
        count, last = entry
        if (time.time() - last) > _FAILURE_COOLDOWN:
            # Cooldown expired — give it another chance
            _failure_tracker.pop(yt_id, None)
            return False
        return count >= _FAILURE_THRESHOLD


def _cache_dir() -> str:
    return get_setting("YT_CACHE_PATH", "/yt_cache")


def yt_cache_path(yt_id: str) -> str:
    """Deterministic path for a cached YouTube video."""
    return os.path.join(_cache_dir(), f"{yt_id}.mp4")


def yt_cache_size() -> int:
    """Return total size of all files in the cache directory in bytes."""
    cache = _cache_dir()
    if not os.path.isdir(cache):
        return 0
    total = 0
    for f in os.listdir(cache):
        fp = os.path.join(cache, f)
        if os.path.isfile(fp):
            total += os.path.getsize(fp)
    return total


def yt_cleanup(yt_id: str):
    """Delete a single cached video file."""
    path = yt_cache_path(yt_id)
    if os.path.isfile(path):
        os.remove(path)
        logging.info("[YT] Cleaned up %s", yt_id)


def yt_cleanup_all():
    """Wipe the entire YouTube cache directory."""
    cache = _cache_dir()
    os.makedirs(cache, exist_ok=True)
    for f in os.listdir(cache):
        fp = os.path.join(cache, f)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
            except OSError:
                pass
    logging.info("[YT] Cache cleared")


def _run_ytdlp(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Run yt-dlp with cookies attached, retrying once on auth error after refresh."""
    cookies_tmp = _cookies_for_invocation()
    try:
        cmd = ["yt-dlp"]
        if cookies_tmp:
            cmd.extend(["--cookies", cookies_tmp])
        cmd.extend(args)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

        if result.returncode != 0 and _is_auth_error(result.stderr):
            logging.warning("[YT] Auth error detected, refreshing cookies and retrying")
            _cleanup_cookies_tmp(cookies_tmp)
            cookies_tmp = None
            if refresh_youtube_cookies(force=True):
                cookies_tmp = _cookies_for_invocation()
                cmd = ["yt-dlp"]
                if cookies_tmp:
                    cmd.extend(["--cookies", cookies_tmp])
                cmd.extend(args)
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return result
    finally:
        _cleanup_cookies_tmp(cookies_tmp)


def yt_get_duration(url: str) -> float:
    """Get video duration in seconds without downloading."""
    try:
        result = _run_ytdlp(["--print", "duration", "--no-download", url], timeout=30)
        if result.returncode == 0:
            return float(result.stdout.strip())
        else:
            err = result.stderr[-300:] if result.stderr else "Unknown error"
            logging.warning("[YT] Duration fetch failed for %s: %s", url, err)
    except (subprocess.TimeoutExpired, ValueError) as e:
        logging.warning("[YT] Duration fetch failed for %s: %s", url, e)
    return 0.0


def yt_browse(url: str) -> list[dict]:
    """List videos in a YouTube channel, playlist, or single video URL.

    Returns list of {yt_id, url, title, duration, thumbnail}.
    """
    try:
        result = _run_ytdlp(
            [
                "--flat-playlist",
                "--print", "%(id)s\t%(title)s\t%(duration)s\t%(thumbnails.-1.url)s",
                "--no-download",
                url,
            ],
            timeout=60,
        )
        if result.returncode != 0:
            err = result.stderr[-300:] if result.stderr else "Unknown error"
            logging.error("[YT] Browse failed for %s: %s", url, err)
            return []

        videos = []
        for line in result.stdout.strip().splitlines():
            parts = line.split("\t", 3)
            if len(parts) < 2:
                continue
            yt_id = parts[0].strip()
            title = parts[1].strip()
            dur_str = parts[2].strip() if len(parts) > 2 else ""
            thumb = parts[3].strip() if len(parts) > 3 else ""

            duration = 0.0
            try:
                duration = float(dur_str)
            except (ValueError, TypeError):
                pass

            if not thumb or thumb == "NA":
                thumb = f"https://i.ytimg.com/vi/{yt_id}/hqdefault.jpg"

            videos.append({
                "yt_id": yt_id,
                "url": f"https://www.youtube.com/watch?v={yt_id}",
                "title": title,
                "duration": duration,
                "thumbnail": thumb,
            })

        logging.info("[YT] Browsed %s — %d videos found", url, len(videos))
        return videos

    except subprocess.TimeoutExpired:
        logging.error("[YT] Browse timed out for %s", url)
        return []
    except Exception as e:
        logging.error("[YT] Browse error for %s: %s", url, e)
        return []


def yt_cookies_path() -> str | None:
    """Path to the Netscape cookie file, if one exists (for ffmpeg inputs)."""
    return _COOKIES_PATH if _has_cookies() else None


# Fixed UA shared by the yt-dlp resolve and the ffmpeg remote-seed read:
# googlevideo binds resolved URLs to the resolving client's UA and 403s
# anyone else.
STREAM_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def yt_get_stream_url(url: str, resolution: str = "1080") -> str | None:
    """Resolve a direct single-file CDN URL for a YouTube video (no download).

    Used for remote-seed cold start: ffmpeg can -ss into this URL via HTTP
    Range requests and start playback seconds before the full file has
    downloaded. Progressive (single-file) formats are preferred so one URL
    carries both video and audio.
    """
    fmt = (
        f"b[height<={resolution}][vcodec^=avc1][acodec!=none]"
        f"/b[height<={resolution}][acodec!=none][ext=mp4]"
        f"/b[height<={resolution}][acodec!=none]"
        f"/b[acodec!=none]"
    )
    try:
        result = _run_ytdlp(["--no-playlist", "--user-agent", STREAM_UA,
                             "-g", "-f", fmt, url], timeout=30)
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                line = line.strip()
                if line.startswith("http"):
                    return line
            logging.warning("[YT] No stream URL in -g output for %s", url)
            return None
        err = result.stderr[-300:] if result.stderr else "Unknown error"
        logging.warning("[YT] Stream URL resolve failed for %s: %s", url, err)
    except Exception as e:
        logging.warning("[YT] Stream URL resolve error for %s: %s", url, e)
    return None


def _ffprobe_duration(path: str) -> float:
    """Duration of a media file in seconds (0.0 on failure)."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30,
        )
        return float(result.stdout.strip())
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return 0.0


# In-flight download registry: the cache worker and the streamer's prefetch
# can both request the same video concurrently (the worker tick can outlive
# schedule changes). Two yt-dlp processes on one dest path collide on the
# .part/.temp renames and can corrupt the file — duplicate callers join the
# first download instead of starting their own.
_inflight_lock = threading.Lock()
_inflight = {}  # yt_id -> (threading.Event, bool result)


def yt_get_section(url: str, start: float, end: float, dest_path: str,
                   timeout: int = 90) -> bool:
    """Download a short playable slice [start, end] via HTTP Range requests.

    Section-seeding for cold starts: the slice (a few MB) is ready in
    seconds while the full download continues in parallel; ffmpeg primes
    the HLS window from it instead of waiting for gigabytes.
    """
    fmt = "b[vcodec^=avc1][acodec!=none]/b[acodec!=none][ext=mp4]/b[acodec!=none]"
    try:
        # yt-dlp SKIPS existing output files (rc=0, writes nothing): a stale
        # seed at dest_path made seed-extension re-fetches silently return the
        # PREVIOUS slice (replayed 63s on air, 2026-12-08). Unlink first.
        try:
            if os.path.isfile(dest_path):
                os.remove(dest_path)
        except OSError:
            pass
        result = _run_ytdlp([
            "--no-playlist",
            "--download-sections", f"*{max(0.0, start):.1f}-{end:.1f}",
            "-f", fmt,
            "-o", dest_path,
            url,
        ], timeout=timeout)
        if (result.returncode == 0 and os.path.isfile(dest_path)
                and os.path.getsize(dest_path) > 200_000):
            logging.info("[YT] Section seed ready: %s (%.1f MB)", dest_path,
                         os.path.getsize(dest_path) / 1e6)
            return True
        logging.warning("[YT] Section seed failed for %s: %s", url,
                        (result.stderr or "")[-200:])
        try:
            if os.path.isfile(dest_path):
                os.remove(dest_path)
        except OSError:
            pass
        return False
    except Exception as e:
        logging.warning("[YT] Section seed error for %s: %s", url, e)
        return False


def yt_download(url: str, dest_path: str, resolution: str = "1080", yt_id: str | None = None,
                expected_duration: float = 0.0) -> bool:
    """Download a YouTube video to a specific path. Returns True on success.

    Concurrent calls for the same yt_id join the in-flight download.
    """
    key = yt_id or dest_path
    while True:
        with _inflight_lock:
            entry = _inflight.get(key)
            if entry is not None:
                event, _ = entry
                joiner = True
            else:
                event = threading.Event()
                _inflight[key] = (event, False)
                joiner = False
        if not joiner:
            break
        logging.info("[YT] Download already in flight for %s — joining it", key)
        if event.wait(timeout=1300):
            # Owner finished: use its recorded result when still visible
            # (entry is popped right after set), else fall back to the file.
            with _inflight_lock:
                entry = _inflight.get(key)
            ok = entry[1] if entry is not None else None
            return ok if ok is not None else os.path.isfile(dest_path)
        # Owner never finished within its worst-case runtime (hard thread
        # kill): if it still holds the registry entry, take it over and
        # become the owner on the next loop pass.
        with _inflight_lock:
            cur = _inflight.get(key)
            if cur is not None and cur[0] is event:
                del _inflight[key]
    try:
        ok = _yt_download_once(url, dest_path, resolution, yt_id, expected_duration)
        with _inflight_lock:
            _inflight[key] = (event, ok)
        return ok
    finally:
        event.set()
        with _inflight_lock:
            _inflight.pop(key, None)


def _yt_download_once(url: str, dest_path: str, resolution: str, yt_id: str | None,
                      expected_duration: float) -> bool:
    """Actual download implementation. expected_duration: when > 0, the
    finished file is validated against it; truncated downloads (a known
    failure mode that makes streams skip through the schedule at speed)
    are deleted and recorded as failures.
    """
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    # Resolution-first, codec-second: a codec-preference ladder (av01 tier
    # first) silently downgraded old videos whose AV1 run stops at 360p while
    # H.264 offers 720p (measured: CKZMoqjy1uE cached as vp9 640x360 despite
    # 720p being available). -S sorts the pool: closest to the res cap first,
    # then prefer AV1, then VP9 (smallest bytes at the winning resolution).
    # Verified: 720p-only video -> 136+140; AV1-1080p video -> 399+140.
    fmt = (
        f"bv*[height<={resolution}]+ba[ext=m4a]"
        f"/bv*[height<={resolution}]+ba"
        f"/b[height<={resolution}]/b"
    )
    fmt_sort = f"res:{resolution},vcodec:av01,vcodec:vp09"
    timeout_s = 1200
    if expected_duration and expected_duration > 0:
        timeout_s = int(min(max(1200, expected_duration * 12), 6 * 3600))
    try:
        args = [
            "--no-playlist",
            "-f", fmt,
            "-S", fmt_sort,
            "--merge-output-format", "mp4",
            # yt-dlp's default stamps the finished file with the video's
            # UPLOAD date; the cache worker's 48h grace uses mtime, so the
            # default silently disabled grace and caused delete->redownload
            # churn. Keep mtime = download time so grace works as designed.
            "--no-mtime",
            "-o", dest_path,
            "--no-overwrites",
            url,
        ]
        logging.info("[YT] Downloading %s -> %s", url, dest_path)
        # Duration-aware: a 3.5 h concert at ~1.5 MB/s needs ~25 min; the
        # old flat 1200 s killed such downloads mid-flight (resume churn).
        result = _run_ytdlp(args, timeout=timeout_s)
        if result.returncode == 0:
            if expected_duration and expected_duration > 0:
                actual = _ffprobe_duration(dest_path)
                if actual < expected_duration * 0.9:
                    logging.error("[YT] Download truncated: %s (%.0fs of %.0fs expected) — quarantining",
                                  dest_path, actual, expected_duration)
                    # Quarantine (rename) rather than relying on unlink: a
                    # leftover truncated file would be trusted forever by
                    # the already_present check and yt-dlp --no-overwrites.
                    try:
                        os.remove(dest_path)
                    except OSError:
                        try:
                            os.replace(dest_path, dest_path + ".bad")
                        except OSError:
                            pass
                    _record_yt_failure(yt_id or "")
                    return False
            logging.info("[YT] Download complete: %s", dest_path)
            _record_yt_success(yt_id or "")
            return True
        else:
            err = result.stderr[-300:] if result.stderr else "Unknown error"
            logging.error("[YT] Download failed for %s: %s", url, err)
            _record_yt_failure(yt_id or "")
            return False
    except subprocess.TimeoutExpired:
        logging.error("[YT] Download timed out (%ds): %s", timeout_s, url)
        _record_yt_failure(yt_id or "")
        return False
    except Exception as e:
        logging.error("[YT] Download error: %s", e)
        _record_yt_failure(yt_id or "")
        return False


# ── Background pre-cache worker ──

_worker_started = False
_channel_mgr = None
_session_active = None


def start_yt_cache_worker(channel_mgr, interval: int = 60, session_active=None):
    """Start a background thread that keeps YouTube videos cached.

    In "ondemand" mode (default) only channels with an active stream session
    are serviced — current + next 2 entries — and unneeded files are kept
    for a grace period before deletion, so an idle server downloads nothing.
    In "precache" mode every YouTube channel is kept warm 24/7 (legacy).

    session_active: callable(channel_id) -> bool, supplied by the web app.
    """
    global _worker_started, _channel_mgr, _session_active
    if _worker_started:
        return
    _worker_started = True
    _channel_mgr = channel_mgr
    _session_active = session_active
    t = threading.Thread(target=_cache_worker_loop, args=(interval,), daemon=True)
    t.start()
    logging.info("[YT] Cache worker started (interval=%ds)", interval)


def _cache_worker_loop(interval: int):
    # Wait a bit for app to finish starting
    time.sleep(10)
    # Prime the cookie jar from selenium-uc on startup so first downloads have auth
    try:
        refresh_youtube_cookies(force=True)
    except Exception as e:
        logging.warning("[YT] Initial cookie refresh failed: %s", e)
    while True:
        try:
            _cache_worker_tick()
        except Exception as e:
            logging.error("[YT] Cache worker error: %s", e)
        time.sleep(interval)


def _cache_worker_tick():
    from core.channels import find_schedule_position
    from core.config import get_setting

    if not _channel_mgr:
        return

    mode = (get_setting("YT_CACHE_MODE", "ondemand") or "ondemand").strip().lower()
    try:
        grace_s = float(get_setting("YT_CACHE_GRACE_HOURS", "48") or "48") * 3600
    except ValueError:
        grace_s = 48 * 3600

    channels = _channel_mgr.list_channels()
    needed_ids = set()
    consecutive_failures = 0
    aborted = False

    for ch in channels:
        if aborted:
            break
        schedule = ch.get("materialized_schedule", [])
        if not schedule:
            continue

        # Check if this channel has any YouTube entries
        has_yt = any(e.get("type") == "youtube" for e in schedule)
        if not has_yt:
            continue

        # On-demand mode: only service channels someone is actually watching.
        # (Skipped channels' files are protected from cleanup by the grace
        # period below instead of by needed_ids.)
        if mode == "ondemand" and _session_active is not None:
            try:
                active = bool(_session_active(ch.get("id", "")))
            except Exception:
                active = True
            if not active:
                continue

        # Find current position
        idx, _ = find_schedule_position(ch)
        if idx is None:
            idx = 0

        # Collect current + next 2 YouTube entries
        count = 0
        i = idx
        checked = 0
        while count < 3 and checked < len(schedule):
            entry = schedule[i % len(schedule)]
            if entry.get("type") == "youtube" and entry.get("yt_id"):
                yt_id = entry["yt_id"]
                needed_ids.add(yt_id)
                path = entry["path"]
                # Skip if file exists or a .part file indicates download in progress
                already_present = os.path.isfile(path) or any(
                    f.startswith(yt_id) and f.endswith(".part")
                    for f in os.listdir(_cache_dir())
                )
                if not already_present:
                    if _should_skip_yt(yt_id):
                        logging.info("[YT] Cache worker: skipping %s (in failure cooldown)", yt_id)
                    else:
                        logging.info("[YT] Cache worker: downloading %s", yt_id)
                        ok = yt_download(entry.get("url", ""), path, yt_id=yt_id,
                                         expected_duration=entry.get("duration", 0) or 0)
                        if ok:
                            consecutive_failures = 0
                        else:
                            consecutive_failures += 1
                            if consecutive_failures >= 3:
                                logging.warning(
                                    "[YT] Cache worker: 3 consecutive failures, aborting tick "
                                    "(will retry next interval)"
                                )
                                aborted = True
                                break
                count += 1
            i += 1
            checked += 1

    # Clean up cached files that are no longer needed.
    # Skip cleanup if the tick aborted early — needed_ids would be incomplete
    # and we'd risk deleting files still wanted by un-walked channels.
    if aborted:
        return
    # Re-check activity before cleanup: the tick may have spent many minutes
    # in downloads, and a channel that became active mid-tick must not have
    # its files cleaned out from under the freshly-started stream.
    if mode == "ondemand" and _session_active is not None:
        for ch in channels:
            try:
                if not _session_active(ch.get("id", "")):
                    continue
            except Exception:
                continue
            sched = ch.get("materialized_schedule", [])
            if not sched:
                continue
            try:
                idx2, _ = find_schedule_position(ch)
            except Exception:
                idx2 = None
            if idx2 is None:
                idx2 = 0
            n = 0
            j = idx2
            checked2 = 0
            while n < 3 and checked2 < len(sched):
                e = sched[j % len(sched)]
                if e.get("type") == "youtube" and e.get("yt_id"):
                    needed_ids.add(e["yt_id"])
                    n += 1
                j += 1
                checked2 += 1
    cache = _cache_dir()
    if os.path.isdir(cache):
        now = time.time()
        for f in os.listdir(cache):
            if f.endswith(".seed.mp4"):
                # Section-seed slices: transient by design; sweep anything
                # older than 30 min (an active seed is far younger).
                try:
                    fp = os.path.join(cache, f)
                    if now - os.path.getmtime(fp) > 1800:
                        os.remove(fp)
                except OSError:
                    pass
                continue
            if f.endswith(".bad"):
                # Quarantined truncated files: the download already failed
                # and is on cooldown; the quarantine only had to outlive the
                # tick's already_present checks.
                try:
                    os.remove(os.path.join(cache, f))
                except OSError:
                    pass
                continue
            if not f.endswith(".mp4"):
                continue
            yt_id = f.replace(".mp4", "")
            if yt_id in needed_ids:
                continue
            fp = os.path.join(cache, f)
            # On-demand mode: keep recently-downloaded files for the grace
            # period so a viewer returning tomorrow reuses today's tail
            # instead of re-downloading it.
            if mode == "ondemand":
                try:
                    if now - os.path.getmtime(fp) < grace_s:
                        continue
                except OSError:
                    continue
            try:
                os.remove(fp)
                logging.info("[YT] Cache worker: cleaned up %s (no longer needed)", yt_id)
            except OSError:
                pass
        # Hard quota: with the grace period actually working now, 5 active
        # channels x (current + next 2) x ~1.5 GB can exceed the host disk.
        # Evict oldest-first (never needed_ids, never transient seeds) until
        # the cache fits YT_CACHE_MAX_GB (0 disables).
        try:
            quota_bytes = float(get_setting("YT_CACHE_MAX_GB", "8") or "8") * 1e9
        except ValueError:
            quota_bytes = 8e9
        if quota_bytes > 0:
            sized = []
            total = 0
            for f in os.listdir(cache):
                if not f.endswith(".mp4") or f.endswith(".seed.mp4"):
                    continue
                fp = os.path.join(cache, f)
                try:
                    st = os.stat(fp)
                except OSError:
                    continue
                total += st.st_size
                if f[:-4] not in needed_ids:
                    sized.append((st.st_mtime, st.st_size, fp))
            if total > quota_bytes:
                sized.sort()  # oldest first
                for _mt, size, fp in sized:
                    if total <= quota_bytes:
                        break
                    try:
                        os.remove(fp)
                        total -= size
                        logging.info("[YT] Cache worker: quota evict %s (%.1f GB cached)",
                                     os.path.basename(fp)[:-4], total / 1e9)
                    except OSError:
                        pass
