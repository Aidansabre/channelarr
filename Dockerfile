FROM python:3.11-trixie

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core nodejs libcairo2 mesa-va-drivers intel-media-va-driver libva-drm2 unzip && rm -rf /var/lib/apt/lists/*

# Deno JS runtime for yt-dlp EJS challenge solving (Debian nodejs is v20, EJS needs >=22; deno is auto-detected on PATH)
RUN curl -fsSL https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip -o /tmp/deno.zip \
 && unzip -o /tmp/deno.zip -d /usr/local/bin && chmod +x /usr/local/bin/deno && rm /tmp/deno.zip

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN chmod +x entrypoint.sh

CMD ["./entrypoint.sh"]
