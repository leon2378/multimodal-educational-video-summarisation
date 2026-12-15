#!/usr/bin/env bash
# Package one trusted public recording. Publish the hash directory separately after review.
set -euo pipefail
if [[ $# != 2 || ! -f $1 || ! -d $2 ]]; then
  echo "Usage: bash scripts/package-hls.sh PUBLIC_VIDEO EXISTING_OUTPUT_ROOT" >&2
  exit 2
fi
source_file=$(realpath -- "$1")
root=$(realpath -- "$2")
digest=$(sha256sum < "$source_file" | cut -d' ' -f1)
target="$root/$digest"
if [[ -e $target ]]; then
  echo "Output already exists" >&2
  exit 1
fi
tmp=$(mktemp -d "$root/.hls.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
(
  cd "$tmp"
  ffmpeg -v error -nostdin -protocol_whitelist file -i "$source_file" \
    -filter_complex '[0:v:0]split=2[a][b];[a]scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[lo];[b]scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[hi]' \
    -map '[lo]' -map 0:a:0 -map '[hi]' -map 0:a:0 \
    -c:v libx264 -pix_fmt yuv420p -preset veryfast -sc_threshold 0 \
    -force_key_frames 'expr:gte(t,n_forced*4)' -b:v:0 600k -b:v:1 2000k \
    -c:a aac -ac 2 -b:a 96k -f hls -hls_time 4 -hls_playlist_type vod \
    -hls_flags independent_segments -var_stream_map 'v:0,a:0 v:1,a:1' \
    -master_pl_name master.m3u8 -hls_segment_filename 'part-%v-%05d.ts' 'quality-%v.m3u8'
  for file in master.m3u8 quality-0.m3u8 quality-1.m3u8; do test -s "$file"; done
)
chmod 755 "$tmp"
mv -Tn -- "$tmp" "$target"
test ! -e "$tmp"
echo "$target/master.m3u8"
