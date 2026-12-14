#!/usr/bin/env bash
# Generates fixtures F1-F6, F9-F12 (F7 only with --big). Not committed; CI caches the output.
set -euo pipefail
OUT="${1:-$(dirname "$0")}"
cd "$OUT"
Q="-hide_banner -loglevel error -y"
S=640x360
# F1: 12 s, hard cuts at 4 s and 8 s
ffmpeg $Q -f lavfi -i "testsrc=duration=4:size=$S:rate=30" -f lavfi -i "smptebars=duration=4:size=$S:rate=30" \
  -f lavfi -i "mandelbrot=size=$S:rate=30" -filter_complex "[2]trim=duration=4,setpts=PTS-STARTPTS[m];[0][1][m]concat=n=3:v=1[v]" \
  -map "[v]" -pix_fmt yuv420p F1.mp4
# F2: 20 s fade from blue to green, no cut
ffmpeg $Q -f lavfi -i "color=c=blue:s=$S:d=10:r=30" -f lavfi -i "color=c=green:s=$S:d=10:r=30" \
  -filter_complex "[0][1]xfade=transition=fade:duration=8:offset=6[v]" -map "[v]" -pix_fmt yuv420p F2.mp4
# F3: 60 s silent UI, red error dialog 37-43 s, button colour change at 35 s
ffmpeg $Q -f lavfi -i "color=c=0xEEEEEE:s=1280x720:d=60:r=10" -vf \
"drawbox=x=0:y=0:w=1280:h=80:color=0x336699:t=fill,drawbox=x=500:y=500:w=280:h=80:color=0x888888:t=fill,\
drawbox=x=500:y=500:w=280:h=80:color=0x22AA22:t=fill:enable='between(t,35,36)',\
drawbox=x=300:y=200:w=680:h=260:color=0xCC0000:t=fill:enable='between(t,37,43)',\
drawbox=x=340:y=240:w=600:h=40:color=white:t=fill:enable='between(t,37,43)',\
drawbox=x=340:y=300:w=420:h=30:color=white:t=fill:enable='between(t,37,43)'" -pix_fmt yuv420p F3.mp4
# F4: A-B-A-B screens, 10 s each
for n in a b; do :; done
ffmpeg $Q -f lavfi -i "testsrc=duration=10:size=$S:rate=30" -f lavfi -i "smptebars=duration=10:size=$S:rate=30" \
  -filter_complex "[0][1][0][1]concat=n=4:v=1[v]" -map "[v]" -pix_fmt yuv420p F4.mp4 2>/dev/null || \
ffmpeg $Q -f lavfi -i "testsrc=duration=10:size=$S:rate=30" -f lavfi -i "smptebars=duration=10:size=$S:rate=30" \
  -f lavfi -i "testsrc=duration=10:size=$S:rate=30" -f lavfi -i "smptebars=duration=10:size=$S:rate=30" \
  -filter_complex "[0][1][2][3]concat=n=4:v=1[v]" -map "[v]" -pix_fmt yuv420p F4.mp4
# F5: 2-min slides + sidecar VTT ("recall" at 1:12)
ffmpeg $Q -f lavfi -i "color=c=white:s=1280x720:d=120:r=5" -f lavfi -i "sine=frequency=220:duration=120" -vf \
"drawtext=text='Intro':fontsize=96:x=100:y=100:enable='lt(t,40)',drawtext=text='Recall metrics':fontsize=96:x=100:y=100:enable='between(t,40,90)',drawtext=text='Summary':fontsize=96:x=100:y=100:enable='gte(t,90)'" \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac F5.mp4 2>/dev/null || \
ffmpeg $Q -f lavfi -i "color=c=white:s=1280x720:d=120:r=5" -f lavfi -i "sine=frequency=220:duration=120" \
  -vf "drawbox=x=100:y=100:w=300:h=100:color=black:t=fill:enable='lt(t,40)',drawbox=x=100:y=100:w=700:h=100:color=blue:t=fill:enable='between(t,40,90)',drawbox=x=100:y=100:w=500:h=100:color=red:t=fill:enable='gte(t,90)'" \
  -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac F5.mp4
printf 'WEBVTT\n\n00:00:05.000 --> 00:00:08.000\nwelcome to the talk\n\n00:01:12.000 --> 00:01:15.000\nnow let us talk about recall and precision\n\n00:01:40.000 --> 00:01:44.000\nthat is all\n' > F5.vtt
# F6: 5-min 1080p H.264 (perf)
ffmpeg $Q -f lavfi -i "testsrc2=size=1920x1080:rate=30:duration=300" -vf "drawbox=x=0:y=0:w=400:h=200:color=red:t=fill:enable='lt(mod(t,40),20)'" \
  -c:v libx264 -preset ultrafast -pix_fmt yuv420p F6.mp4
# F9: 15 s portrait HEVC with 90 deg rotation metadata; spaces + non-ASCII name
ffmpeg $Q -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=15" -c:v libx265 -tag:v hvc1 -pix_fmt yuv420p base.mov
ffmpeg $Q -display_rotation 90 -i base.mov -c copy "my clip – été.mov"
rm -f base.mov
# F10: 30 s MKV with embedded SRT ("deadline" at 0:12)
printf '1\n00:00:12,000 --> 00:00:14,000\nthe deadline is friday\n\n' > s.srt
ffmpeg $Q -f lavfi -i "testsrc=duration=30:size=$S:rate=30" -i s.srt -map 0 -map 1 -c:v libx264 -pix_fmt yuv420p -c:s srt F10.mkv
rm -f s.srt
# F11: 40 s variable-frame-rate screen recording (10 fps idle, 30 fps motion)
ffmpeg $Q -f lavfi -i "color=c=0xEEEEEE:s=$S:d=10:r=10" -f lavfi -i "testsrc=duration=10:size=$S:rate=30" \
  -f lavfi -i "color=c=0xEEEEEE:s=$S:d=10:r=10" -f lavfi -i "testsrc=duration=10:size=$S:rate=30" \
  -filter_complex "[0][1][2][3]concat=n=4:v=1[v]" -map "[v]" -fps_mode vfr -pix_fmt yuv420p F11.mp4
# F12: audio-only
ffmpeg $Q -f lavfi -i "sine=frequency=440:duration=10" F12.m4a
if [ "${2:-}" = "--big" ]; then
  ffmpeg $Q -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=3600" -c:v libx264 -preset ultrafast -g 300 -pix_fmt yuv420p F7.mp4
fi
echo "fixtures written to $OUT"
