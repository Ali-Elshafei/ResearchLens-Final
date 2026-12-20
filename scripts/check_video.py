"""Decode the actual recording and extract review frames using local FFmpeg."""
import json
import re
import subprocess
from src.config import ROOT, OUTPUTS


def main():
    video = ROOT/'demo/ResearchLens_Demo.webm'
    manifest = json.loads((ROOT/'demo/RECORDING_MANIFEST.json').read_text(encoding='utf-8'))
    ffmpeg = __import__('imageio_ffmpeg').get_ffmpeg_exe()
    info = subprocess.run([str(ffmpeg),'-hide_banner','-i',str(video)],capture_output=True,text=True)
    duration = re.search(r'Duration:\s*([\d:.]+)',info.stderr)
    # Playwright's compact FFmpeg has no null muxer. Decode all frames into a
    # tiny repeatedly overwritten PNG instead; no large temporary video is made.
    last_frame = ROOT/'cache/tmp/video-decoded-last.png'
    decoded = subprocess.run([str(ffmpeg),'-hide_banner','-loglevel','error','-i',str(video),
                             '-vf','scale=16:16','-f','image2','-update','1','-y',str(last_frame)],
                             capture_output=True,text=True,timeout=300)
    frames = []
    for label, phrase in [('qa','The actual answer'),('comparison','The cited comparison'),('results','8. Measured')]:
        chapter = next(c for c in manifest['chapters'] if phrase in c['chapter'])
        frame = OUTPUTS/f'figures/demo_frame_{label}.png'
        extracted = subprocess.run([str(ffmpeg),'-hide_banner','-loglevel','error','-ss',str(chapter['seconds']+2),
                                    '-i',str(video),'-frames:v','1','-y',str(frame)],capture_output=True,text=True,timeout=120)
        if extracted.returncode != 0:
            raise RuntimeError(extracted.stderr)
        frames.append(str(frame.relative_to(ROOT)))
    report = {'file':str(video.relative_to(ROOT)),'bytes':video.stat().st_size,
              'duration':duration[1] if duration else None,'full_decode_passed':decoded.returncode==0,
              'decode_errors':decoded.stderr.strip(),'review_frames':frames,
              'recording_type':manifest['recording']}
    (OUTPUTS/'revision/video_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if decoded.returncode != 0:
        raise RuntimeError(decoded.stderr)
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
