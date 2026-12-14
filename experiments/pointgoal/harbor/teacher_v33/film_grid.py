"""v1.0. Stack the synchronized MuJoCo views and verify all encoded frames."""
import json
from pathlib import Path
import subprocess
from hashlib import sha256

OUT = Path(__file__).resolve().parents[1]/"runs/teacher-v33-night01/mujoco_v1"


def inspect(path,wide):
    proc = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=codec_name,nb_frames,width,height,avg_frame_rate,duration",
        "-of","json",str(path)])
    meta = json.loads(proc)["streams"][0]
    assert (meta["width"],meta["height"])==((1920,1080) if wide else (960,540))
    assert meta["nb_frames"]=="500" and meta["avg_frame_rate"]=="25/1"
    assert float(meta["duration"])==20 and meta["codec_name"]=="h264"
    return {**meta,"sha256":sha256(path.read_bytes()).hexdigest()}


def main():
    meta = json.loads((OUT/"scores.json").read_text())
    groups = {k:[a[k] for a in meta.values()] for k in ("closest","supported")}
    groups.update({str(i):[i]*4 for i in (34,94,58,88,91)})
    records = {}
    for name,cases in groups.items():
        dest = OUT/(name+".mp4")
        args = ["ffmpeg","-nostdin","-n","-v","error","-xerror"]
        for label,i in zip("ABCD",cases,strict=True):
            movie = OUT/f"air{i}-{label}.mp4"
            records[movie.name] = inspect(movie,False)
            args.extend(["-threads","2","-i",str(movie)])
        args.extend(["-filter_complex","[0:v][1:v][2:v][3:v]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]",
                     "-map","[v]","-an","-c:v","libx264","-threads","6","-crf","17","-preset","veryfast",
                     "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)])
        subprocess.run(args,check=True)
        records[dest.name] = inspect(dest,True)
        print(name,cases,flush=True)
    assert len(records)==27
    with (OUT/"videos.json").open("x",encoding="utf8") as f:
        json.dump(dict(version="1.0",sets=groups,files=records),f,indent=2)


if __name__=="__main__":
    main()
