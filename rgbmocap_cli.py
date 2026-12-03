"""Headless RGB MoCap: one video, one person, ExMR or FlowHMR, to FBX.

Runs the same worker stages the GUI queues for ExMR "Reconstruct 3D" with Motion Correction on,
in the same order and with the GUI's default settings, then exports the corrected source motion as
FBX and (optionally) retargets it to a character FBX through the GUI's own character worker.
Nothing in the inference, correction or export code is changed; this file only builds the worker
arguments the GUI would build and reads their @@MOCAP@@ event lines.

  runtime\\python.exe -I -X utf8 -B rgbmocap_cli.py --video clip.mp4 --out-dir out [--character X_Bot.fbx]

Person selection is the single-actor "track" stage: the largest person on the first frame, followed
through the clip (not the Find person / multi-take flow). The project is kept under projects/ so the
GUI can open it later (File > Open Project).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.pop('PYTHONHOME', None)
os.environ.pop('PYTHONPATH', None)
# Same environment launch_source.py gives the GUI, plus what the GUI adds for its workers.
os.environ.update(RGB_MOCAP_MANAGED='1', RGB_MOCAP_DATA=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                  HF_HOME=str(ROOT / 'cache/huggingface'), TORCH_HOME=str(ROOT / 'cache/torch'),
                  XDG_CACHE_HOME=str(ROOT / 'cache'))
sys.dont_write_bytecode = True

PREFIX = '@@MOCAP@@'
RESULT = 'corrected_initial'
STAGES = {'exmr': ('track', 'exmr_preprocess', 'exmr_features', 'exmr', 'correct', 'export'),
          # GUI order for FlowHMR with Motion Correction on (motion_tools.MotionTool.stages).
          'flowhmr': ('track', 'flow_camera', 'flow_features', 'flowhmr', 'correct', 'flow_export')}


class StageFailed(RuntimeError):
    pass


def log(message: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def worker_env(compute_mode: str, flow_camera: str = 'static', hand_stride4: bool = True) -> dict:
    env = dict(os.environ)
    env.update(RGB_MOCAP_COMPUTE_MODE=compute_mode, RGB_MOCAP_RESOURCE_SAFETY='1',
               RGB_MOCAP_EXMR_OPTIONS=json.dumps({'static_camera': True, 'smoothing': 'global'}),
               # FlowHMR: GUI defaults (Fast SAM, adaptive batches, GPU crops, 4-frame hands on; HaMeR off).
               # Camera interval -1 = Static Camera (skips VGGT), 0 = Moving / Unknown - Auto.
               RGB_MOCAP_FLOW_INTERVAL='-1' if flow_camera == 'static' else '0', RGB_MOCAP_FLOW_FAST_SAM='1',
               RGB_MOCAP_FLOW_BATCH4='1', RGB_MOCAP_FLOW_GPU_CROP='1', RGB_MOCAP_FLOW_HAND_STRIDE4='1' if hand_stride4 else '0',
               RGB_MOCAP_FLOW_HAMER='0',
               PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    return env


def run_stage(stage: str, *args: str, env: dict, verbose: bool) -> list[dict]:
    """Run one worker stage; return its events. Fails loudly on a failed/blocked event or a non-zero exit."""
    from mocap.paths import worker_command
    command = worker_command(stage, *map(str, args))
    log(f'stage {stage} ...')
    started = time.monotonic()
    events, tail = [], []
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', creationflags=0x08000000) as proc:
        for line in proc.stdout:
            line = line.rstrip('\r\n')
            if line.startswith(PREFIX):
                try:
                    event = json.loads(line[len(PREFIX):])
                except json.JSONDecodeError:
                    tail.append(line)
                    continue
                events.append(event)
                kind = event.get('type')
                if kind == 'progress' and event.get('message'):
                    log(f'  {stage}: {event["message"]}')
                elif kind in ('failed', 'blocked', 'error'):
                    log(f'  {stage}: {kind}: {event.get("message") or event}')
            else:
                tail.append(line)
                tail = tail[-60:]
                if verbose and line.strip():
                    print('    ' + line, flush=True)
        code = proc.wait()
    bad = [e for e in events if e.get('type') in ('failed', 'blocked', 'error')]
    if code != 0 or bad:
        detail = (bad[-1].get('message') if bad else None) or '\n'.join(tail[-25:])
        raise StageFailed(f'stage {stage} failed (exit {code}): {detail}')
    log(f'stage {stage} done in {time.monotonic() - started:.1f} s')
    return events


def run_character(job: dict, project: Path | None, env: dict, verbose: bool) -> dict:
    """The GUI's character worker (headless Blender): import / retarget / export. Returns complete.json."""
    folder = Path(job['output']).parent
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / ('job-' + uuid.uuid4().hex + '.json')
    request.write_text(json.dumps(job, ensure_ascii=False), encoding='utf-8')
    args = ['--request', str(request)]
    if project is not None:
        args += ['--project', str(project)]
    try:
        run_stage('character', *args, env=env, verbose=verbose)
    finally:
        request.unlink(missing_ok=True)
    complete = Path(job['output']) / 'complete.json'
    if not complete.is_file():
        raise StageFailed(f'character {job["mode"]} wrote no complete.json in {job["output"]}')
    return json.loads(complete.read_text(encoding='utf-8'))


def check_models(tool: str, flow_camera: str) -> None:
    from mocap.models import STAGE_REQUIREMENTS, BY_KEY, ready
    stages = [s for s in STAGES[tool][1:] if not (s == 'flow_camera' and flow_camera == 'static')]
    if tool == 'flowhmr':  # the GUI checks flow_export's files for correct/export
        stages = ['flow_export' if s in ('correct', 'flow_export') else s for s in stages]
    keys = sorted({k for stage in ('people', *stages) for k in STAGE_REQUIREMENTS.get(stage, ())} | {'yolo'})
    missing = [BY_KEY[k].relative for k in keys if k in BY_KEY and not ready(BY_KEY[k])]
    if missing:
        raise SystemExit('Missing or invalid model files (prepare them in Model Manager):\n  ' + '\n  '.join(map(str, missing)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True, help='FBX files are written here')
    parser.add_argument('--name', help='Output file stem (default: the video stem)')
    parser.add_argument('--start', type=float, default=0.0, help='Trim start, seconds')
    parser.add_argument('--end', type=float, help='Trim end, seconds (default: the whole video)')
    parser.add_argument('--character', type=Path, action='append', default=[],
                        help='Character FBX/VRM/PMX to retarget to and export (repeatable)')
    parser.add_argument('--no-source-fbx', action='store_true', help='Skip the source (SMPL-X) FBX export')
    parser.add_argument('--motion-tool', choices=['exmr', 'flowhmr'], default='flowhmr',
                        help='AI Motion Model (default FlowHMR: Owner choice 2026-12-03 after a side-by-side dance test; exmr kept for comparison)')
    parser.add_argument('--flow-camera', choices=['static', 'auto'], default='static',
                        help='FlowHMR Camera / Sampling: static (no VGGT) or auto (Moving / Unknown, needs VGGT-Omega)')
    parser.add_argument('--flow-hand-stride4', choices=['on', 'off'], default='on',
                        help='FlowHMR 4-Frame Hand Sampling (GUI default on; off infers hand features every frame)')
    parser.add_argument('--compute-mode', choices=['auto', 'low'], default='auto', help='Resource Mode (GUI: Automatic / Low Memory)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Echo worker output')
    args = parser.parse_args()

    from tools.session_lock import app_lock
    video = args.video.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or video.stem
    with app_lock(ROOT):  # refuses while the GUI, an install or an update is running
        state = json.loads((ROOT / '.setup/git-runtime-state.json').read_text(encoding='utf8'))
        if not state:
            raise SystemExit('Run install.cmd first.')
        tool = args.motion_tool
        check_models(tool, args.flow_camera)
        env = worker_env(args.compute_mode, args.flow_camera, args.flow_hand_stride4 == 'on')
        from mocap.video import probe
        info = probe(video)
        end = args.end if args.end is not None else float(info['duration'])
        started = time.monotonic()

        events = run_stage('prepare', '--video', video, '--start', args.start, '--end', end, '--motion-tool', tool,
                           '--result', RESULT, env=env, verbose=args.verbose)
        project = Path(next(e for e in events if e.get('type') == 'prepared')['project'])
        log(f'project {project}')

        run_stage('track', '--project', project, env=env, verbose=args.verbose)
        from mocap.queue_groups import _batch_args, remove_request, write_request
        if tool == 'flowhmr':
            run_stage('flow_camera', '--project', project, env=env, verbose=args.verbose)
        batch = 'exmr_batch' if tool == 'exmr' else 'flow_batch'  # one actor: features + motion joined, as the GUI queues it
        request = write_request(batch, _batch_args(project, 'all', [dict(project=str(project), result='auto', force=False)]))
        try:
            run_stage(batch, '--request', request, '--project', project, env=env, verbose=args.verbose)
        finally:
            remove_request(request)
        run_stage('correct', '--project', project, '--result', RESULT, env=env, verbose=args.verbose)
        run_stage(STAGES[tool][-1], '--project', project, '--result', RESULT, env=env, verbose=args.verbose)

        from mocap.motion_tools import selected_export
        source = selected_export(project, RESULT)
        if source is None:
            raise StageFailed('export produced no current corrected result (selected_export returned None)')
        written = []
        if not args.no_source_fbx:
            target = out_dir / f'{stem}_source.fbx'
            req = ROOT / 'cache/worker_jobs' / ('fbx-' + uuid.uuid4().hex + '.json')
            req.parent.mkdir(parents=True, exist_ok=True)
            req.write_text(json.dumps([dict(project=str(project), kind=RESULT, source=str(source), target=str(target),
                rig_name=stem, prepend_tpose=False, bvh_profile='generic', place_at_origin=False, symmetric_rest=False,
                origin_group=str(project), animate_camera=True, background_refine=False, camera_translation_scale=1.0)]),
                encoding='utf-8')
            run_stage('save_fbx', '--project', project, '--output', req, env=env, verbose=args.verbose)
            req.unlink(missing_ok=True)  # the worker normally removes it itself
            written.append(target)

        if args.character:
            from mocap.project_workspace import root_for
            characters = Path(root_for(project)) / 'characters'
            manifest = json.loads((project / 'project.json').read_text(encoding='utf-8'))
            takes = [dict(project=str(project), start=float(manifest.get('start', 0.)), transform=None)]
            for character in args.character:
                character = character.resolve()
                ident = 'cli-' + uuid.uuid4().hex[:12]
                imported = run_character(dict(mode='import', file=str(character), output=str(characters / ident / 'asset'), id=ident),
                                         None, env, args.verbose)
                log(f'character {character.name}: kind {imported.get("kind")}')
                animation = ident + '/animation-' + uuid.uuid4().hex
                retargeted = run_character(dict(mode='retarget', output=str(characters / animation), asset=str(characters / ident / 'asset'),
                                                id=ident, animation=animation, result=RESULT, source_name='Person 1', takes=takes),
                                           project, env, args.verbose)
                target = out_dir / f'{stem}_{character.stem}.fbx'
                run_character(dict(mode='export', output=str(characters / ('export-' + uuid.uuid4().hex)),
                                   animation=str(characters / animation), takes=retargeted['takes'], files=[str(target)],
                                   source_name='Person 1', format='fbx', include_mesh=True), None, env, args.verbose)
                written.append(target)

        missing = [p for p in written if not p.is_file()]
        if missing:
            raise StageFailed('expected outputs were not written: ' + ', '.join(map(str, missing)))
        log(f'done in {time.monotonic() - started:.1f} s')
        for path in written:
            log(f'wrote {path} ({path.stat().st_size} bytes)')
        print(json.dumps(dict(project=str(project), outputs=[str(p) for p in written])), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except StageFailed as exc:
        log(f'FAILED: {exc}')
        raise SystemExit(1)
