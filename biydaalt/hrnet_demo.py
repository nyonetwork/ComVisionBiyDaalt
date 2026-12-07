"""
HRNet human pose estimation demo (image / video / webcam).

Uses the official HRNet model code from this repo (lib/models/pose_hrnet.py).

Examples (run from the repo root):
  python biydaalt/hrnet_demo.py --input person.jpg --weights models/pytorch/pose_coco/pose_hrnet_w32_256x192.pth
  python biydaalt/hrnet_demo.py --input clip.mp4   --weights ... --detector rcnn
  python biydaalt/hrnet_demo.py --input 0          --weights ... --detector rcnn   # webcam
  python biydaalt/hrnet_demo.py --input person.jpg --bbox 100 40 420 600 --weights ...

Detector modes (HRNet itself is a *single-person* pose estimator, it needs boxes):
  full : whole frame is treated as one person (no download needed, default)
  rcnn : torchvision Faster R-CNN finds all people (downloads COCO weights on first use)
  --bbox x1 y1 x2 y2 : manual box, overrides --detector
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'lib'))

from config import cfg, update_config            # noqa: E402
from core.inference import get_final_preds       # noqa: E402
from utils.transforms import get_affine_transform  # noqa: E402
import models                                    # noqa: E402,F401  (registers models.pose_hrnet)

COCO_KEYPOINTS = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder',
                  'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist', 'l_hip', 'r_hip',
                  'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
            (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
            (3, 5), (4, 6)]
# BGR colours: left = orange, right = blue, centre = green
LIMB_COLORS = [(255, 128, 0) if (a % 2 == 1 and b % 2 == 1) else
               (0, 128, 255) if (a % 2 == 0 and b % 2 == 0 and a > 0 and b > 0) else
               (0, 220, 0) for a, b in SKELETON]
LIMB_COLORS = [(c[2], c[1], c[0]) for c in LIMB_COLORS]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_model(cfg_file, weights, device):
    args = argparse.Namespace(cfg=cfg_file, opts=[], modelDir='', logDir='',
                              dataDir='', prevModelDir='')
    update_config(cfg, args)
    model = models.pose_hrnet.get_pose_net(cfg, is_train=False)
    if weights and os.path.isfile(weights):
        state = torch.load(weights, map_location='cpu')
        state = state.get('state_dict', state)
        state = {k.replace('module.', '', 1) if k.startswith('module.') else k: v
                 for k, v in state.items()}
        model.load_state_dict(state)
        print(f'[ok] loaded weights: {weights}')
    else:
        print('[WARN] no weights file given -> RANDOM weights; keypoints will be meaningless.\n'
              '       Download pose_hrnet_w32_256x192.pth from the model zoo (see README).')
    return model.to(device).eval()


def box_to_center_scale(box, aspect, pixel_std=200):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    center = np.array([x1 + w * 0.5, y1 + h * 0.5], dtype=np.float32)
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    scale = np.array([w / pixel_std, h / pixel_std], dtype=np.float32) * 1.25
    return center, scale


@torch.no_grad()
def estimate(model, img_bgr, boxes, device, flip_test=True):
    """Return (K, 17, 2) keypoints in image pixels and (K, 17, 1) scores."""
    W, H = cfg.MODEL.IMAGE_SIZE
    aspect = W / H
    batch, centers, scales = [], [], []
    for box in boxes:
        c, s = box_to_center_scale(box, aspect)
        trans = get_affine_transform(c, s, 0, (W, H))
        crop = cv2.warpAffine(img_bgr, trans, (W, H), flags=cv2.INTER_LINEAR)
        crop = (crop[:, :, ::-1].astype(np.float32) / 255. - MEAN) / STD
        batch.append(crop.transpose(2, 0, 1))
        centers.append(c)
        scales.append(s)
    x = torch.from_numpy(np.stack(batch)).to(device)
    hm = model(x)
    if flip_test:
        flip_idx = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
        hm_f = model(torch.flip(x, dims=[3]))[:, flip_idx].flip(3)
        hm_f[:, :, :, 1:] = hm_f[:, :, :, :-1].clone()  # SHIFT_HEATMAP, as in repo's validate()
        hm = (hm + hm_f) * 0.5
    return get_final_preds(cfg, hm.cpu().numpy(), np.array(centers), np.array(scales))


def detect_people(detector, img_bgr, device, thr=0.8):
    t = torch.from_numpy(img_bgr[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(device)
    with torch.no_grad():
        out = detector([t])[0]
    keep = (out['labels'] == 1) & (out['scores'] > thr)   # COCO label 1 = person
    return out['boxes'][keep].cpu().numpy().tolist()


def draw(img, kps, scores, boxes, thr=0.3):
    out = img.copy()
    for box, k, s in zip(boxes, kps, scores):
        cv2.rectangle(out, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (80, 80, 80), 1)
        for (a, b), col in zip(SKELETON, LIMB_COLORS):
            if s[a, 0] > thr and s[b, 0] > thr:
                cv2.line(out, tuple(k[a].astype(int)), tuple(k[b].astype(int)), col, 3, cv2.LINE_AA)
        for j in range(17):
            if s[j, 0] > thr:
                cv2.circle(out, tuple(k[j].astype(int)), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(out, tuple(k[j].astype(int)), 4, (0, 0, 0), 1, cv2.LINE_AA)
    return out


_STATE = {'n': 0, 'boxes': []}


def process_frame(frame, model, detector, args, device):
    h, w = frame.shape[:2]
    if args.bbox:
        boxes = [args.bbox]
    elif detector is not None:
        if _STATE['n'] % max(1, args.detect_every) == 0:
            _STATE['boxes'] = detect_people(detector, frame, device)
        _STATE['n'] += 1
        boxes = _STATE['boxes']
    else:
        boxes = [[0, 0, w, h]]
    if not boxes:
        return frame, [], []
    kps, scores = estimate(model, frame, boxes, device, flip_test=not args.no_flip)
    return draw(frame, kps, scores, boxes, args.kp_thr), kps, scores


def open_file(path):
    """Open the result in the default viewer (image viewer / video player)."""
    try:
        if sys.platform.startswith('win'):
            os.startfile(os.path.abspath(path))
        elif sys.platform == 'darwin':
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')
    except Exception as e:
        print('could not auto-open result:', e)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', required=True, help='image/video path or webcam index (e.g. 0)')
    p.add_argument('--output', default=None, help='output path (default: <input>_pose.<ext>)')
    p.add_argument('--cfg', default=os.path.join(ROOT, 'experiments/coco/hrnet/w32_256x192_adam_lr1e-3.yaml'))
    p.add_argument('--weights', default='')
    p.add_argument('--detector', choices=['full', 'rcnn'], default='full')
    p.add_argument('--bbox', type=float, nargs=4, default=None, metavar=('X1', 'Y1', 'X2', 'Y2'))
    p.add_argument('--kp-thr', type=float, default=0.3)
    p.add_argument('--no-flip', action='store_true', help='disable flip test (faster)')
    p.add_argument('--detect-every', type=int, default=1, help='run person detector every N frames (video/webcam speed-up)')
    p.add_argument('--scale', type=float, default=1.0, help='downscale frames before processing, e.g. 0.5 (speed-up)')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--show', action='store_true', help='also show a live OpenCV window')
    p.add_argument('--no-open', action='store_true', help="don't auto-open the saved result")
    args = p.parse_args()

    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    print(f'device: {device}')
    model = build_model(args.cfg, args.weights, device)

    detector = None
    if args.detector == 'rcnn' and not args.bbox:
        import torchvision
        detector = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights='DEFAULT')
        detector = detector.to(device).eval()

    is_cam = args.input.isdigit()
    is_img = (not is_cam) and os.path.splitext(args.input)[1].lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    if is_img:
        img = cv2.imread(args.input)
        if img is None:
            sys.exit(f'cannot read {args.input}')
        t0 = time.time()
        vis, kps, scores = process_frame(img, model, detector, args, device)
        print(f'{len(kps)} person(s), {1000 * (time.time() - t0):.0f} ms')
        for i, (k, s) in enumerate(zip(kps, scores)):
            print(f'person {i}:')
            for n, (xy, c) in enumerate(zip(k, s)):
                print(f'  {COCO_KEYPOINTS[n]:<11} x={xy[0]:7.1f} y={xy[1]:7.1f} conf={c[0]:.2f}')
        out = args.output or os.path.splitext(args.input)[0] + '_pose.jpg'
        cv2.imwrite(out, vis)
        print('saved', os.path.abspath(out))
        if args.show:
            cv2.imshow('HRNet', vis); cv2.waitKey(0)
        elif not args.no_open:
            open_file(out)
        return

    cap = cv2.VideoCapture(int(args.input), cv2.CAP_DSHOW) if (is_cam and os.name == 'nt') else cv2.VideoCapture(int(args.input) if is_cam else args.input)
    if not cap.isOpened():
        sys.exit(f'cannot open {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * args.scale), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * args.scale))
    writer = None
    if not is_cam or args.output:
        out = args.output or os.path.splitext(args.input)[0] + '_pose.mp4'
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale)
        vis, _, _ = process_frame(frame, model, detector, args, device)
        n += 1
        cv2.putText(vis, f'{n / (time.time() - t0):.1f} FPS', (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if writer:
            writer.write(vis)
        if args.show or is_cam:
            cv2.imshow('HRNet (q to quit)', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    if writer:
        writer.release()
        print('saved', os.path.abspath(out))
        if not args.no_open:
            open_file(out)
    print(f'{n} frames, {n / (time.time() - t0):.1f} FPS')


if __name__ == '__main__':
    main()
