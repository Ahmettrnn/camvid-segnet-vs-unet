"""Live demo: upload a road-scene image -> SegNet and U-Net segmentations side by side.

Usage (laptop, no GPU needed):
    pip install torch torchvision gradio pillow numpy
    python demo.py --ckpt ./checkpoints --examples ./SegNet-Tutorial/CamVid/test
Put segnet_best.pt and unet_best.pt (downloaded from Drive) in --ckpt.
"""
import argparse, glob, os, time
import numpy as np, torch, gradio as gr
from PIL import Image
from models import SegNet, UNet

H, W = 352, 480
CLASSES = ['Sky', 'Building', 'Pole', 'Road', 'Pavement', 'Tree',
           'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist']
PALETTE = np.array([[128,128,128],[128,0,0],[192,192,128],[128,64,128],[60,40,222],
                    [128,128,0],[192,128,128],[64,64,128],[64,0,128],[64,64,0],
                    [0,128,192],[0,0,0]], dtype=np.uint8)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='./checkpoints')
ap.add_argument('--examples', default='./SegNet-Tutorial/CamVid/test')
ap.add_argument('--alpha', type=float, default=0.55)
args = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELS = {}
for name, cls in [('segnet', SegNet), ('unet', UNet)]:
    m = cls(); m.load_state_dict(torch.load(f'{args.ckpt}/{name}_best.pt', map_location=dev))
    MODELS[name] = m.to(dev).eval()

def annot_path(img_path):            # .../test/x.png -> .../testannot/x.png (if it exists)
    d, f = os.path.split(img_path)
    p = os.path.join(d + 'annot', f)
    return p if os.path.exists(p) else None

def miou(pred, gt):
    ious = []
    for c in range(11):
        g, p = (gt == c), (pred == c) & (gt != 11)
        if g.sum() == 0: continue
        ious.append((g & p).sum() / (g | p).sum())
    return float(np.mean(ious)) if ious else float('nan')

@torch.no_grad()
def segment(img, alpha):
    if img is None: return None, None, None, ''
    pil = Image.fromarray(img).convert('RGB').resize((W, H), Image.BILINEAR)
    x = torch.from_numpy(((np.asarray(pil, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(dev)
    outs, info = [], []
    for name, m in MODELS.items():
        t0 = time.time(); p = m(x).argmax(1)[0].cpu().numpy(); dt = 1000 * (time.time() - t0)
        over = (alpha * PALETTE[p] + (1 - alpha) * np.asarray(pil)).astype(np.uint8)
        outs.append(over); info.append(f'{name}: {dt:.0f} ms')
        segment.last[name] = p
    return pil, outs[0], outs[1], ' | '.join(info)
segment.last = {}

def segment_example(path, alpha):
    img = np.asarray(Image.open(path).convert('RGB'))
    pil, s, u, info = segment(img, alpha)
    ap_ = annot_path(path); gt_img = None
    if ap_:
        gt = np.asarray(Image.open(ap_).resize((W, H), Image.NEAREST))
        gt_img = PALETTE[gt]
        info += f" || image mIoU – SegNet {miou(segment.last['segnet'], gt):.3f}, U-Net {miou(segment.last['unet'], gt):.3f}"
    return pil, s, u, gt_img, info

legend = ''.join(f'<span style="display:inline-block;margin:2px 6px"><span style="display:inline-block;width:14px;height:14px;'
                 f'background:rgb{tuple(int(v) for v in PALETTE[k])};vertical-align:middle"></span> {c}</span>'
                 for k, c in enumerate(CLASSES))
examples = sorted(glob.glob(os.path.join(args.examples, '*.png')))

with gr.Blocks(title='CamVid: SegNet vs U-Net') as app:
    gr.Markdown('## Urban Road Scene Segmentation – SegNet vs U-Net (CamVid, 11 classes)')
    gr.HTML(legend)
    alpha = gr.Slider(0, 1, args.alpha, step=0.05, label='Overlay opacity')
    with gr.Tab('Upload any image'):
        inp = gr.Image(label='Input image')
        btn = gr.Button('Segment', variant='primary')
        with gr.Row():
            o_in, o_s, o_u = gr.Image(label='Input (352×480)'), gr.Image(label='SegNet'), gr.Image(label='U-Net')
        t1 = gr.Textbox(label='Inference time')
        btn.click(segment, [inp, alpha], [o_in, o_s, o_u, t1])
    with gr.Tab('Unseen CamVid test image (with ground truth)'):
        pick = gr.Dropdown(examples, label='Test image', value=examples[0] if examples else None)
        btn2 = gr.Button('Segment', variant='primary')
        with gr.Row():
            e_in, e_gt = gr.Image(label='Input'), gr.Image(label='Ground truth')
        with gr.Row():
            e_s, e_u = gr.Image(label='SegNet'), gr.Image(label='U-Net')
        t2 = gr.Textbox(label='Time / per-image mIoU')
        btn2.click(segment_example, [pick, alpha], [e_in, e_s, e_u, e_gt, t2])

if __name__ == '__main__':
    app.launch()
